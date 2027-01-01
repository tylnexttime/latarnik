"""Where to cut? Arithmetic on measured numbers only: no engine, no network, no graphics card.

Every machine has measured a few real sizes of its stage (measure.py) and written them into a card file. Here we draw one line
through the points of each machine, and try every cut. Two rules keep this honest: nothing is planned outside the sizes that
a machine has really run, and a plan is a proposal until a real run has confirmed it.
"""
import itertools
import json
import math
import os
import re
import statistics

import numpy as np

from .gguf import patiently, stage_bytes, stage_problem

MIB = 1 << 20
MARGIN = 500      # MiB that stay free on every card. A little too full is five times slower, and nothing says so
RAM_MARGIN = 4096   # MiB of RAM that the experts must leave free
BUFFERS = 60      # MiB of working memory that no file shows, at least. With a real 33B it was 66 and 70, besides the room for scores
CLIFF = 1.6       # a stage that takes this many times its plan is over its graphics memory
TRIP_MS = 1.15    # per far stage and word: small messages, waiting, bookkeeping; measured once over a 1 Gbps cable
WIRE = 112e6      # bytes per second on that cable
LONGEST = 655     # ms. A stage reports its time in 16 bits, in steps of 10 us
FACTORS = 0.05, 20   # how far a run may correct a measurement. Anything beyond is a mistake somewhere, and no correction
MACHINES = 5      # more would take too long to try one by one
CLOSE = 600       # MiB. Who misses by less than this may close a few programs and measure again


# --- what a stage needs, and what it costs -------------------------------------------------------------------------------

def held(size, first, end, in_ram, context, far=None):
    """MiB on the graphics card for blocks first..end-1, with the experts of the first `in_ram` of them in RAM: blocks, memory for
    the context, and the probe or the output table. Without working buffers and the room for scores, which are measured.
    size: see gguf.sizes. far: does this stage have others behind it? Usually its blocks say so; the file of a stage may not."""
    far = end < size["blocks"] if far is None else far
    probe = far and size["streams"] == 1
    data = sum(size["block"][first:end]) - sum(size["experts"][first:first + in_ram]) + (size["probe"][end] if probe else 0 if far else size["output"])
    return (data + sum(size["kv"][first:end + probe]) * context) / MIB


def work(size, first, end, in_ram):
    """GB that one word reads: (from the graphics card, from RAM). A word uses only a few of the experts."""
    far = end < size["blocks"]
    dense = sum(size["block"][first:end]) - sum(size["experts"][first:end]) + (size["probe"][end] if far else size["output"])
    ram, card = (sum(size["experts"][a:b]) * size["used"] for a, b in ((first, first + in_ram), (first + in_ram, end)))
    return (dense + card) / 1e9, ram / 1e9


def fit(size, points):
    """((fixed ms, ms per GB on the card, ms per GB in RAM), largest miss): least squares on relative misses.
    A cost below zero is noise, so that term is left out. One point gives ms per GB only."""
    rows = np.array([[1.0, *work(size, p["first"], p["end"], p["in_ram"])] for p in points])
    ms = np.array([p["ms"] for p in points])
    keep = [i for i in range(3) if rows[:, i].any()] if len(points) > 1 else [1]
    while True:
        found = np.linalg.lstsq(rows[:, keep] / ms[:, None], np.ones(len(ms)), rcond=None)[0]
        if min(found) >= 0:
            break
        keep.pop(int(np.argmin(found)))
    cost = np.zeros(3)
    cost[keep] = found
    return cost, float(max(abs(rows @ cost / ms - 1)))


class Card:
    """One machine in one role, with the line through the points that ran well."""

    def __init__(self, size, data):
        self.size, self.data, self.name, self.role, self.context = size, data, data["name"], data["role"], data["context"]
        good = [p for p in data["points"] if p["ok"]]
        lengths = [p["end"] - p["first"] for p in good]
        if len(set(lengths)) < 2:
            raise ValueError(f"{self.name}: {'only the smallest' if good else 'no'} stage ran well. Close other programs there and measure again")
        self.free, self.factor, self.fewest, self.longest = data["free"], data.get("factor", 1.0), min(lengths), max(lengths)
        self.extra = max(p["used"] - held(size, p["first"], p["end"], p["in_ram"], self.context) for p in good)
        self.most = min(max(p["used"] for p in good), data.get("limit", math.inf))   # what this card has really held
        self.in_ram = max(p["in_ram"] for p in good)
        self.reach = [max(gb) for gb in zip(*(work(size, p["first"], p["end"], p["in_ram"]) for p in good))]   # GB that one word has read: card, RAM
        self.cost, self.miss = fit(size, good)
        self.exact = {(p["first"], p["end"], p["in_ram"]): p for p in good}
        self.unsteady = any(spread(p) > 0.15 for p in good)
        self.known, self.rows = {}, {}

    def stage(self, first, end):
        """How this machine would hold blocks first..end-1, or None."""
        if (first, end) not in self.known:
            self.known[first, end] = self._stage(first, end)
        return self.known[first, end]

    def _stage(self, first, end):
        size, n = self.size, end - first
        if n < self.fewest or stage_problem(size, first, end):
            return None
        for k in range(n + 1):   # as few experts in RAM as possible
            exact, gb = self.exact.get((first, end, k)), work(size, first, end, k)
            if k > self.in_ram and gb[1] >= self.reach[1] or not self._room(first, k):
                return None
            need = exact["used"] if exact else held(size, first, end, k, self.context) + self.extra
            # More blocks than it has run are fine in the middle of a model, if they are lighter: bytes cost time and memory, not their number.
            if need > self.most or need + MARGIN > self.free or n > self.longest and gb[0] > self.reach[0]:
                continue
            ms = exact["ms"] if exact else float(np.dot(self.cost, (1, *gb)))
            how, band = ("measured", 0.05) if exact else ("between measured sizes", 0.15 if k else 0.10)
            return dict(name=self.name, first=first, end=end, in_ram=k, ms=ms * self.factor, how=how, band=max(band, self.miss),
                        need=need, spare=self.free - need)
        return None

    def _room(self, first, k):
        """Is there RAM for the experts of k blocks?"""
        return not k or sum(self.size["experts"][first:first + k]) / MIB <= self.data["ram"] - RAM_MARGIN

    def ends(self, first):
        """(where a stage that begins at `first` can end, its ms, its MiB to spare), one column per stage"""
        total = self.size["blocks"]
        if first not in self.rows:
            found = [self.stage(first, end) for end in (range(first + 1, total) if self.role == "far" else [total])]
            self.rows[first] = np.array([(s["end"], s["ms"], s["spare"]) for s in found if s]).reshape(-1, 3).T
        return self.rows[first]

    def nearly(self, first, end):
        """What if this card had more free memory? (MiB that are missing for blocks first..end-1, about how many ms they would take).
        This one may leave the measured sizes, so it is for advice and never for a plan."""
        if stage_problem(self.size, first, end):
            return math.inf, math.inf
        missing, k = held(self.size, first, end, 0, self.context) + self.extra + MARGIN - self.free, 0
        while missing > 0 and k < end - first and self.size["experts"][first + k] and self._room(first, k + 1):
            missing -= self.size["experts"][first + k] / MIB
            k += 1
        known = not k or self.in_ram   # without a stage with experts in RAM, nobody knows what those cost here
        return max(0, missing), float(np.dot(self.cost, (1, *work(self.size, first, end, k)))) * self.factor if known else math.inf


def spread(point):
    """How much the quarters of one measurement differ: 0.15 means by 15 percent."""
    return max(point["windows"]) / min(point["windows"]) - 1 if point["windows"] else 0.0


# --- the choice ----------------------------------------------------------------------------------------------------------

def rows_ms(size, far):
    """Rows always pass through the machine in front of you. So the first far stage costs one trip of them, every other one two."""
    return max(0, 2 * far - 1) * 4 * size["width"] / WIRE * 1e3


def _rate(ms, network, guess):
    """(ms per word if the stages take turns, ms of the slowest stage, rank). ms: the last axis has one number per stage.

    Without guesses the stages take turns. With good guesses the slowest one sets the pace, and real texts lie in between. So with a
    guesser the rank is the geometric mean: good for an order, and no speed of anything. And nobody has to guess: a plan is never
    worse than its plain speed."""
    turns, slowest = ms.sum(axis=-1) + network, np.maximum(ms[..., :-1].max(axis=-1, initial=0), ms[..., -1] + guess)
    return turns, slowest, np.minimum(turns, np.sqrt(turns * slowest)) if guess else turns


def _ways(cards, total):
    """Every way to give all blocks to these cards, in this order, one row per way: (borders, ms per stage, MiB to spare on the tightest card)"""
    borders, ms, spare = np.zeros((1, 1), np.int16), np.zeros((1, 0)), np.full(1, np.inf)
    for card in cards:
        begins, way, more = borders[:, -1], [np.zeros(0, int)], [np.zeros((3, 0))]
        for first in np.unique(begins).tolist():
            same, ends = np.nonzero(begins == first)[0], card.ends(first)
            way.append(np.repeat(same, ends.shape[1]))
            more.append(np.tile(ends, len(same)))
        way, (end, one, room) = np.concatenate(way), np.concatenate(more, axis=1)
        borders, ms, spare = np.column_stack((borders[way], end.astype(np.int16))), np.column_stack((ms[way], one)), np.minimum(spare[way], room)
    return borders, ms, spare


def _teams(size, cards, network_ms, guessing):
    """Each machine that was measured as the last one, with any of the others before it, in the order given: (its cards, network ms, guess ms)"""
    for last in (c for c in cards if c.role == "last"):
        others = [c for c in cards if c.role == "far" and c.name != last.name]
        for n in range(len(others) + 1):
            for far in itertools.combinations(others, n):
                yield (*far, last), n * network_ms + rows_ms(size, n), last.data["guesser"]["ms"] if guessing and last.data["guesser"] else 0


def _plan(team, borders, network, guess):
    parts = tuple(card.stage(first, end) for card, first, end in zip(team, borders, borders[1:]))
    turns, slowest, rank = map(float, _rate(np.array([s["ms"] for s in parts]), network, guess))
    return dict(parts=parts, cuts=borders[1:-1], network=network, turns=turns, slowest=slowest, rank=rank)


def spare(plan):
    return min(s["spare"] for s in plan["parts"])


def best(size, cards, network_ms=TRIP_MS, guessing=True):
    """{number of machines: plan}: the best rank, and among those within 2 percent of it the one with most memory to spare."""
    close = {}   # of every number of machines: [(rank, spare, which plan)]
    for team, network, guess in _teams(size, cards, network_ms, guessing):
        borders, ms, room = _ways(team, size["blocks"])
        if len(ms):
            rank = _rate(ms, network, guess)[2]
            near = np.nonzero(rank <= 1.02 * rank.min())[0]
            near = near[np.argsort(rank[near], kind="stable")]
            most = np.maximum.accumulate(room[near])
            near = near[np.r_[True, most[1:] > most[:-1]]]   # the others are slower than one of these and have no more to spare
            close.setdefault(len(team), []).extend((rank[i], room[i], (team, borders[i].tolist(), network, guess)) for i in near.tolist())
    out = {}
    for n, found in sorted(close.items()):
        top = min(rank for rank, _, _ in found)
        out[n] = _plan(*max((x for x in found if x[0] <= 1.02 * top), key=lambda x: (x[1], -x[0]))[2])
    return out


def choose(each, machines=None):
    """The fewest machines within 10 percent of the best: one and the same card differs that much from run to run. each: see `best`."""
    if machines:
        return each.get(machines)
    top = min((p["rank"] for p in each.values()), default=0)
    return next((p for p in each.values() if p["rank"] <= 1.10 * top), None)


def names(plan):
    return [s["name"] for s in plan["parts"]]


def speed(plan):
    """(tokens per second without guessing, lowest, highest)"""
    low, high = (sum(s["ms"] * (1 + sign * s["band"]) for s in plan["parts"]) + plan["network"] * (1 + sign / 2) for sign in (-1, 1))
    return 1e3 / plan["turns"], 1e3 / high, 1e3 / low


def steady(size, datas, network_ms, machines=None):
    """What would we choose if one machine were a little different? [(machine, change, plan or None)]"""
    out, usual = [], [Card(size, d) for d in datas]   # what these have worked out once stays with them
    for name in dict.fromkeys(d["name"] for d in datas):
        for change, scale, less in (("15% faster", 0.85, 0), ("15% slower", 1.15, 0), ("300 MiB less", 1, 300)):
            other = [Card(size, dict(c.data, factor=c.factor * scale, free=c.free - less)) if c.name == name else c for c in usual]
            out.append((name, change, choose(best(size, other, network_ms), machines)))
    return out


def closest(size, cards, n, network_ms=TRIP_MS, slowest=math.inf):
    """If n machines have no plan: how much more free memory would make one that needs at most `slowest` ms per word?
    dict(missing: MiB, turns: ms, names, cuts, who) or None. An estimate beyond the measured sizes: for advice only."""
    total, found = size["blocks"], []
    for team, network, _ in _teams(size, cards, network_ms, False):
        if len(team) != n:
            continue
        rest = {total: (0, 0.0, [])}   # {first block: the best way for the machines from here on: (MiB missing, ms, [(missing, first block)])}
        for i, card in reversed(list(enumerate(team))):
            ends = [total] if i == n - 1 else [end for end in rest if end < total]
            new = {}
            for first in range(i, total - (n - 1 - i)) if i else [0]:
                ways = [(missing + rest[end][0], ms + rest[end][1], [(missing, first), *rest[end][2]])
                        for end in ends if end > first for missing, ms in [card.nearly(first, end)] if missing < math.inf]
                if ways:
                    new[first] = min(ways, key=lambda w: w[:2])
            rest = new
        if rest:
            missing, ms, parts = rest[0]
            found.append(dict(missing=missing, turns=ms + network, names=[c.name for c in team], cuts=[first for _, first in parts[1:]],
                              who=[c.name for c, (gone, _) in zip(team, parts) if gone]))
    return min((f for f in found if f["turns"] <= slowest), key=lambda f: (f["missing"], f["turns"]), default=None)


def short(size, cards, ram=True):
    """About how many MiB are missing on these cards together, if no plan was found. Zero or less: there is room, but not in one piece.
    ram=False: as if there were RAM for all experts."""
    last = next(c for c in cards if c.role == "last")
    room, probe = last.free - last.extra - MARGIN, (min(size["probe"]) + min(size["kv"]) * last.context) / MIB
    for c in {c.name: c for c in cards if c.role == "far" and c.name != last.name}.values():
        room += max(0, c.free - c.extra - MARGIN - probe)
    in_ram = sum(size["experts"]) / MIB
    if ram:
        in_ram = min(in_ram, sum(max(0, d["ram"] - RAM_MARGIN) for d in {c.name: c.data for c in cards}.values()))
    return held(size, 0, size["blocks"], 0, last.context) - in_ram - room


# --- after a real run ----------------------------------------------------------------------------------------------------

def check(size, datas, plan, rows):
    """Compare a real run with its plan. rows: what `bench` wrote down for the texts without guessing.
    Returns dict(state, real: ms per stage and then the network, turn: ms per word, cards: corrected, network_ms: real).
    A far stage reports its own time, so that number is only believed if our clock allows it."""
    far, rows = len(plan["parts"]) - 1, [r for r in rows if r["passes"] and all(n for n, _ in r["stages"])]
    if not rows:
        raise ValueError("the run wrote too few words to compare it with the plan")
    for r in rows:
        word, mine = (1e3 * r[key] / r["passes"] for key in ("seconds", "checking"))
        for stage, (_, ms) in zip(plan["parts"], r["stages"]):
            if not 0 < ms < LONGEST:
                raise ValueError(f"{stage['name']} reported {ms:.1f} ms per word. A stage can report up to {LONGEST:.0f} ms, and never nothing: I cannot compare this run with the plan")
        if sum(ms for _, ms in r["stages"]) + mine > 1.02 * word + 0.5:
            told = " and ".join(f"{s['name']} {ms:.1f} ms" for s, (_, ms) in zip(plan["parts"], r["stages"]))
            raise ValueError(f"the stages reported more time than there was ({told}), but a whole word took {word:.1f} ms: I cannot compare this run with the plan")
    real = [statistics.median(r["stages"][i][1] for r in rows) for i in range(far)]
    real.append(statistics.median(1e3 * r["checking"] / r["passes"] for r in rows))
    turn = statistics.median(1e3 * r["seconds"] / r["passes"] for r in rows)
    real.append(turn - sum(real))
    over, datas = [], [dict(d) for d in datas]
    for stage, ms in zip(plan["parts"], real):
        too_full = ms > CLIFF * stage["ms"] and ms > stage["ms"] + 2   # two small numbers may differ without meaning anything
        over += [stage["name"]] * too_full
        for d in (d for d in datas if d["name"] == stage["name"]):
            if too_full:
                d["limit"] = max(0, stage["need"] - 600)
            else:
                d["factor"] = d.get("factor", 1.0) * ms / stage["ms"]
                if not FACTORS[0] <= d["factor"] <= FACTORS[1]:
                    raise ValueError(f"{stage['name']} took {ms:.2f} ms, and the plan said {stage['ms']:.2f}. That is no small error: measure {stage['name']} again")
    state = "over the graphics memory on " + " and ".join(over) if over else "confirmed" if plan["turns"] >= 0.9 * turn else "slower than planned"
    return dict(state=state, real=real, turn=turn, last=plan["parts"][-1]["name"], cards=datas, network_ms=max(0.0, (real[-1] - rows_ms(size, far)) / far) if far else TRIP_MS)


def again(size, result, guessing=True):
    """Plan again with what a run has taught: a plan that is more than 5 percent better than what the run has just measured, or None.
    guessing=False: this time only the speed without guessing counts."""
    last = next(d for d in result["cards"] if d["role"] == "last" and d["name"] == result["last"])
    now = _rate(np.array(result["real"][:-1]), result["real"][-1], last["guesser"]["ms"] if guessing and last["guesser"] else 0)[2]
    new = choose(best(size, [Card(size, d) for d in result["cards"]], result["network_ms"], guessing))
    return new if new and new["rank"] * 1.05 < now else None


# --- files ---------------------------------------------------------------------------------------------------------------

def save(path, data):
    """Write JSON in one step: whoever reads `path` finds the old content or the new one, and never a half."""
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    patiently(os.replace, path + ".part", path)


def document(size, datas, plan, network_ms, state="proposal", checks=()):
    """plan.json: everything that is needed to plan again. No address, no path."""
    parts = [dict(s, ms=round(s["ms"], 2), band=round(s["band"], 3), need=round(s["need"]), spare=round(s["spare"])) for s in plan["parts"]]
    return clean_plan(dict(latarnik_plan=1, state=state, model=size, cards=datas, network_ms=round(network_ms, 3), cuts=plan["cuts"], parts=parts,
                           network=round(plan["network"], 2), turns=round(plan["turns"], 2), plain=[round(x, 1) for x in speed(plan)], checks=list(checks)))


def _number(d, key, low, high, kind=int):
    x = d[key]
    if isinstance(x, bool) or not isinstance(x, (int, kind)) or not low <= x <= high:   # this also stops NaN
        raise ValueError(f"{key} is {str(x)[:40]!r}")
    return x


def _word(d, key, form):
    if not isinstance(d[key], str) or not re.fullmatch(form, d[key]):
        raise ValueError(f"{key} is {str(d[key])[:40]!r}")
    return d[key]


NAME, SOURCE, LABEL = r"[A-Za-z0-9_-]{1,20}", r"[0-9a-f]{16}", r"[ -~]{0,120}"


def clean_card(d, blocks):
    """Only known keys with sensible numbers pass. The words in a card file are labels: nothing opens or runs them."""
    if _number(d, "latarnik_card", 1, 1 << 30) > 1:
        raise ValueError(f"it has format {d['latarnik_card']}, and I know format 1: it was written by a newer Latarnik")
    if d["complete"] is not True:
        raise ValueError(f"it is incomplete: measure {_word(d, 'name', NAME)} again")
    card = dict(latarnik_card=1, name=_word(d, "name", NAME), role=_word(d, "role", "far|last"), complete=True)
    card.update({key: _word(d, key, LABEL) for key in ("made", "latarnik", "code", "engine", "file", "gpu")}, source=_word(d, "source", SOURCE))
    card.update({key: _number(d, key, 0, 1 << 30) for key in ("total", "free", "ram")})
    card.update(context=_number(d, "context", 1, 1 << 30), batch=_number(d, "batch", 1, 1 << 20), threads=_number(d, "threads", 1, 4096), guesser=None)
    if d["guesser"] is not None:
        g = d["guesser"]
        card["guesser"] = dict(source=_word(g, "source", SOURCE), ms=_number(g, "ms", 1e-6, 1e6, float), mib=_number(g, "mib", 0, 1 << 30))
    card["points"] = []
    for p in d["points"]:
        first, end = _number(p, "first", 0, blocks - 1), _number(p, "end", 1, blocks)
        if first >= end or (end < blocks) != (card["role"] == "far") or not isinstance(p["ok"], bool) or not isinstance(p["finite"], bool):
            raise ValueError(f"a point with blocks {first} to {end - 1} makes no sense")
        card["points"].append(dict(first=first, end=end, in_ram=_number(p, "in_ram", 0, end - first), ms=_number(p, "ms", 1e-6 if p["ok"] else 0, 1e6, float),
                                   windows=[_number({"windows": w}, "windows", 1e-6, 1e6, float) for w in p["windows"]],
                                   used=_number(p, "used", 0, 1 << 30), ok=p["ok"], finite=p["finite"]))
    card.update({key: _number(d, key, low, high, float) for key, low, high in (("factor", *FACTORS), ("limit", 0, 1 << 30)) if key in d})
    return card


def _clean_size(d):
    size = dict(source=_word(d, "source", SOURCE), blocks=_number(d, "blocks", 1, 10000), width=_number(d, "width", 1, 1 << 24))
    for key in ("block", "experts", "probe", "kv"):
        size[key] = [_number({key: x}, key, 0, 1 << 50) for x in d[key]]
        if len(size[key]) != size["blocks"]:
            raise ValueError(f"{key} has {len(size[key])} entries for {size['blocks']} blocks")
    size.update(output=_number(d, "output", 0, 1 << 50), other=_number(d, "other", 0, 1 << 50), used=_number(d, "used", 0, 1, float),
                full=None if d["full"] is None else [_number({"full": x}, "full", 0, size["blocks"] - 1) for x in d["full"]],
                streams=_number(d, "streams", 1, 1 << 10), lookup=None if d["lookup"] is None else _number(d, "lookup", 0, size["blocks"] - 1))
    first, last = d["ends"]
    size["ends"] = [_number({"ends": x}, "ends", 0, 1 << 50) for x in (first, last)]
    return size


def _read(path, clean):
    try:
        with open(path, encoding="utf-8") as f:
            return clean(json.load(f))
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as problem:
        why = f"{problem} is missing" if isinstance(problem, KeyError) else problem.strerror if isinstance(problem, OSError) else problem
        raise ValueError(f"I cannot use {path}: {why}") from None


def read_cards(size, paths):
    """The card files for this model. Returns (their data, warnings)."""
    datas = [_read(path, lambda d: clean_card(d, size["blocks"])) for path in paths]
    for path, d in zip(paths, datas):
        if d["source"] != size["source"]:
            raise ValueError(f"{path} was measured with model {d['source']}, and this is model {size['source']}")
    first, last = datas[0], [d for d in datas if d["role"] == "last"]
    for d in datas:
        for key in ("context", "batch"):
            if d[key] != first[key]:
                raise ValueError(f"{first['name']} was measured with {key} {first[key]}, and {d['name']} with {d[key]}. Measure them in the same way")
    if not last:
        raise ValueError("no machine was measured as the one you type on. Measure it with --last")
    if len({d["guesser"]["source"] for d in last if d["guesser"]}) > 1:
        raise ValueError(" and ".join(d["name"] for d in last if d["guesser"]) + " were measured with different guessers. Measure them in the same way")
    if len({(d["name"], d["role"], d["guesser"] is None) for d in datas}) < len(datas):   # with and without a guesser: that is a comparison
        raise ValueError("two card files are about the same machine in the same role")
    if len({d["name"] for d in datas}) > MACHINES:
        raise ValueError(f"I can plan for up to {MACHINES} machines")
    warnings = [f"{d['name']} was measured with other code or another llama.cpp than {last[0]['name']}. Measure it again before you trust this."
                for d in datas if (d["engine"], d["code"]) != (last[0]["engine"], last[0]["code"])]
    return datas, list(dict.fromkeys(warnings))


def clean_plan(d):
    """The same for a plan file. What Latarnik writes goes through here too, so that it never writes what it would refuse."""
    if _number(d, "latarnik_plan", 1, 1 << 30) > 1:
        raise ValueError(f"it has format {d['latarnik_plan']}, and I know format 1")
    size = _clean_size(d["model"])
    keep = dict(latarnik_plan=1, state=_word(d, "state", LABEL), model=size, cards=[clean_card(c, size["blocks"]) for c in d["cards"]], checks=list(d["checks"]))
    keep.update({key: _number(d, key, 0, 1e6, float) for key in ("network_ms", "network", "turns")})
    keep["parts"] = [dict(name=_word(s, "name", NAME), first=_number(s, "first", 0, size["blocks"] - 1), end=_number(s, "end", 1, size["blocks"]),
                          in_ram=_number(s, "in_ram", 0, size["blocks"]), ms=_number(s, "ms", 1e-6, 1e6, float), how=_word(s, "how", LABEL),
                          band=_number(s, "band", 0, 100, float), need=_number(s, "need", 0, 1 << 30, float), spare=_number(s, "spare", -1 << 30, 1 << 30, float))
                     for s in d["parts"]]
    keep["cuts"], keep["plain"] = [s["first"] for s in keep["parts"][1:]], [_number({"plain": x}, "plain", 0, 1e9, float) for x in d["plain"]]
    if any(not any(c["name"] == s["name"] for c in keep["cards"]) for s in keep["parts"]):
        raise ValueError("a part belongs to a machine without a card")
    return keep


def read_plan(path):
    return _read(path, clean_plan)


def differences(doc, versions={}, **real):
    """What is not as planned in the run that should confirm the plan? [sentence]. versions: {machine: its Latarnik, as it says}"""
    last = doc["parts"][-1]
    card = lambda s: next(c for c in doc["cards"] if c["name"] == s["name"] and c["role"] == ("last" if s is last else "far"))
    mine = card(last)
    planned = dict(model=doc["model"]["source"], context=mine["context"], threads=mine["threads"], guesser=mine["guesser"] and mine["guesser"]["source"],
                   experts_in_ram=last["in_ram"], expert_cache=0, blocks=[(s["first"], s["end"]) for s in doc["parts"]])
    show = lambda key, value: " and ".join(f"{a} to {b - 1}" for a, b in value) if key == "blocks" else "none" if value is None else value
    out = [f"{key.replace('_', ' ')}: the plan says {show(key, planned[key])}, and this run has {show(key, value)}"
           for key, value in real.items() if value != (planned[key][-len(value):] if key == "blocks" else planned[key])]
    return out + [f"{s['name']} runs Latarnik {re.sub('[^ -~]', '?', versions[s['name']])[:20]} and was measured with {card(s)['latarnik']}: use the same version, or measure it again"
                  for s in doc["parts"] if versions.get(s["name"], card(s)["latarnik"]) != card(s)["latarnik"]]


# --- words for people ----------------------------------------------------------------------------------------------------

def described(first, end, in_ram=0):
    return (f"blocks {first} to {end - 1}" if end - first > 1 else f"block {first}") + (f", experts of the first {in_ram} in RAM" if in_ram else "")


def moves(chosen, changed):
    """How steady is this choice? One or two sentences about `steady`."""
    same = [p["cuts"] for _, _, p in changed if p and names(p) == names(chosen)] + [chosen["cuts"]]
    each = [(min(c), max(c)) for c in zip(*same)]
    text = []
    if each and any(a != b for a, b in each):
        text.append(f"if a card is 15% faster or slower than measured, or has 300 MiB less, {'the cut moves' if len(each) == 1 else 'the cuts move'} "
                    + " and ".join(f"between {a} and {b}" if a != b else f"stays at {a}" for a, b in each) + ".")
    for name, change, p in changed:
        if not p:
            text.append(f"With {name} {change}, nothing fits." if "MiB" not in change else f"With {change} on {name}, nothing fits.")
        elif names(p) != names(chosen):
            text.append(f"With {name} {change}, other machines win: {', '.join(names(p))}." if "MiB" not in change else f"With {change} on {name}, other machines win: {', '.join(names(p))}.")
    return "How steady: " + (" ".join(text) if text else "a card that is 15% faster or slower, or has 300 MiB less, changes nothing.")


def _team(who, cuts):
    return (f"{len(who)} machines" if cuts else "One machine") + f" ({', '.join(who)}" + (f", cut at {' and '.join(map(str, cuts))})" if cuts else ")")


def page(title, size, cards, chosen, each, network="ASSUMED: a 1 Gbps cable", plain=None, network_ms=TRIP_MS):
    """The plan in words. plain: the plan without a guesser, if somebody has measured for one."""
    last = next(c for c in cards if c.role == "last" and c.name == chosen["parts"][-1]["name"])
    guesser, cards = last.data["guesser"], {(c.name, c.role): c for c in cards}
    lines = [f"PROPOSAL, not confirmed.   {title}, {size['blocks']} blocks, context {last.context}"]
    table = []
    for s in chosen["parts"]:
        c = cards[s["name"], "last" if s["end"] == size["blocks"] else "far"]
        how = s["how"] + (", UNSTEADY" if c.unsteady else "") + (f", corrected by {c.factor:.2f} after a run" if c.factor != 1 else "")
        table.append((s["name"], described(s["first"], s["end"], s["in_ram"]) + (", guesser" if guesser and s["end"] == size["blocks"] else ""), f"{s['ms']:.1f} ms", how, f"{s['need']:,.0f} of {c.free:,} MiB"))
    if chosen["network"]:
        table.append(("network and rest", "", f"{chosen['network']:.1f} ms", network, ""))
    wide = [max(len(row[i]) for row in table[:len(chosen["parts"])]) for i in range(2)]
    middle = max(len(row[3]) for row in table)
    for a, b, ms, how, memory in table:
        label = f"{a:{wide[0]}}  {b:{wide[1]}}" if b else f"{a:{sum(wide) + 2}}"
        lines.append(f"  {label}  {ms:>9}  {how:{middle}}  {memory:>22}".rstrip())
    now, low, high = speed(chosen)
    lines.append(f"Without guessing: {now:.1f} tokens per second ({low:.1f} to {high:.1f}).")
    if guesser:
        lines.append(f"With guessing: I do not predict it. The run will tell. (The guesser takes {guesser['ms']:.1f} ms per guess, and {guesser['mib']:,} MiB on {last.name}.)")
        if plain:
            lines.append(f"Without a guesser: {_team(names(plain), plain['cuts'])}, {speed(plain)[0]:.1f} tokens per second. For that plan, leave out the card files with a guesser.")
        elif len(chosen["parts"]) > 1:
            lines.append(f"Without a guesser one machine less may be enough, or another cut may be faster. To compare, measure {last.name} once more without --guesser, "
                         f"into {last.name}.plain.json, and give both files to `plan`.")
    if size["streams"] > 1 and len(chosen["parts"]) > 1:
        lines.append("Every machine but the first needs the patched llama.cpp library, see docs/DESIGN.md. No plan for this kind of model has run on real cards.")
    if any(s["in_ram"] for s in chosen["parts"]):
        lines.append("Experts are in RAM. Worth trying by hand there: --expert-cache 4000. It gave 40.0 against 37.2 tokens per second once.")
    for n, p in each.items():
        if n != len(chosen["parts"]):
            lines.append(f"{_team(names(p), p['cuts'])}: {speed(p)[0]:.1f} tokens per second without guessing.")
    for n in range(1, len(chosen["parts"])):
        near = closest(size, list(cards.values()), n, network_ms, 1.10 * chosen["turns"]) if n not in each else None
        if near and 0 < near["missing"] <= CLOSE:
            lines.append(f"{_team(near['names'], near['cuts'])}: about {near['missing']:,.0f} MiB short on {' and '.join(near['who'])}{' together' * (len(near['who']) > 1)}. With them it would write about {1e3 / near['turns']:.1f} tokens per second. "
                         "Close other programs there and measure again.")
    if 1 not in each:
        lines.append("One machine alone: does not fit on a card that was measured with --last. I did not compare one card with blocks on the processor; Marian can.")
    for c in cards.values():
        missing, ms = c.nearly(0, size["blocks"])
        if c.role == "far" and (c.name, "last") not in cards and not missing and ms <= 1.25 * chosen["turns"]:
            lines.append(f"{c.name} may have room for the whole model. Its line says about {1e3 / ms:.1f} tokens per second alone, and nobody has measured that. "
                         "Measure it there with --last too, before you decide.")
    return lines


def plain_name(path, instead):
    """`path`, or `instead` if a command window could take a part of it for something else than a name. In double quotes these characters
    mean nothing to cmd, PowerShell and sh alike. Others do: % in cmd, $ and ` in the other two, and curly quotes end a word in PowerShell."""
    path = str(path).replace("\\", "/") if os.name == "nt" else str(path)   # a backslash before a quote, or without quotes in sh, would vanish
    return path if re.fullmatch(r"[\w ./:=,+@~#()\[\]{}&;'-]+", path) else instead


def quoted(words):
    """One command line for cmd, PowerShell and sh. Names of files go through plain_name first."""
    return " ".join(w if re.fullmatch(r"[\w./:=-]+", w) else f'"{w}"' for w in map(str, words))


def commands(size, datas, plan, model, plan_file, template="none", addresses=None, engine="FOLDER", guesser="GUESSER.gguf", unchecked=False, far_guesser=None):
    """[(where, line)]: everything that has to be typed to try this plan. model: the name of the whole model's file.
    far_guesser: the address of a guesser that the last run used. No plan knows of it, and the next run should be like the last one."""
    model, plan_file, engine, guesser = (plain_name(*x) for x in ((model, "SIMPLE_NAME.gguf"), (plan_file, "SIMPLE_NAME.json"), (engine, "FOLDER"), (guesser or "GUESSER.gguf", "GUESSER.gguf")))
    stem, parts, out = os.path.splitext(os.path.basename(model))[0], plan["parts"], []
    role = lambda s: "last" if s["end"] == size["blocks"] else "far"
    data = {s["name"]: next(d for d in datas if d["name"] == s["name"] and d["role"] == role(s)) for s in parts}
    last, addresses = parts[-1]["name"], addresses or {}
    ip, port = lambda name: addresses.get(name, (f"{name}_ADDRESS",))[0], lambda name: addresses.get(name, (0, 50100))[1]
    setting = lambda s: ["--context", data[s["name"]]["context"], "--threads", data[s["name"]]["threads"]] + (["--experts-in-ram", s["in_ram"]] if s["in_ram"] else [])
    out.append(("On the machine that has the model", quoted(["latarnik", "slice", model, "--at", *plan["cuts"], "--out", "parts"] + ["--unchecked"] * unchecked)))
    files = {}
    for i, s in enumerate(parts, 1):
        name, gb = f"{stem}.stage{i}of{len(parts)}.gguf", stage_bytes(size, s["first"], s["end"]) / 1e9
        files[s["name"]] = name
        if data[s["name"]]["file"] == "model":   # it was measured with the whole model, so it has the parts already
            files[s["name"]] = "parts/" + name
        else:
            out.append(("Copy", f"parts/{name} to {s['name']}   ({gb:.1f} GB, about {gb * 1e9 / WIRE / 60:.1f} minutes at 112 MB/s)"))
    for s in parts[:-1]:
        out.append((f"On {s['name']}", quoted(["latarnik", "stage", files[s["name"]], "--engine", "FOLDER", *setting(s), "--listen", f"{ip(s['name'])}:{port(s['name'])}", "--allow", ip(last)])))
    far = [w for s in parts[:-1] for w in ("--stage", f"{ip(s['name'])}:{port(s['name'])}")]
    guess = ["--guesser", guesser] if data[last]["guesser"] else ["--far-guesser", "{}:{}".format(*far_guesser)] if far_guesser else []
    out.append((f"On {last}", quoted(["latarnik", "bench", files[last], "--engine", engine, *setting(parts[-1]), *far, *guess, "--template", template, "--plan", plan_file,
                                     "--tasks", "bench/confirm.json", "--rounds", 2, "--words", 96, "--out", "confirm.json"])))
    return out


def verdict(plan, result):
    """The result of a confirming run in words."""
    state, planned = result["state"], [*(s["ms"] for s in plan["parts"]), plan["network"]]
    lines = [f"{state.upper() if state == 'confirmed' else state[0].upper() + state[1:]}.   {1e3 / result['turn']:.1f} tokens per second without guessing; "
             f"the plan said {plan['plain'][0]:.1f} ({plan['plain'][1]:.1f} to {plan['plain'][2]:.1f})"]
    labels = names(plan) + ["network and rest"]
    lines += [f"  {label:20} {a:8.1f} ms planned {b:8.1f} ms measured" for label, a, b in zip(labels, planned, result["real"])]
    if state.startswith("over"):
        lines.append("A card that is too full does not fail. It gets slow. Close other programs there, or take the next plan, which leaves 600 MiB more.")
    elif state != "confirmed":
        worst = max(range(len(planned)), key=lambda i: result["real"][i] - planned[i])
        lines.append(f"The largest miss: {labels[worst]}, {result['real'][worst] - planned[worst]:.1f} ms more than planned.")
    return lines


def guess_or_not(rows):
    """(mode, sentences): guess or not? The mode with the best geometric mean over the tasks, if it is more than 2 percent better than plain."""
    if all(r["mode"] == "plain" for r in rows):
        return "plain", ["This run wrote plainly. It says nothing about copying and guessing."]
    per = {}
    for r in rows:
        per.setdefault(r["mode"], {}).setdefault(r["task"], []).append(r["per_second"])
    per = {mode: {task: statistics.median(v) for task, v in tasks.items()} for mode, tasks in per.items()}
    gain = {mode: math.exp(statistics.fmean(math.log(max(v, 1e-9) / max(per["plain"][task], 1e-9)) for task, v in tasks.items())) for mode, tasks in per.items()}
    mode = max(gain, key=gain.get)
    if gain[mode] <= 1.02:
        return "plain", ["Guessing did not help here: write without it."]
    lines = [f"Best: {mode}, {gain[mode]:.2f} times as fast as plain over {len(per[mode])} texts."]
    loses = [f"{task} ({v / per['plain'][task] - 1:+.0%})" for task, v in per[mode].items() if v < 0.95 * per["plain"][task]]
    return mode, lines + ([f"It loses on {', '.join(loses)}."] if loses else [])
