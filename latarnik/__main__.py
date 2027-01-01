"""python -m latarnik COMMAND ...   (see --help of each command)"""
import argparse
import hashlib
import ipaddress
import json
import os
import re
import shutil
import statistics
import sys
import time

from . import __version__
from .engine import BATCH, BUILDS
from .gguf import CAN_BE_CUT, PATTERN, Gguf, can_cut, check_stage, cut, far_same_words, pattern, same_words, sizes, stage_size, words_id
from .plan import (BUFFERS, MACHINES, MIB, NAME, TRIP_MS, Card, again, best, check, choose, clean_card, closest, commands, differences, document, guess_or_not, held, moves, names, page,
                   plain_name, quoted, read_cards, read_plan, save, short, speed, spread, steady, verdict)

TEMPLATES = {
    "none": "{}",
    "chatml": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
    "chatml-no-think": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "gemma4": "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
}


NO_WAY_BACK = "has blocks with a running state, which cannot take back words"
NO_CARD = ("Usually the CUDA runtime is missing:\n"
           "unpack the cudart archive of the same release next to ggml-cuda, in the CUDA version that fits your card.")


def address(text):
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError("expected HOST:PORT, for example 192.0.2.10:50100")
    return host, int(port)


def home_address(text):
    """One address on a private network, for a program that has neither a password nor encryption."""
    host, port = address(text)
    return private(host), port


def private(text):
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not an IP address") from None
    if ip.is_unspecified or not ip.is_private:
        raise argparse.ArgumentTypeError(f"{text} is not one address on a home network. A stage has no password: keep it there")
    return text


def within(low, high, kind=float):
    """A number that makes sense, so that nobody learns only at the end that it did not."""
    def read(text):
        try:
            x = kind(text)
        except ValueError:
            x = None
        if x is None or not low <= x <= high:   # this also stops nan
            raise argparse.ArgumentTypeError(f"expected a{' whole' if kind is int else ''} number from {low} to {high}")
        return x
    return read


def named_address(text):
    """NAME=IP or NAME=IP:PORT, for the lines that `plan` prints."""
    name, _, where = text.partition("=")
    if not re.fullmatch(NAME, name) or not where:
        raise argparse.ArgumentTypeError("expected NAME=IP or NAME=IP:PORT, for example A=192.0.2.10")
    return name, home_address(where if ":" in where else where + ":50100")


def weights(path):
    """A model file to work with, and not only its pattern."""
    g = Gguf(path)
    if g.meta.get("latarnik.source", b"").startswith(PATTERN.encode()):
        raise ValueError(f"{path}: this file has the shape of the model but not its weights. It is for `measure` and `plan` only")
    return g


def must_be_safe_to_cut(g, unchecked):
    good, why = can_cut(g)
    if not good and not unchecked:
        sys.exit(f"I will not cut this model: {why}.\nA wrong cut gives wrong words without any error. If you have read the source and know better: --unchecked")


def must_fit(good, why):
    """Takes the answer of `same_words` or `far_same_words`."""
    if not good:
        sys.exit(f"this guesser does not fit: {why}")


def open_library(a):
    from .engine import Library
    library = Library(a.engine)
    for name, free, total in library.cards:
        print(f"graphics card: {name}, {free} of {total} MiB free; {library.name}", file=sys.stderr)
    if not library.cards and not a.processor:
        sys.exit(f"No graphics card found, so everything would run on the processor, and slowly. {NO_CARD}\nIf you really want the processor: --processor")
    return library


def describe(g):
    first, end, total = g.part()
    return f"latarnik {__version__}|{g.fingerprint()}|{first}|{end}|{total}"


def command_info(a):
    g = Gguf(a.model)
    good, why = can_cut(g)
    files = f" in {len(g.files)} files" if len(g.files) > 1 else ""
    print(f"{g.arch}, {g.blocks} blocks, {g.bytes / 1e9:.2f} GB{files}, source {g.fingerprint()}, part {g.part()}")
    print(f"can be cut: {'yes' if good else 'NO'} ({why})")
    size = {}
    for name, _, _, _, n in g.tensors:
        key = int(name.split(".")[1]) if name.startswith("blk.") else name.split(".")[0]
        size[key] = size.get(key, 0) + n
    size.setdefault("output", size.get("token_embd", 0))   # one table for both
    print("MiB per block:", " ".join(f"{k}:{v / 2**20:.0f}" for k, v in size.items() if isinstance(k, int)))
    print(f"MiB of the output table, which only the last stage needs on its card: {size['output'] / 2**20:.0f}")
    if g.listed > g.blocks:
        print(f"block {g.blocks} only guesses ahead (MTP), and no stage gets it")
    if g.streams() > 1:
        print("blocks with full attention (every stage needs one of them, and one of the others):", ", ".join(str(i) for i, x in enumerate(g.linear()) if not x))
        if g.lookup() is not None:
            print(f"block {g.lookup()} looks up words in a table of {size.get('per_layer_token_embd', 0) / 2**20:.0f} MiB: both must be in the first stage")


def command_slice(a):
    g = weights(a.model)
    must_be_safe_to_cut(g, a.unchecked)
    at = [0, *sorted(a.at), g.blocks]
    if any(first >= end for first, end in zip(at, at[1:])):
        sys.exit(f"--at takes different block numbers from 1 to {g.blocks - 1}")
    for first, end in zip(at, at[1:]):
        problem = check_stage(g, first, end)
        if problem:
            sys.exit(f"Blocks {first} to {end - 1} cannot be a stage: {problem}")
    os.makedirs(a.out, exist_ok=True)
    need, free = sum(stage_size(g, first, end) for first, end in zip(at, at[1:])), shutil.disk_usage(a.out).free
    if need > free:
        sys.exit(f"The stages need {need / 1e9:.2f} GB, and only {free / 1e9:.2f} GB are free in {os.path.abspath(a.out)}")
    stem = os.path.splitext(os.path.basename(a.model))[0]
    for i, (first, end) in enumerate(zip(at, at[1:]), 1):
        path = os.path.join(a.out, f"{stem}.stage{i}of{len(at) - 1}.gguf")
        print(f"{path}: blocks {first} to {end - 1}{' and a probe' if end < g.blocks and g.streams() == 1 else ''}, {cut(g, path, first, end) / 1e9:.2f} GB", flush=True)


def load(a, library, path, takes, gives, context=None, experts=True, trial=False, **extra):
    """A model or a stage, in the way its file asks for. `run`, `bench` and `measure` all load with this, so they need the same memory.
    trial: a stage cut from a pattern will do."""
    from .engine import Model
    from .measure import ram_mib
    from .warm import let_go, places, warm
    g = Gguf(path) if trial else weights(path)
    try:
        if takes == "rows" and g.streams() > 1 and not g.takes_streams():
            raise RuntimeError(f"{path} does not say that it takes all streams: an earlier version of Latarnik cut it. Cut the model again")
        if experts:
            extra.update(experts_in_ram=a.experts_in_ram, expert_cache_mib=a.expert_cache)
        if "rows" in (takes, gives):
            extra.update(probe=g.probe(), streams=g.streams())
        if gives == "scores" and g.streams() > 1:
            extra["most_scores"] = 1   # these models do not guess, so they write one word at a time
        cards = library.find_cards()
        if cards:
            scores = 0 if gives == "rows" else (extra.get("most_scores") or BATCH) * 4 * len(g.meta.get("tokenizer.ggml.tokens", (0, ()))[1]) / MIB
            needs = (held(sizes(g), 0, g.blocks - (gives == "rows" and g.streams() == 1), extra.get("experts_in_ram", 0), context or a.context, gives == "rows")
                     + extra.get("expert_cache_mib", 0) + scores + BUFFERS)
            free = sum(free for _, free, _ in cards)
            if needs > free:
                print(f"{path} needs at least {needs * MIB / 1e9:.1f} GB of graphics memory, and {free * MIB / 1e9:.1f} are free: this will be very slow", file=sys.stderr)
        cold = places(g, a.experts_in_ram) if experts and not trial and len(g.files) == 1 and not getattr(a, "no_warm_up", False) else []
    finally:
        g.close()   # or nobody can delete it on Windows
    model = Model(library, path, takes, gives, context=context or a.context, threads=a.threads, **extra)
    if cold:
        let_go()
    try:
        warm(path, cold, ram_mib(), say=lambda text: print(text, file=sys.stderr, flush=True),   # after loading: only now the free RAM is known
             pinned=bool(extra.get("expert_cache_mib") and cards and library.new))   # b12994 pins nothing
    except OSError as problem:
        print(f"the warm-up stopped: {problem}", file=sys.stderr)   # it is only a help
    return model


def load_guesser(a, library):
    """The small model on this machine. `measure` asks the same of it as `run` and `bench`, or it would plan with one that they refuse."""
    from .guess import SmallModel
    small = SmallModel(load(a, library, a.guesser, "tokens", "scores", experts=False))
    if not small.model.goes_back:
        sys.exit(f"this guesser {NO_WAY_BACK}, and it would have to take back every wrong guess")
    return small


def command_stage(a):
    from .stage import leave_at, serve
    g = weights(a.model)
    first, end, total = g.part()
    if end == total:
        sys.exit("this is the last stage: it belongs to the machine that runs `latarnik run`")
    g.close()   # all we need now is in its header
    leave_at(time.time() + a.hours * 3600)
    model = load(a, open_library(a), a.model, "rows" if first else "tokens", "rows")
    serve(model, a.listen, a.allow, a.hours * 3600, about=describe(g), say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))


def command_guesser(a):
    from .far_guess import guessing_session
    from .stage import leave_at, serve
    g = weights(a.model)
    leave_at(time.time() + a.hours * 3600)
    model = load(a, open_library(a), a.model, "tokens", "scores")
    if not model.goes_back:
        sys.exit(f"{g.arch} {NO_WAY_BACK}, so it cannot guess for another model")
    g.close()
    about = f"latarnik {__version__}|guesser|{len(g.meta['tokenizer.ggml.tokens'][1])}|{words_id(g)}"
    # An hour of silence is fine: `bench` also writes texts for which nobody needs a guess.
    serve(model, a.listen, a.allow, a.hours * 3600, about=about, idle=3600, session=guessing_session, say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))


def connect(a):
    """Load the last stage and the guesser, call the far stages, and make sure that all parts belong together."""
    from .keeper import Chain
    g = weights(a.model)
    first, end, total = g.part()
    if end != total or not first:
        sys.exit("the model given to `run` and `bench` must be the last stage")
    g.close()   # all we need now is in its header
    library = open_library(a)
    last = load(a, library, a.model, "rows", "scores")
    if last.goes_back:
        a.copy = 24 if a.copy is None else a.copy
    elif a.guesser or a.far_guesser or a.copy:
        sys.exit(f"{g.arch} {NO_WAY_BACK}, and a wrong guess must be taken back. Write plainly: leave out --guesser, --far-guesser and --copy")
    else:
        a.copy = 0
    small = None
    if a.guesser:
        must_fit(*same_words(g, weights(a.guesser)))
        small = load_guesser(a, library)
    if a.far_guesser:
        from .far_guess import FarGuesser
        try:
            small = FarGuesser(a.far_guesser)
        except EOFError:
            sys.exit("The far guesser answered and hung up at once. Look at its window: it says `refused` and your address if --allow names another one.")
        except OSError as problem:
            sys.exit(f"Could not reach the far guesser: {problem}. Is `latarnik guesser` running there and `ready`? Does its firewall let this machine in?")
        _, _, count, name = small.about.split("|")
        must_fit(*far_same_words(g, int(count), name))
        small.words = int(count)
    try:
        chain = Chain(a.stage, last, a.context)
    except EOFError:
        sys.exit("A far machine answered and hung up at once. Look at its window: it says `refused` and your address if --allow names another one.")
    except OSError as problem:
        sys.exit(f"Could not reach a far stage: {problem}.\nIs `latarnik stage` running there and `ready`? Is its address right? Does its firewall let this machine in?")
    at = 0
    for where, about in zip(a.stage, chain.about):
        _, source, one, two, _ = about.split("|")
        if source != g.fingerprint() or int(one) != at:
            sys.exit(f"{where[0]}:{where[1]} holds blocks {one} to {int(two) - 1} of {source}; expected blocks from {at} of {g.fingerprint()}")
        at = int(two)
    if at != first:
        sys.exit(f"the far stages end at block {at}, and mine begins at {first}")
    return chain, last, small


def hang_up(a, chain, small):
    """Say goodbye to the far machines, or the end of a good run looks like a fault in their windows."""
    chain.close()
    if a.far_guesser:
        small.close()


def settings(a):
    return dict(ahead=a.ahead, sure=a.sure, copy=a.copy, shortest=a.copy_match)


class Printer:
    """Prints a text that arrives token by token.

    Two traps: one character may be spread over several tokens, and some vocabularies drop the space in front of the first
    token of every call. So we always decode together with the token before, and print the difference."""

    def __init__(self, text, before):
        self.text, self.before, self.waiting = text, list(before), []

    def __call__(self, word):
        self.waiting.append(word)
        piece = self.text(self.before + self.waiting)[len(self.text(self.before)):]
        if not piece.endswith("\ufffd"):
            print(piece, end="", flush=True)
            self.before, self.waiting = self.waiting, []


def command_run(a):
    from .keeper import generate
    chain, last, small = connect(a)
    text = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else a.prompt
    prompt = last.tokens(TEMPLATES[a.template].format(text))
    try:
        _, info = generate(chain, prompt, a.words, small, on_word=Printer(last.text, prompt[-1:]), **settings(a))
        lost = getattr(small, "gone", False)   # asked before we hang up ourselves
    finally:
        hang_up(a, chain, small)
    print("\n\n" + f"[{info['words']} tokens, {info['per_second']:.1f} per second, first after {info['first_word']:.2f} s; "
          f"guessed {info['guessed']}, copied {info['copied']}, right {info['right']}]", file=sys.stderr)
    if lost:
        print("The far guesser went away, and the text went on without it. Look at its window: is its --context as large as yours, and its time not over?", file=sys.stderr)


def command_bench(a):
    from .keeper import generate
    doc = read_plan(a.plan) if a.plan else None
    if doc:
        if a.far_guesser:
            print("No plan knows of a guesser on a machine of its own. I compare only writing without guesses with this plan.", file=sys.stderr)
        g = weights(a.model)
        as_planned(doc, model=g.fingerprint(), context=a.context, threads=a.threads, guesser=weights(a.guesser).fingerprint() if a.guesser else None,
                   experts_in_ram=a.experts_in_ram, expert_cache=a.expert_cache, blocks=[g.part()[:2]], versions={doc["parts"][-1]["name"]: __version__})
    with open(a.tasks, encoding="utf-8") as f:   # before anything large is loaded
        tasks = json.load(f)
    chain, last, small = connect(a)
    home = chain.links[0].getsockname()[0]   # this machine's address, as the far ones see it
    if doc:
        try:
            as_planned(doc, blocks=[tuple(map(int, about.split("|")[2:4])) for about in chain.about] + [g.part()[:2]],
                       versions={s["name"]: about.split("|")[0].replace("latarnik ", "", 1) for s, about in zip(doc["parts"], chain.about)})
        except ValueError:
            hang_up(a, chain, small)
            raise
        if any(doc["model"]["experts"]):
            print("I cannot see --experts-in-ram of the far machines. The plan needs " + ", ".join(f"{s['name']}: {s['in_ram']}" for s in doc["parts"][:-1]), file=sys.stderr)
    modes = {"plain": dict(small=None, copy=0)}
    if a.copy:
        modes["copying"] = dict(settings(a), small=None)
    if small:
        modes["guessing"] = dict(settings(a), small=small)
    rows, first = [], {}
    try:
        generate(chain, last.tokens(TEMPLATES[a.template].format("Say hello.")), 12, copy=0)
        for turn in range(a.rounds):
            for name, text in tasks.items():
                prompt = last.tokens(TEMPLATES[a.template].format(text))
                for mode in (list(modes) if turn % 2 == 0 else list(modes)[::-1]):
                    words, info = generate(chain, prompt, a.words, **modes[mode])
                    if mode == "guessing" and getattr(small, "gone", False):   # or the guesser would get the blame for a text without guesses
                        raise EOFError(f"the far guesser went away, so the numbers for guessing would be wrong. Look at its window. The runs before this one are in {a.out}")
                    first.setdefault(name, words)
                    differs = next((i for i, (x, y) in enumerate(zip(words, first[name])) if x != y), None)
                    rows.append(dict(task=name, mode=mode, round=turn, prompt=len(prompt), differs_at=differs,
                                     text=hashlib.sha256(str(words).encode()).hexdigest()[:12], **info))
                    with open(a.out, "w", encoding="utf-8") as f:   # after every run: a lost evening teaches this
                        json.dump(dict(latarnik=__version__, engine=last.library.name, stages=chain.about, settings=settings(a), rows=rows), f, indent=1)
    finally:
        hang_up(a, chain, small)
    print(f"{'task':12}" + "".join(f"{m:>28}" for m in modes) + "   tokens per second: median [lowest to highest]")
    for name in tasks:
        line = f"{name:12}"
        for mode in modes:
            v = [r["per_second"] for r in rows if r["task"] == name and r["mode"] == mode]
            line += f"{statistics.median(v):10.1f} [{min(v):5.1f} to {max(v):5.1f}]"
        print(line)
    if doc:
        confirm(a, doc, rows, home)


def as_planned(doc, **real):
    wrong = differences(doc, **real)
    if wrong:
        raise ValueError("this run is not the one that was planned. " + "; ".join(wrong))


def confirm(a, doc, rows, home):
    """Compare a run with its plan, write down the result, and say what to do next. home: this machine's own address."""
    size = doc["model"]
    result = check(size, doc["cards"], doc, [r for r in rows if r["mode"] == "plain"])
    print("\n" + "\n".join(verdict(doc, result)))
    note = dict(made=time.strftime("%Y-%m-%d"), state=result["state"], tokens_per_second=round(1e3 / result["turn"], 2), ms=[round(x, 2) for x in result["real"]])
    save(a.plan, dict(doc, state=result["state"], checks=doc["checks"] + [note]))   # the measurements stay as they were
    over = result["state"].startswith("over")
    mode, sentences = ("guessing", []) if over else guess_or_not(rows)   # a card that is too full says nothing about guessing
    guessing = mode == "guessing" and bool(a.guesser)
    unplanned = mode == "guessing" and bool(a.far_guesser)   # nobody has measured that guesser, and a cut for plain writing may be worse with it
    new = again(size, result, guessing) if over or not unplanned else None
    if new and len(new["parts"]) > 1:
        path, cuts = free_name(a.plan), " and ".join(map(str, new["cuts"]))
        save(path, document(size, result["cards"], new, result["network_ms"]))
        print("\nWith what this run has taught, "
              + (f"I expect a cut at {cuts} to be better with guessing. Without guessing it would write {speed(new)[0]:.1f} tokens per second, and this run wrote {1e3 / result['turn']:.1f}. "
                 if guessing else f"a cut at {cuts} should be faster: {speed(new)[0]:.1f} tokens per second without guessing, and this run wrote {1e3 / result['turn']:.1f}. ")
              + f"It is a proposal again, in {path}. Stop the far stages, then:")
        where = {s["name"]: address for s, address in zip(doc["parts"], a.stage + [(home, 50100)])}
        show(commands(size, result["cards"], new, re.sub(r"\.stage\d+of\d+(?=\.gguf$)", "", os.path.basename(a.model)), path, a.template, where, a.engine, a.guesser,
                      Gguf(a.model).arch not in CAN_BE_CUT, a.far_guesser))
    elif new:
        print(f"\nWith what this run has taught, {names(new)[0]} alone should be faster: {speed(new)[0]:.1f} tokens per second.")
    elif over:
        print("\nI know no faster cut for these machines.")
    if over and a.far_guesser:
        print("\nIf your guesser runs on one of these machines, it takes memory there, and the plan does not know that.")
    if not over:
        if unplanned:
            sentences.append("That guesser runs on a machine of its own, and plans are made for writing without it. So I do not know whether another cut would be better with it: try one by hand.")
        if a.guesser and mode != "guessing":
            me = doc["parts"][-1]["name"]
            mib = next(c["guesser"]["mib"] for c in doc["cards"] if c["name"] == me and c["guesser"])
            sentences.append(f"But this cut was made for guessing, and the guesser takes {mib:,} MiB on {me}. Without it another cut may be faster, or one machine less may be enough: "
                             f"measure {me} once more without --guesser, into {me}.plain.json, and plan with that file.")
        print("\n" + "\n".join(sentences + ["Two texts, one minute: heat and other texts may change this."]))
        words = ["latarnik", "run", plain_name(a.model, "SIMPLE_NAME.gguf"), "--engine", plain_name(a.engine, "FOLDER"), "--context", a.context, "--threads", a.threads]
        words += [w for host, port in a.stage for w in ("--stage", f"{host}:{port}")] + ["--template", a.template]
        words += ["--experts-in-ram", a.experts_in_ram] if a.experts_in_ram else []
        if mode == "guessing":
            words += ["--far-guesser", "{}:{}".format(*a.far_guesser)] if a.far_guesser else ["--guesser", plain_name(a.guesser, "GUESSER.gguf")]
        words += ["--copy", 0] if mode == "plain" else [w for key, usual in (("ahead", 3), ("sure", 1.0), ("copy", 24), ("copy_match", 4)) if getattr(a, key) not in (None, usual)
                                                       for w in ("--" + key.replace("_", "-"), getattr(a, key))]
        line = quoted(words + ["--prompt", "Why does a lighthouse turn?"])
        print("\n".join([line] + hints([line])))


def free_name(path):
    """plan.json, plan.2.json, plan.3.json: the first that does not exist yet."""
    stem, number = re.fullmatch(r"(.*?)(?:\.(\d+))?(?:\.json)?", path).groups()
    number = int(number or 1) + 1
    while os.path.exists(f"{stem}.{number}.json"):
        number += 1
    return f"{stem}.{number}.json"


def hints(lines):
    """What a person has to know about the words that stand for something else in these lines."""
    text = "\n".join(lines)
    words = sorted(set(re.findall(r"\b(?:FOLDER|GUESSER\.gguf|[A-Za-z0-9_-]+_ADDRESS)\b", text)))
    out = [f"Write your own values for {', '.join(words)}." + (" FOLDER is where llama.cpp is on that machine." if "FOLDER" in words else "")] if words else []
    if "SIMPLE_NAME." in text:
        out.append("SIMPLE_NAME stands for a file whose present name a command window could misunderstand. Rename it first: letters, digits, spaces, dots and - are fine.")
    return out


def show(lines):
    """Lines to copy. What belongs to one machine stands under its name."""
    before = None
    for where, line in lines:
        if where != before:
            print(f"{where}:")
        print(f"  {line}")
        before = where
    for hint in hints(line for _, line in lines):
        print(hint)
    print("Each far machine needs one open port, for the last machine only: step 3 of the README.")


def command_pattern(a):
    g = Gguf(a.model)
    must_be_safe_to_cut(g, a.unchecked)
    out = a.out or os.path.splitext(os.path.basename(a.model))[0] + ".pattern.gguf"
    print(f"{out}: {pattern(g, out) / 1e6:.1f} MB. Copy it to every far machine, and measure there:")
    line = quoted(["latarnik", "measure", plain_name(os.path.basename(out), "SIMPLE_NAME.pattern.gguf"), "--engine", "FOLDER", "--context", 4096, "--out", "NAME.json"])
    print("\n".join(["  " + line] + hints([line])))


def command_measure(a):
    from .engine import Library
    from .measure import START, Trial, card_mib, ram_mib, time_guesses, walk
    name = os.path.basename(a.out).split(".")[0]
    if not re.fullmatch(NAME, name) or not a.out.endswith(".json"):
        sys.exit("--out NAME.json: the part before the first dot is the machine's name, up to 20 letters, digits, - and _")
    if a.guesser and not a.last:
        sys.exit("--guesser needs --last: the guesser runs on the machine that you type on")
    if a.context < 2 * START:
        sys.exit(f"measure with the context that you will use, and with at least {2 * START}")
    g = Gguf(a.model)
    good, why = can_cut(g)
    if not good and not g.stored:   # a pattern has been through this question already
        sys.exit(f"I will not cut this model: {why}")
    if a.guesser:
        small = weights(a.guesser)
        if g.streams() > 1:
            sys.exit(f"{g.arch} {NO_WAY_BACK}, so nothing can guess for it: measure without --guesser")
        must_fit(*same_words(g, small))
    library, size = Library(a.engine), sizes(g)
    if not library.cards:
        sys.exit(f"No graphics card found, and `measure` needs one. {NO_CARD}")
    if len(library.cards) != 1:
        sys.exit(f"I see {len(library.cards)} graphics cards. Version 1 plans for exactly one graphics card. With several, show one: CUDA_VISIBLE_DEVICES=0")
    say = lambda text: print(time.strftime("%H:%M:%S"), text, flush=True)
    before, ram, label = card_mib(library), ram_mib(), lambda text: re.sub("[^ -~]", "?", text)[:120]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine.py"), "rb") as f:
        code = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:12]   # git may give Windows other line ends
    card = dict(latarnik_card=1, name=name, role="last" if a.last else "far", complete=False, made=time.strftime("%Y-%m-%d"), latarnik=__version__, code=code,
                engine=label(library.name), source=size["source"], file="pattern" if g.stored else "model", gpu=label(library.cards[0][0]), total=library.cards[0][2],
                free=before, ram=ram, context=a.context, batch=BATCH, threads=a.threads, guesser=None, points=[])
    save(a.out, card)   # if this file cannot be written, say so now
    say(f"{card['gpu']}: {before:,} of {card['total']:,} MiB are free, and {ram:,} MiB of RAM")
    if a.guesser:
        loaded = load_guesser(a, library)   # it stays there, as it will in real life
        card["guesser"] = dict(source=small.fingerprint(), ms=time_guesses(loaded, a.seconds / 2), mib=max(0, before - card_mib(library)))
        say(f"the guesser: {card['guesser']['ms']:.2f} ms per guess, {card['guesser']['mib']:,} MiB")

    def keep(points, free):
        card.update(points=points, free=free)
        save(a.out, card)

    def trial(path, takes, gives, in_ram):
        return load(argparse.Namespace(**dict(vars(a), experts_in_ram=in_ram, expert_cache=0)), library, path, takes, gives, trial=True)
    with Trial(g, size, card["role"], trial, lambda: card_mib(library), before, a.work, a.seconds, say) as attempt:
        keep(*walk(size, card["role"], before, ram, a.context, attempt, keep, say))
    card["complete"] = True
    save(a.out, clean_card(card, size["blocks"]))   # nothing is written that `plan` would refuse
    good = [p for p in card["points"] if p["ok"]]
    if card["free"] < before:
        say(f"This card holds less than it says. I plan with {card['free']:,} MiB instead of {before:,}.")
    if len({p["end"] - p["first"] for p in good}) < 2:
        say(f"{name}: {'only the smallest' if good else 'no'} stage ran well. Close other programs and measure again, or plan without this machine.")
    if any(spread(p) > 0.15 for p in good):
        say(f"Readings differ by {max(map(spread, good)):.0%}: something else uses this card, or it gets slower as it gets warm.")
    if not all(p["finite"] for p in good):
        say("The trial weights gave infinite numbers. The speed may be wrong; the confirming run decides.")
    say(f"written: {a.out}. Bring it to the machine where you plan.")


def nothing_fits(size, cards, network_ms):
    """Why there is no plan, and what would help."""
    missing, last = short(size, cards), next(c for c in cards if c.role == "last")
    if missing > 0:
        what = "MiB" if short(size, cards, ram=False) > 0 or not any(size["experts"]) else "MiB of RAM"
        return (f"Nothing fits. You are about {missing:,.0f} {what} short. Half the context saves about {sum(size['kv']) * last.context / 2 / MIB:,.0f} MiB"
                + (f", no guesser {last.data['guesser']['mib']:,}" if last.data["guesser"] else "") + ". Or add a machine")
    near = min((x for n in range(1, len(cards) + 1) for x in [closest(size, cards, n, network_ms)] if x), key=lambda x: x["missing"], default=None)
    if near and near["missing"]:
        return (f"No cut fits. The closest one: {', '.join(near['names'])}" + (f", cut at {' and '.join(map(str, near['cuts']))}" if near["cuts"] else "")
                + f". It is about {near['missing']:,.0f} MiB short on {' and '.join(near['who'])}{' together' * (len(near['who']) > 1)}. Close other programs there and measure again, or add a machine")
    return "No cut fits between the sizes that ran well on these machines. Close other programs there and measure again, or add a machine"


def command_plan(a):
    g = Gguf(a.model)
    if "latarnik.first" in g.meta:
        sys.exit("this is a stage. Plan with the whole model, or with its pattern")
    size, network_ms = sizes(g), TRIP_MS if a.network_ms is None else a.network_ms
    datas, warnings = read_cards(size, a.cards)
    for name, _ in a.address:
        if name not in {d["name"] for d in datas}:
            sys.exit(f"--address {name}: no card file has this name. I have {', '.join(d['name'] for d in datas)}")
    cards, weak = [], []
    for d in datas:
        try:
            cards.append(Card(size, d))
        except ValueError as problem:
            weak.append(f"{d['name']} is left out. {problem}")
    if not any(c.role == "last" for c in cards):
        raise ValueError(". ".join(weak))
    warnings += weak
    warnings += [f"{c.name}: its readings differ by more than 15%. Something else used this card, or it gets slower as it gets warm." for c in cards if c.unsteady]
    warnings += [f"{d['name']}: the trial weights gave infinite numbers. The speed may be wrong; the confirming run decides." for d in (c.data for c in cards) if not all(p["finite"] for p in d["points"])]
    others = []
    if any(c.data["guesser"] for c in cards):   # the same machine may have been measured with a guesser and without
        others = [c for c in cards if c.role == "far" or not c.data["guesser"]]
        cards = [c for c in cards if c.role == "far" or c.data["guesser"]]
    each, without = best(size, cards, network_ms), best(size, others, network_ms)
    if without and not each:
        warnings.append("With the guesser nothing fits. This is a plan without it.")
        cards, each, without = others, without, {}
    for text in warnings:
        print("Careful: " + text, file=sys.stderr)
    chosen = choose(each, a.machines)
    if not each:
        sys.exit(nothing_fits(size, cards, network_ms))
    if not chosen:
        sys.exit(f"Nothing fits on exactly {a.machines} of these machines. Possible: {', '.join(map(str, each))}")
    model = re.sub(r"\.pattern(?=\.gguf$)", "", a.model)
    print("\n".join(page(os.path.splitext(os.path.basename(model))[0], size, cards, chosen, each, "ASSUMED: a 1 Gbps cable" if a.network_ms is None else "with your --network-ms",
                         choose(without, a.machines), network_ms)), flush=True)
    datas = [c.data for c in cards]
    if len({c.name for c in cards}) > 3:
        print("How steady is that? I plan again with every machine a little different. This can take half a minute.", file=sys.stderr, flush=True)
    print(moves(chosen, steady(size, datas, network_ms, a.machines)))
    save(a.out, document(size, datas, chosen, network_ms))
    if len(chosen["parts"]) == 1:
        in_ram = chosen["parts"][0]["in_ram"]
        print(f"Use {names(chosen)[0]} alone. You do not need Latarnik for this model." + (f" In llama.cpp itself: --n-cpu-moe {in_ram}" if in_ram else ""))
        return
    print(f"Written: {a.out}. To find out whether this is true:")
    template = g.meta.get("tokenizer.chat_template", b"")
    show(commands(size, datas, chosen, model, a.out, "chatml" if b"<|im_start|>" in template else "gemma4" if b"<|turn>" in template else "none", dict(a.address),
                  unchecked=g.arch not in CAN_BE_CUT))


def command_same_words(a):
    good, why = same_words(Gguf(a.model), Gguf(a.guesser))
    print("yes:" if good else "NO:", why)
    sys.exit(0 if good else 1)


def command_verify(a):
    """Whole model against its stages on this machine, one word at a time: same words, same scores?"""
    import numpy as np
    for path in (a.model, *a.stages):
        weights(path).close()
    library = open_library(a)
    whole = load(a, library, a.model, "tokens", "scores", most_scores=1)
    prompt = whole.tokens(open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else a.prompt)
    if len(prompt) + a.words > a.context:
        sys.exit(f"{len(prompt)} tokens in and {a.words} out do not fit into --context {a.context}")

    def write(stages):
        words, scores, done = list(prompt), [], 0
        while len(scores) < a.words:
            x = words[done:done + whole.batch]   # a long prompt goes in piece by piece
            at, done = done, done + len(x)
            for s in stages:
                x = s.run(x, at, last_only=True) if s.gives == "scores" else s.run(x, at)
            if done == len(words):
                scores.append(x[0].copy())
                words.append(int(x[0].argmax()))
        return words[len(prompt):], scores
    want, want_scores = write([whole])
    whole.close()
    stages = [load(a, library, p, "rows" if i else "tokens", "rows" if i + 1 < len(a.stages) else "scores", most_scores=1) for i, p in enumerate(a.stages)]
    got, got_scores = write(stages)
    same = sum(x == y for x, y in zip(want, got))
    largest = max(float(np.abs(x - y).max()) for x, y, w, g in zip(want_scores, got_scores, want, got) if w == g) if same else float("nan")
    print(f"same words: {same} of {a.words}; largest difference of any score: {largest}")
    sys.exit(0 if want == got else 1)


def parser():
    p = argparse.ArgumentParser(prog="latarnik", description="One language model over several machines on an ordinary network.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, run, text, *parts):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(run=run)
        for part in parts:
            part(q)
        return q

    def basic(q):
        q.add_argument("--engine", required=True, metavar="FOLDER", help=f"folder with the official llama.cpp library, release {BUILDS}")
        q.add_argument("--context", type=within(1, 1 << 30, int), default=4096, help="tokens of memory for prompt and answer; the same on every machine (default 4096)")
        q.add_argument("--threads", type=within(1, 4096, int), default=4)

    def machine(q):
        basic(q)
        q.add_argument("--processor", action="store_true", help="run even without a graphics card")
        q.add_argument("--experts-in-ram", type=within(0, 10000, int), default=0, metavar="N", help="models with experts: those of the first N blocks of this stage stay in RAM")
        q.add_argument("--expert-cache", type=within(0, 1 << 30, int), default=0, metavar="MIB", help="graphics memory for the busiest of those experts")
        q.add_argument("--no-warm-up", action="store_true", help="do not read those experts once at the start; new texts are then slower until their experts are in RAM (with --expert-cache llama.cpp may have read them already)")

    def far(q):
        q.add_argument("model", help="the last stage")
        q.add_argument("--stage", type=address, action="append", required=True, metavar="HOST:PORT", help="a far stage; repeat it, in order")
        one = q.add_mutually_exclusive_group()
        one.add_argument("--guesser", metavar="GGUF", help="a small model with the same words, on this machine")
        one.add_argument("--far-guesser", type=address, metavar="HOST:PORT", help="a machine where `latarnik guesser` runs")
        q.add_argument("--template", choices=TEMPLATES, default="none", help="how the prompt is wrapped; look into your model's own chat template")
        q.add_argument("--words", type=int, default=256, help="how many tokens to write (default 256)")
        q.add_argument("--ahead", type=within(0, BATCH - 1, int), default=3, help="how far the guesser may run ahead (default 3)")
        q.add_argument("--sure", type=float, default=1.0, help="it stops when its two best words are closer than this (default 1)")
        q.add_argument("--copy", type=int, help="how many words to copy ahead when the text repeats itself; 0: never (default 24, and 0 for models that cannot take back words)")
        q.add_argument("--copy-match", type=int, default=4, help="how many words must match before copying (default 4)")

    q = add("info", command_info, "what is in this file, and can it be cut?")
    q.add_argument("model")
    q = add("slice", command_slice, "cut a model into stages")
    q.add_argument("model")
    q.add_argument("--at", type=int, nargs="+", required=True, metavar="BLOCK", help="the first block of each following stage")
    q.add_argument("--out", default=".")
    q.add_argument("--unchecked", action="store_true", help="cut even if nobody has checked this architecture")
    for name, command, text in (("stage", command_stage, "hold a stage and wait for the coordinator"),
                                ("guesser", command_guesser, "hold a small model that guesses for a coordinator")):
        q = add(name, command, text, machine)
        q.add_argument("model")
        q.add_argument("--listen", type=home_address, required=True, metavar="IP:PORT", help="this machine's own address on the home network")
        q.add_argument("--allow", type=private, required=True, metavar="IP", help="the one machine that may connect")
        q.add_argument("--hours", type=float, default=2, help="it stops by itself after this (default 2)")
    q = add("run", command_run, "write a text", far, machine)
    one = q.add_mutually_exclusive_group(required=True)
    one.add_argument("--prompt")
    one.add_argument("--prompt-file")
    q = add("bench", command_bench, "measure plain, copying and guessing on a list of tasks", far, machine)
    q.add_argument("--tasks", default="bench/tasks.json", help="a JSON file with prompts (default bench/tasks.json, so start it in the repository folder)")
    q.add_argument("--rounds", type=within(1, 1000, int), default=3)
    q.add_argument("--plan", metavar="JSON", help="what `plan` has written: compare this run with it, and plan again")
    q.add_argument("--out", required=True, metavar="JSON")
    q = add("pattern", command_pattern, "write a small file with the shape of a model, for measuring on machines that do not have it")
    q.add_argument("model")
    q.add_argument("--out", metavar="GGUF", help="default: the name of the model with .pattern")
    q.add_argument("--unchecked", action="store_true", help="even if nobody has checked this architecture")
    q = add("measure", command_measure, "try a few stages on this machine, and write down their speed and memory", basic)
    q.add_argument("model", help="the whole model, or its pattern")
    q.add_argument("--out", required=True, metavar="NAME.json", help="the card file; NAME is how the plan will call this machine")
    q.add_argument("--last", action="store_true", help="measure this machine as the one that you type on")
    q.add_argument("--guesser", metavar="GGUF", help="the small model that will run here; with --last. A guesser on a machine of its own is not measured")
    q.add_argument("--work", default=".", metavar="FOLDER", help="where trial stages are written and deleted again; they can be as large as the model")
    q.add_argument("--seconds", type=within(0.01, 3600), default=20, help="how long each trial stage is timed (default 20)")
    q = add("plan", command_plan, "where to cut? Proposes it from the card files of all machines")
    q.add_argument("model", help="the whole model, or its pattern")
    q.add_argument("cards", nargs="+", metavar="CARD", help="what `measure` has written; far machines in the order in which they will work")
    q.add_argument("--machines", type=within(1, MACHINES, int), metavar="N", help="use exactly N machines")
    q.add_argument("--network-ms", type=within(0, 1000), metavar="MS", help=f"network and waiting per far machine and word (default {TRIP_MS}, measured once at 1 Gbps)")
    q.add_argument("--address", type=named_address, action="append", default=[], metavar="NAME=IP[:PORT]", help="for the lines to copy; stored nowhere")
    q.add_argument("--out", default="plan.json", metavar="JSON")
    q = add("same-words", command_same_words, "can this small model guess for that big one?")
    q.add_argument("model")
    q.add_argument("guesser")
    q = add("verify", command_verify, "compare a whole model with its stages on one machine", machine)
    q.add_argument("model")
    q.add_argument("stages", nargs="+")
    one = q.add_mutually_exclusive_group()
    one.add_argument("--prompt", default="The three machines stood on one desk and")
    one.add_argument("--prompt-file", help="a longer text; qwen4exp leaves words out of its attention only after 2,048, so give it more than that")
    q.add_argument("--words", type=int, default=48)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # a model writes more than a Windows code page knows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        a.run(a)
    except (EOFError, ValueError, RuntimeError, OSError) as problem:   # expected trouble: a sentence, not a traceback
        why = f" ({problem.__cause__})" if problem.__cause__ else ""
        sys.exit(f"latarnik: {problem}{why}")
    except KeyboardInterrupt:
        sys.exit("stopped")


if __name__ == "__main__":
    main()
