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
    "deepseek": "<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cUser\uff5c>{}<\uff5cAssistant\uff5c></think>",   # without thinking
    "gemma4": "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
}


NO_WAY_BACK = "has blocks with a running state, which cannot take back words"
NO_CARD = ("Usually the CUDA runtime is missing:\n"
           "unpack the cudart archive of the same release next to ggml-cuda, in the CUDA version that fits your card.")


def address(text):
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError("expected HOST:PORT, for example 192.0.2.10:45100")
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
    return name, home_address(where if ":" in where else where + ":45100")


def weights(path):
    """A model file to work with, and not only its pattern."""
    g = Gguf(path)
    if g.meta.get("latarnik.source", b"").startswith(PATTERN.encode()):
        raise ValueError(f"{path}: this file has the shape of the model but not its weights. It is for `measure` and `plan` only")
    if "latarnik.kind" in g.meta:
        raise ValueError(f"{path} belongs to a model in files of one block: use `hold` and `write`, see docs/BLOCKS.md")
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
    from .stage import leave_at, serve, try_door
    g = weights(a.model)
    first, end, total = g.part()
    if end == total:
        sys.exit("this is the last stage: it belongs to the machine that runs `latarnik run`")
    g.close()   # all we need now is in its header
    try_door(a.listen)
    leave_at(time.time() + a.hours * 3600)
    model = load(a, open_library(a), a.model, "rows" if first else "tokens", "rows")
    serve(model, a.listen, a.allow, a.hours * 3600, about=describe(g), say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))


def command_guesser(a):
    from .far_guess import guessing_session
    from .stage import leave_at, serve, try_door
    g = weights(a.model)
    try_door(a.listen)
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
        where = {s["name"]: address for s, address in zip(doc["parts"], a.stage + [(home, 45100)])}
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
    print("Each far machine needs one open port, for the last machine only: step 3 of docs/STAGES.md.")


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


# A very large model in files of one block, with side doors (parts.py, doors.py, part_engine.py, part_chain.py)

def blocks_from(text):
    """"27-39" are blocks 27 to 39, both included. Gives the first and one past the last."""
    first, _, last = text.partition("-")
    if not first.isdigit() or not (last or first).isdigit() or int(last or first) < int(first):
        raise argparse.ArgumentTypeError(f"expected blocks like 27-39, and not {text}")
    return int(first), int(last or first) + 1


def command_blocks(a):
    from .parts import Source, split, sums
    model = Source(a.model)
    if model.gone:
        print(f"{model.gone} is not there, and only the lookup table is missing: give the parts another one with --engram")
    blocks, say = range(*a.blocks) if a.blocks else range(model.blocks), lambda *x: print(*x, flush=True)
    if a.out:
        return split(model, a.out, blocks, say)
    made = sums(model, blocks, say)
    with open(a.sums, "w", encoding="utf-8") as f:
        json.dump(made, f, indent=1)
    print(f"{a.sums}: {len(made)} checksums. On the machines that cut the same model: latarnik check FOLDER --against {os.path.basename(a.sums)}")


def command_share(a):
    from .parts import Folder, share
    share(Folder(a.folder, a.also), range(*a.blocks), say=lambda *x: print(*x, flush=True))


def command_check(a):
    from .parts import Folder, checksum, fault, is_shared
    folder, wrong, known = Folder(a.folder, a.also), 0, {}
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            known = json.load(f)
    for path in folder.files():
        why = fault(path, full=not a.quick)
        label = os.path.basename(path)[len(folder.name) + 1:-len(".gguf")]
        if not why and re.fullmatch(r"block-\d+", label) and is_shared(path) != os.path.exists(folder.file(label + "-up")):
            why = "its other half is missing: name both folders" if is_shared(path) else "it is whole, and another half lies beside it: run `share` again"
        if a.against and not why:   # both halves of a shared block still know the checksum of the whole one
            name = re.sub(r"-up\.gguf$", ".gguf", os.path.basename(path))
            if name not in known:
                why = f"{a.against} does not know it"
            elif known[name] != checksum(path):   # the file is as it was written, but what was read for it was not the same
                why = f"another checksum than in {a.against}: cut this file again (delete it, then `latarnik blocks`)"
        wrong += bool(why)
        print(f"{'NO: ' + why if why else 'good'}  {path}", flush=True)
    here = [i for i in range(folder.total) if os.path.exists(folder.file(f"block-{i:02}"))]
    print(f"model {folder.source.decode()}, blocks here: {' '.join(map(str, here)) or 'none'} of {folder.total}; {wrong} bad files"
          + (" (only samples were read; without --quick every byte is)" if a.quick else "")
          + (f"; the others are as in {a.against}" if a.against else ""))
    sys.exit(1 if wrong else 0)


def command_part(a):
    from .parts import Folder
    part = Folder(a.folder, a.also).part(*a.blocks, engram=a.engram)
    files = [os.path.abspath(path) for path in part.files]
    print(f"blocks {part.first} to {part.end - 1} of {part.total}: {len(files)} files, {sum(map(os.path.getsize, files)) / 1e9:.1f} GB")
    if part.end - part.first == part.total:
        print("For a reference from llama-server: the same batches as ours, or its rounding alone may look like a mistake of the parts. So add\n"
              "-ngl 99 -cmoe --no-op-offload -b 31 -ub 31 --ctx-checkpoints 0 -np 1 --cache-ram 0 -fit off, and its expert cache: --moe-cache-mib N --moe-cache-host-mib N\n"
              "On an RTX 50 card set GGML_CUDA_MMQ_PREC=q8 in the shell first: Latarnik does so for itself. -lv 4 shows what the expert cache says.\n")
        print(f'-m "{files[0]}" --shard "{",".join(files[1:])}"')


def parts_library(a):
    from .part_engine import be_exact, listen
    be_exact()
    library = open_library(a)
    listen(library, a.log, a.show)
    return library


def part_openers(a, folder, library, ranges, inputs_of=()):
    """For every range of blocks a function that loads them on this machine. inputs_of: the blocks that a drafter asks for."""
    from .meter import Meter
    from .part_chain import Here
    from .part_engine import PartModel, too_full

    def opener(n, blocks):
        each = lambda values: values[n] if len(values) > 1 else values[0]

        def load():
            part = folder.part(*blocks, engram=a.engram, say=lambda *x: print(*x, file=sys.stderr))
            meter, name, card = Meter(library, part.files), f"here {part.first}-{part.end - 1}", library.cards and not a.no_card
            problem = card and too_full(meter.cost(0).card, part.on_card >> 20, each(a.expert_cache))
            if problem:
                raise ValueError(f"{name}: {problem}")
            model = PartModel(library, part, a.context, a.batch, a.threads, each(a.expert_cache), each(a.expert_ram), a.words_back, not a.no_card, not a.no_pinning,
                              inputs_of=inputs_of if part.end == part.total else ())
            left = meter.cost(0).card
            if card:
                print(f"{name}: loaded, {left} MiB of the card are left" + ("" if left >= 300 else
                      ". CAREFUL: that is too little, and a card that is too full gets several times slower. Take a smaller --expert-cache"), file=sys.stderr)
            return Here(model, meter, name)
        return load
    for values in (a.expert_cache, a.expert_ram):
        if len(values) not in (1, len(ranges)):
            sys.exit(f"give one size for all parts on this machine, or {len(ranges)}, one for each")
    return [opener(n, blocks) for n, blocks in enumerate(ranges)]


def command_hold(a):
    from .part_chain import describe, session
    from .parts import Folder
    from .stage import leave_at, serve, try_door
    folder = Folder(a.folder, a.also)
    if a.blocks[1] == folder.total:
        sys.exit("the last part belongs to the machine that runs `latarnik write`")
    try_door(a.listen)
    leave_at(time.time() + a.hours * 3600)
    here = part_openers(a, folder, parts_library(a), [a.blocks])[0]()
    try:
        serve(here.model, a.listen, a.allow, a.hours * 3600, about=describe(here.model), session=session(here.meter), idle=3600,
              say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
    finally:
        here.close()   # llama.cpp tells how often its expert cache was right only now


def command_drafter(a):
    from .dspark import Drafter, describe, drafting_session
    from .stage import leave_at, serve, try_door
    try_door(a.listen)
    leave_at(time.time() + a.hours * 3600)
    d = Drafter(open_library(a), a.files, a.context, a.threads, draft=a.together)
    try:
        serve(d, a.listen, a.allow, a.hours * 3600, about=describe(d), session=drafting_session, idle=3600, say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
    finally:
        d.close()


def call_parts(a, folder, library):
    from .part_chain import There
    parts = []
    for where in a.far:
        try:
            parts.append(There(where, folder, a.patience, library.name))
        except EOFError:
            sys.exit(f"{where[0]} answered and hung up at once. Look at its window: it says `refused` and your address if --allow names another one.")
        except OSError as problem:
            sys.exit(f"Could not reach {where[0]}:{where[1]}: {problem}.\nIs `latarnik hold` running there and `ready`? Does its firewall let this machine in?")
    return parts


def call_drafter(a):
    from .dspark import FarDrafter
    try:
        drafter = FarDrafter(a.drafter, least=a.least)
    except (EOFError, OSError) as problem:
        sys.exit(f"Could not reach the drafter at {a.drafter[0]}:{a.drafter[1]}: {problem}.\nIs `latarnik drafter` running there and `ready`? Does its firewall let this machine in, and its --allow?")
    if drafter.context < a.context:
        print(f"CAREFUL: the drafter has room for {drafter.context} words only, and here a text may have {a.context}. Longer texts go on without its guesses. "
              f"Start `latarnik drafter` there with --context {a.context}", file=sys.stderr)
    return drafter


def open_chain(a, folder, ahead=False, inputs_of=()):
    """The far parts first, because a wrong address should not cost the minutes that loading takes."""
    from .meter import Lines
    from .part_chain import PartChain, check_ahead
    library = parts_library(a)
    parts = call_parts(a, folder, library)
    try:
        if ahead:
            check_ahead(parts[0] if parts else None)
        for load in part_openers(a, folder, library, a.here, inputs_of):
            parts.append(load())
        return PartChain(parts, Lines(a.lines) if a.lines else None)
    except BaseException:
        for p in parts:
            p.close()
        raise


def say_costs(chain):
    """What one word cost every machine, after the first word of the text."""
    for name in dict.fromkeys(h[1] for h in chain.history):
        mine = [(total, cost) for n, who, total, cost in chain.history if who == name and n == 1]
        if mine:
            middle = lambda f: statistics.median(f(*x) for x in mine)
            mean = lambda f: sum(f(*x) for x in mine) / len(mine)
            print(f"  {name:22} {mean(lambda t, c: t):7.0f} ms per word (middle {middle(lambda t, c: t):.0f}), of it computing {mean(lambda t, c: c.ms):.0f}; "
                  f"read {mean(lambda t, c: c.read) / 1e6:.0f} MB (drive {mean(lambda t, c: c.drive) / 1e6:.0f}); least free: RAM {min(c.ram for _, c in mine)} MiB, "
                  f"card {min(c.card for _, c in mine)} MiB", file=sys.stderr)


def texts_of(a):
    if a.prompt_file:
        return [open(path, encoding="utf-8").read() for path in a.prompt_file]
    return a.prompt or iter(lambda: input("\nyour text (empty: stop)> "), "")


def command_write(a):
    from .guess import copied_or_drafted, copying, spoiled
    from .part_chain import write
    from .parts import Folder
    if a.wrong_every and not a.ahead:
        sys.exit("--wrong-every spoils guesses, and without --ahead 1 there are none")
    if a.drafter and not a.ahead:
        sys.exit("--drafter guesses the next word, and without --ahead 1 nobody works on guesses")
    drafter = call_drafter(a) if a.drafter else None
    chain = open_chain(a, Folder(a.folder, a.also), a.ahead, drafter.inputs_of if drafter else ())
    last, saved = chain.parts[-1].model, []
    try:
        for text in texts_of(a):
            prompt, sums, guess = last.tokens(TEMPLATES[a.template].format(text)), [], copying() if a.ahead else None
            if drafter:
                guess = copied_or_drafted(guess, drafter.guess)
            if a.wrong_every:
                guess = spoiled(guess, a.wrong_every, last.words)
            words, info = write(chain, prompt, a.words, last.ends, Printer(last.text, prompt[-1:]), guess=guess,
                                on_scores=(lambda x: sums.append(hashlib.sha256(x.tobytes()).hexdigest()[:16])) if a.out else None)
            print(f"\n\n[{len(prompt)} tokens in, {info['words']} out, {info['per_second']:.2f} per second, first after {info['first_word']:.1f} s"
                  + (f"; guessed {info['guessed']}, right {info['right']}, wrong {info['wrong']}, of these computed and taken back {info['taken_back']}" if a.ahead else "") + "]", file=sys.stderr)
            say_costs(chain)
            if drafter:
                print("  " + drafter.report(), file=sys.stderr)
            saved.append({**info, "text": text, "prompt": prompt, "tokens": words, "checksums": sums, "answer": last.text(words), "settings": {k: str(v) for k, v in vars(a).items() if k != "run"}})
            if a.out:
                with open(a.out, "w", encoding="utf-8") as f:
                    json.dump(saved, f, indent=1)
    finally:
        chain.close()
        if drafter:
            drafter.close()


def command_reference(a):
    from .part_chain import PartChain, write
    from .parts import Folder
    from .reference import best, from_server
    folder = Folder(a.folder, a.also)
    text = TEMPLATES[a.template].format(open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else a.prompt)
    if a.server:
        made = from_server(a.server, text, a.words)
    else:
        if not a.engine:
            sys.exit("either --server, or --engine to run the whole model here")
        chain = PartChain([part_openers(a, folder, parts_library(a), [(0, folder.total)])[0]()])
        try:
            prompt, top, early = chain.parts[0].model.tokens(text), [], []
            words, info = write(chain, prompt, a.words, on_scores=lambda x: top.append(best(x)), on_reading=lambda x: early.append(best(x)))
            made = dict(made_by="the whole model on one machine", prompt=prompt, words=words, top=top, early=early, batch=chain.batch, timings=info,
                        answer=chain.parts[0].model.text(words))
        finally:
            chain.close()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(source=folder.source.decode(), text=text, **made), f, indent=1)
    print(f"{a.out}: {len(made['prompt'])} tokens in, {len(made['words'])} out, by {made['made_by']}; {made['timings']}")


def command_compare(a):
    from .parts import Folder
    from .reference import both, feed, judge, one_by_one, same_batches
    folder = Folder(a.folder, a.also)
    with open(a.reference, encoding="utf-8") as f:
        reference = json.load(f)
    if reference["source"] != folder.source.decode():
        sys.exit(f"this reference was made with model {reference['source']}, and here is {folder.source.decode()}")
    if a.one_by_one:
        reference = same_batches(reference, a.batch, a.exact)
        library = parts_library(a)
        openers = [lambda p=p: p for p in call_parts(a, folder, library)] + part_openers(a, folder, library, a.here)
        good, bad = one_by_one(openers, feed(reference, a.batch))
    else:
        chain = open_chain(a, folder)
        try:
            reference = same_batches(reference, chain.batch, a.exact)
            good, bad = both(chain, feed(reference, chain.batch))
            say_costs(chain)
        finally:
            chain.close()
    right, rows = judge(reference, good, bad, a.exact)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(right=right, rows=rows), f, indent=1)
    sys.exit(0 if right else 1)


def parser():
    p = argparse.ArgumentParser(prog="latarnik", description="One language model over several machines on an ordinary network.",
                                epilog="Two families of commands. Most models are cut into stages: info, slice, verify, stage, run, bench, with a `guesser` if you like, and pattern, measure "
                                "and plan say where to cut. DeepSeek-V4.1 lies in files of one block: blocks, check, share, part, hold, write, reference, compare, with a `drafter` if you like.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, run, text, *parts):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(run=run)
        for part in parts:
            part(q)
        return q

    def basic(q, needed=True, builds=BUILDS):
        q.add_argument("--engine", required=needed, metavar="FOLDER", help=f"folder with the official llama.cpp library, release {builds}")
        q.add_argument("--context", type=within(1, 1 << 30, int), default=4096, help="tokens of memory for prompt and answer; the same on every machine (default 4096)")
        q.add_argument("--threads", type=within(1, 4096, int), default=4)

    def anywhere(q, needed=True, builds=BUILDS):   # `measure` needs a graphics card, and all the others may do without
        basic(q, needed, builds)
        q.add_argument("--processor", action="store_true", help="run even without a graphics card")

    def machine(q):
        anywhere(q)
        q.add_argument("--experts-in-ram", type=within(0, 10000, int), default=0, metavar="N", help="models with experts: those of the first N blocks of this stage stay in RAM")
        q.add_argument("--expert-cache", type=within(0, 1 << 30, int), default=0, metavar="MIB", help="graphics memory for the busiest of those experts")
        q.add_argument("--no-warm-up", action="store_true", help="do not read those experts once at the start; new texts are then slower until their experts are in RAM (with --expert-cache llama.cpp may have read them already)")

    def listening(q):
        q.add_argument("--listen", type=home_address, required=True, metavar="IP:PORT", help="this machine's own address on the home network")
        q.add_argument("--allow", type=private, required=True, metavar="IP", help="the one machine that may connect")
        q.add_argument("--hours", type=float, default=2, help="it stops by itself after this (default 2)")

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
    for name, command, text in (("stage", command_stage, "hold a stage and wait for `run` or `bench` on another machine"),
                                ("guesser", command_guesser, "hold a small model with the same words, which guesses for `run` or `bench` on another machine")):
        q = add(name, command, text, machine, listening)
        q.add_argument("model")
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

    def holder(q, needed=True):   # a machine that holds parts
        anywhere(q, needed, "b13880")
        q.add_argument("--expert-cache", type=within(0, 1 << 30, int), nargs="+", default=[0], metavar="MIB", help="graphics memory for the busiest experts (several parts here: one size for each)")
        q.add_argument("--expert-ram", type=within(0, 1 << 30, int), nargs="+", default=[0], metavar="MIB", help="llama.cpp's tier of experts in RAM, between the card and the disk")
        q.add_argument("--engram", metavar="FILE", help="the file with the lookup table, for the part that needs it; it is read where it is")
        q.add_argument("--batch", type=within(1, 31, int), default=31, help="words read at once, at most 31 (default); fewer if the expert cache is small")
        q.add_argument("--words-back", type=within(0, 29, int), metavar="N", help="how many words can be taken back; `write --ahead 1` needs one on the first machine (default 4, with small batches fewer, "
                       "but at least 1 if the expert cache has room for 3 words at once)")
        q.add_argument("--no-card", action="store_true", help="compute on the processor although there is a card")
        q.add_argument("--no-pinning", action="store_true", help="without --expert-ram, Windows would pin experts of the first blocks in RAM: do not")
        q.add_argument("--log", metavar="FILE", help="all messages of llama.cpp")
        q.add_argument("--show", type=int, choices=(2, 3, 4), default=3, help="which of them to show here: 2 all, 3 warnings (default), 4 errors. What concerns the expert cache is always shown")

    def chained(q):
        q.add_argument("--far", type=address, action="append", default=[], metavar="HOST:PORT", help="a machine where `latarnik hold` runs; repeat it, in order")
        q.add_argument("--here", type=blocks_from, nargs="+", required=True, metavar="BLOCKS", help="the blocks that this machine holds, for example 27-39; several parts: 0-26 27-39")
        q.add_argument("--patience", type=within(1, 1e6), default=900, help="seconds to wait for one answer (default 900)")
        q.add_argument("--lines", metavar="CSV", help="add a line for every batch and machine: milliseconds, bytes from the disk, free memory")

    def wrapped(q):
        q.add_argument("--template", choices=TEMPLATES, default="none", help="how the prompt is wrapped; `deepseek` for DeepSeek-V4.1")
        q.add_argument("--words", type=int, default=64, help="how many tokens to write (default 64)")

    def files(q):
        q.add_argument("folder", help="the folder with the block files")
        q.add_argument("--also", nargs="+", default=[], metavar="FOLDER", help="more folders with files of the same model, for example on another drive")
    q = add("blocks", command_blocks, "cut a very large model (deepseek41) into files of one block")
    q.add_argument("model")
    one = q.add_mutually_exclusive_group(required=True)
    one.add_argument("--out", metavar="FOLDER")
    one.add_argument("--sums", metavar="JSON", help="write no blocks, only the checksums that they would have, for `check --against` on other machines")
    q.add_argument("--blocks", type=blocks_from, help="only these, for example 24-26 (default all)")
    q = add("check", command_check, "are the block files complete?", files)
    q.add_argument("--quick", action="store_true", help="only lengths and samples")
    q.add_argument("--against", metavar="JSON", help="the checksums from `blocks --sums`: was the same read from the drive here as there?")
    q = add("share", command_share, "lay a third of every block on the other of two drives, so that both read at the same time", files)
    q.add_argument("blocks", type=blocks_from, help="for example 0-26")
    q = add("part", command_part, "make a part from block files, and say which files it is made of", files)
    q.add_argument("blocks", type=blocks_from)
    q.add_argument("--engram", metavar="FILE")
    q = add("hold", command_hold, "hold a part and wait for `write` or `compare` on another machine", files)
    q.add_argument("blocks", type=blocks_from)
    holder(q)
    listening(q)
    q = add("drafter", command_drafter, "hold the draft model DSpark, which guesses for `write --ahead 1` on another machine", lambda q: anywhere(q, builds="b13880"), listening)
    q.add_argument("files", nargs="+", metavar="GGUF", help="the draft model, then NAME.words.gguf and NAME.output.gguf of the big model")
    q.add_argument("--together", type=within(1, 1 << 30, int), metavar="N", help="how many words it guesses together (default: as many as in its training, 5). Only the first is used; fewer are faster")
    q = add("write", command_write, "write texts with a model in parts; without a prompt it asks for them", files, chained, holder, wrapped)
    one = q.add_mutually_exclusive_group()
    one.add_argument("--prompt", nargs="+")
    one.add_argument("--prompt-file", nargs="+")
    q.add_argument("--ahead", type=int, choices=(0, 1), default=0, help="1: while this machine finds out the next word, the first one already works on a guess. That helps when a text "
                   "repeats itself, as edited code does; the words and their scores stay the same (default 0)")
    q.add_argument("--drafter", type=address, metavar="HOST:PORT", help="for --ahead 1: a machine where `latarnik drafter` runs. It guesses what cannot be copied")
    q.add_argument("--least", type=within(0, 1), default=0.0, metavar="0..1", help="use a guess of the drafter only if it is at least so sure (default 0: always)")
    q.add_argument("--wrong-every", type=within(0, 1 << 30, int), default=0, metavar="N", help="for tests of --ahead 1: make every Nth guess a wrong one. The checksums in --out must stay the same")
    q.add_argument("--out", metavar="JSON", help="save the texts, with a checksum of the scores of every word")
    q = add("reference", command_reference, "let the whole model write, and save words and scores for `compare`", files)
    holder(q, needed=False)
    wrapped(q)
    q.add_argument("--server", metavar="URL", help="ask a running llama-server instead, for example http://127.0.0.1:8080")
    one = q.add_mutually_exclusive_group(required=True)
    one.add_argument("--prompt")
    one.add_argument("--prompt-file")
    q.add_argument("--out", required=True, metavar="JSON")
    q = add("compare", command_compare, "feed the parts with a saved reference and compare words and scores, with a control that must fail", files, chained, holder)
    q.add_argument("--reference", required=True, metavar="JSON")
    q.add_argument("--one-by-one", action="store_true", help="only one part is in memory at a time")
    q.add_argument("--exact", action="store_true", help="for a reference of our own from THIS machine with the same settings: not the smallest difference is allowed")
    q.add_argument("--out", metavar="JSON", help="save all numbers")
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # a model writes more than a Windows code page knows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        for name in ("log", "lines", "sums") + ("out",) * (a.command in ("bench", "write", "reference", "compare")):   # not after half an hour of work
            if getattr(a, name, None):
                os.makedirs(os.path.dirname(os.path.abspath(getattr(a, name))), exist_ok=True)
        a.run(a)
    except (EOFError, ValueError, RuntimeError, OSError) as problem:   # expected trouble: a sentence, not a traceback
        why = f" ({problem.__cause__})" if problem.__cause__ else ""
        sys.exit(f"latarnik: {problem}{why}")
    except KeyboardInterrupt:
        sys.exit("stopped")


if __name__ == "__main__":
    main()
