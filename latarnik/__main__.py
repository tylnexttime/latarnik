"""python -m latarnik COMMAND ...   (see --help of each command)"""
import argparse
import hashlib
import ipaddress
import json
import os
import statistics
import sys
import time

from . import __version__
from .engine import BUILDS
from .gguf import Gguf, can_cut, check_stage, cut, same_words

TEMPLATES = {
    "none": "{}",
    "chatml": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
    "chatml-no-think": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "gemma4": "<bos><|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
}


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


def open_library(a):
    from .engine import Library
    library = Library(a.engine)
    for name, free, total in library.cards:
        print(f"graphics card: {name}, {free} of {total} MiB free; {library.name}", file=sys.stderr)
    if not library.cards and not a.processor:
        sys.exit("No graphics card found, so everything would run on the processor, and slowly. Usually the CUDA runtime is missing:\n"
                 "unpack the cudart archive of the same release next to ggml-cuda, in the CUDA version that fits your card.\n"
                 "If you really want the processor: --processor")
    return library


def describe(g):
    first, end, total = g.part()
    return f"latarnik {__version__}|{g.fingerprint()}|{first}|{end}|{total}"


def command_info(a):
    g = Gguf(a.model)
    good, why = can_cut(g)
    print(f"{g.arch}, {g.blocks} blocks, {os.path.getsize(a.model) / 1e9:.2f} GB, source {g.fingerprint()}, part {g.part()}")
    print(f"can be cut: {'yes' if good else 'NO'} ({why})")
    size = {}
    for name, _, _, _, n in g.tensors:
        key = int(name.split(".")[1]) if name.startswith("blk.") else name.split(".")[0]
        size[key] = size.get(key, 0) + n
    size.setdefault("output", size.get("token_embd", 0))   # one table for both
    print("MiB per block:", " ".join(f"{k}:{v / 2**20:.0f}" for k, v in size.items() if isinstance(k, int)))
    print(f"MiB of the output table, which only the last stage needs on its card: {size['output'] / 2**20:.0f}")


def command_slice(a):
    g = Gguf(a.model)
    good, why = can_cut(g)
    if not good and not a.unchecked:
        sys.exit(f"I will not cut this model: {why}.\nA wrong cut gives wrong words without any error. If you have read the source and know better: --unchecked")
    at = [0, *sorted(a.at), g.blocks]
    if any(first >= end for first, end in zip(at, at[1:])):
        sys.exit(f"--at takes different block numbers from 1 to {g.blocks - 1}")
    for first, end in zip(at, at[1:]):
        problem = check_stage(g, first, end)
        if problem:
            sys.exit(f"Blocks {first} to {end - 1} cannot be a stage: {problem}")
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.model))[0]
    for i, (first, end) in enumerate(zip(at, at[1:]), 1):
        path = os.path.join(a.out, f"{stem}.stage{i}of{len(at) - 1}.gguf")
        print(f"{path}: blocks {first} to {end - 1}{' and a probe' if end < g.blocks else ''}, {cut(g, path, first, end) / 1e9:.2f} GB", flush=True)


def load(a, library, path, takes, gives, context=None, experts=True):
    from .engine import Model
    extra = dict(experts_in_ram=a.experts_in_ram, expert_cache_mib=a.expert_cache) if experts else {}
    if gives == "rows":
        extra["probe"] = Gguf(path).blocks - 1
    return Model(library, path, takes, gives, context=context or a.context, threads=a.threads, **extra)


def command_stage(a):
    from .stage import leave_at, serve
    g = Gguf(a.model)
    first, end, total = g.part()
    if end == total:
        sys.exit("this is the last stage: it belongs to the machine that runs `latarnik run`")
    leave_at(time.time() + a.hours * 3600)
    model = load(a, open_library(a), a.model, "rows" if first else "tokens", "rows")
    serve(model, a.listen, a.allow, a.hours * 3600, about=describe(g), say=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))


def connect(a):
    """Load the last stage and the guesser, call the far stages, and make sure that all parts belong together."""
    from .guess import SmallModel
    from .keeper import Chain
    g = Gguf(a.model)
    first, end, total = g.part()
    if end != total or not first:
        sys.exit("the model given to `run` and `bench` must be the last stage")
    library = open_library(a)
    last = load(a, library, a.model, "rows", "scores")
    small = None
    if a.guesser:
        good, why = same_words(g, Gguf(a.guesser))
        if not good:
            sys.exit(f"this guesser does not fit: {why}")
        small = SmallModel(load(a, library, a.guesser, "tokens", "scores", experts=False))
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
    finally:
        chain.close()
    print("\n\n" + f"[{info['words']} tokens, {info['per_second']:.1f} per second, first after {info['first_word']:.2f} s; "
          f"guessed {info['guessed']}, copied {info['copied']}, right {info['right']}]", file=sys.stderr)


def command_bench(a):
    from .keeper import generate
    chain, last, small = connect(a)
    with open(a.tasks, encoding="utf-8") as f:
        tasks = json.load(f)
    modes = {"plain": dict(small=None, copy=0), "copying": dict(settings(a), small=None)}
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
                    first.setdefault(name, words)
                    differs = next((i for i, (x, y) in enumerate(zip(words, first[name])) if x != y), None)
                    rows.append(dict(task=name, mode=mode, round=turn, prompt=len(prompt), differs_at=differs,
                                     text=hashlib.sha256(str(words).encode()).hexdigest()[:12], **info))
                    with open(a.out, "w", encoding="utf-8") as f:   # after every run: a lost evening teaches this
                        json.dump(dict(latarnik=__version__, engine=last.library.name, stages=chain.about, settings=settings(a), rows=rows), f, indent=1)
    finally:
        chain.close()
    print(f"{'task':12}" + "".join(f"{m:>28}" for m in modes) + "   tokens per second: median [lowest to highest]")
    for name in tasks:
        line = f"{name:12}"
        for mode in modes:
            v = [r["per_second"] for r in rows if r["task"] == name and r["mode"] == mode]
            line += f"{statistics.median(v):10.1f} [{min(v):5.1f} to {max(v):5.1f}]"
        print(line)


def command_same_words(a):
    good, why = same_words(Gguf(a.model), Gguf(a.guesser))
    print("yes:" if good else "NO:", why)
    sys.exit(0 if good else 1)


def command_verify(a):
    """Whole model against its stages on this machine, one word at a time: same words, same scores?"""
    import numpy as np
    library = open_library(a)
    whole = load(a, library, a.model, "tokens", "scores")
    prompt = whole.tokens(a.prompt)

    def write(stages):
        words, scores = list(prompt), []
        new = words
        for _ in range(a.words):
            at, x = len(words) - len(new), new
            for s in stages:
                x = s.run(x, at, last_only=True) if s.gives == "scores" else s.run(x, at)
            scores.append(x[0].copy())
            words.append(int(x[0].argmax()))
            new = words[-1:]
        return words[len(prompt):], scores
    want, want_scores = write([whole])
    whole.close()
    stages = [load(a, library, p, "rows" if i else "tokens", "rows" if i + 1 < len(a.stages) else "scores") for i, p in enumerate(a.stages)]
    got, got_scores = write(stages)
    same = sum(x == y for x, y in zip(want, got))
    largest = max(float(np.abs(x - y).max()) for x, y, w, g in zip(want_scores, got_scores, want, got) if w == g) if same else float("nan")
    print(f"same words: {same} of {a.words}; largest difference of any score: {largest}")
    sys.exit(0 if want == got else 1)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):   # a model writes more than a Windows code page knows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="latarnik", description="One language model over several machines on an ordinary network.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, run, text, *parts):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(run=run)
        for part in parts:
            part(q)
        return q

    def machine(q):
        q.add_argument("--engine", required=True, metavar="FOLDER", help=f"folder with the official llama.cpp library, release {BUILDS}")
        q.add_argument("--context", type=int, default=4096, help="tokens of memory for prompt and answer; the same on every machine (default 4096)")
        q.add_argument("--threads", type=int, default=4)
        q.add_argument("--processor", action="store_true", help="run even without a graphics card")
        q.add_argument("--experts-in-ram", type=int, default=0, metavar="N", help="models with experts: those of the first N blocks of this stage stay in RAM")
        q.add_argument("--expert-cache", type=int, default=0, metavar="MIB", help="graphics memory for the busiest of those experts")

    def far(q):
        q.add_argument("model", help="the last stage")
        q.add_argument("--stage", type=address, action="append", required=True, metavar="HOST:PORT", help="a far stage; repeat it, in order")
        q.add_argument("--guesser", metavar="GGUF", help="a small model with the same words")
        q.add_argument("--template", choices=TEMPLATES, default="none", help="how the prompt is wrapped; look into your model's own chat template")
        q.add_argument("--words", type=int, default=256, help="how many tokens to write (default 256)")
        q.add_argument("--ahead", type=int, default=3, help="how far the guesser may run ahead (default 3)")
        q.add_argument("--sure", type=float, default=1.0, help="it stops when its two best words are closer than this (default 1)")
        q.add_argument("--copy", type=int, default=24, help="how many words to copy ahead when the text repeats itself; 0: never (default 24)")
        q.add_argument("--copy-match", type=int, default=4, help="how many words must match before copying (default 4)")

    q = add("info", command_info, "what is in this file, and can it be cut?")
    q.add_argument("model")
    q = add("slice", command_slice, "cut a model into stages")
    q.add_argument("model")
    q.add_argument("--at", type=int, nargs="+", required=True, metavar="BLOCK", help="the first block of each following stage")
    q.add_argument("--out", default=".")
    q.add_argument("--unchecked", action="store_true", help="cut even if nobody has checked this architecture")
    q = add("stage", command_stage, "hold a stage and wait for the coordinator", machine)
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
    q.add_argument("--rounds", type=int, default=3)
    q.add_argument("--out", required=True, metavar="JSON")
    q = add("same-words", command_same_words, "can this small model guess for that big one?")
    q.add_argument("model")
    q.add_argument("guesser")
    q = add("verify", command_verify, "compare a whole model with its stages on one machine", machine)
    q.add_argument("model")
    q.add_argument("stages", nargs="+")
    q.add_argument("--prompt", default="The three machines stood on one desk and")
    q.add_argument("--words", type=int, default=48)
    a = p.parse_args(argv)
    try:
        a.run(a)
    except (EOFError, ValueError, RuntimeError, OSError) as problem:   # expected trouble: a sentence, not a traceback
        why = f" ({problem.__cause__})" if problem.__cause__ else ""
        sys.exit(f"latarnik: {problem}{why}")
    except KeyboardInterrupt:
        sys.exit("stopped")


if __name__ == "__main__":
    main()
