"""Does the side door work on this machine's graphics card? A toy model answers in a minute, before 400 GB are at stake.

    python tests/on_the_card.py --engine FOLDER

It compares parts with the whole model on the same card, with and without llama.cpp's expert cache, and measures what looking through the
side door costs. To force the cache to read past the system's cache, as it does with a model larger than the RAM, set
LLAMA_MOE_CACHE_DIRECT_IO=1 before you start it.

Does the card compute well? The toy has the tensor types and the head sizes of the real model, and every machine rounds them a little differently. A model with
random weights makes much of little differences, so "the same words as on another machine" is the wrong question. The truth is the same
numbers in 32 bits; the card should not be further away from it than the processor is.
"""
import argparse
import os
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import toy_deepseek41 as toy
from latarnik.engine import Library
from latarnik.part_engine import PartModel, be_exact, listen
from latarnik.parts import Folder, Source, split

QUIET, found = dict(say=lambda *_: None), []
TEXT = np.random.default_rng(7).integers(3, 260, 400).tolist()   # longer than 256, so that not every earlier word is picked
BATCHES = [(0, 31), (31, 62), (62, 80)] + [(i, i + 1) for i in range(80, 100)] + [(100, 131), (131, 161), (161, 192)] + [(192, 223), (223, 254)] + [(i, i + 1) for i in range(254, 400)]


def through(models, control=False):
    """The scores after every batch, and the milliseconds per batch."""
    out, times = [], []
    for a, b in BATCHES:
        things, started = {}, time.perf_counter()
        for model in models:
            if control and "mix" in things:   # as if nobody knew of these four numbers: llama.cpp then takes the first stream alone
                things["mix"] = np.repeat(np.float32([[1, 0, 0, 0]]), b - a, 0)
            things = model.run(TEXT[a:b], a, things)
        out.append(things["scores"])
        times.append((time.perf_counter() - started) * 1e3)
    return np.concatenate(out), times


def compare(name, got, want):
    worst = np.abs(got - want).max(1)
    found.append((name, float(worst.max()), float(np.median(worst))))
    print(f"{name}: largest difference {worst.max():.3g}, middle one {np.median(worst):.3g}, same best word {(got.argmax(1) == want.argmax(1)).sum()} of {len(got)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--log")
    a = p.parse_args()
    be_exact()
    library = Library(a.engine)
    log = a.log or os.path.join(tempfile.gettempdir(), "latarnik-card.log")
    listen(library, log, 4)
    print(library.name, library.cards, {k: v for k, v in os.environ.items() if k.startswith(("LLAMA_", "GGML_"))})
    if not library.cards:
        sys.exit("llama.cpp finds no graphics card here, so there is nothing to test. Is the CUDA runtime in the same folder?")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        def make(name, types):
            os.mkdir(os.path.join(folder, name))
            toy.write(os.path.join(folder, name, "toy.gguf"), real_types=types, hidden=256, heads=toy.REAL, top=256)   # with fewer picks the card could not do flash attention
            source = Source(os.path.join(folder, name, "toy.gguf"))
            split(source, os.path.join(folder, name), range(40), **QUIET)
            source.close()
            return Folder(os.path.join(folder, name))
        f, in_32_bits = make("real", True), make("exact", "opened")

        def load(cuts, folder=f, **more):
            at = [0, *cuts, 40]
            return [PartModel(library, folder.part(first, end, **QUIET), threads=2, **more) for first, end in zip(at, at[1:])]

        def scores(cuts, control=False, **more):
            models = load(cuts, **more)
            result = through(models, control)
            for model in models:
                model.close()
            return result
        truth = scores([], folder=in_32_bits, card=False)[0]
        compare("processor against the truth", scores([], card=False)[0], truth)
        for name, more in (("card, experts in RAM", {}), ("card, expert cache 3 MiB", dict(expert_cache_mib=3)),
                           ("card, expert cache 3 MiB, RAM tier 2 MiB", dict(expert_cache_mib=3, expert_ram_mib=2))):
            whole, times = scores([], **more)
            with open(log, encoding="utf-8") as said:
                flash = [line for line in said if "resolve_fused_ops: Flash Attention" in line][-1].split("Flash Attention ")[1].strip()
            print(f"== {name}; flash attention: {flash}")   # the real model has it, if the card knows its head size
            compare("the whole model against the truth", whole, truth)
            compare("the whole model twice", scores([], **more)[0], whole)
            for cuts in ([27], [24, 27], [14, 30]):
                compare(f"cut at {cuts}", scores(cuts, **more)[0], whole)
            compare("CONTROL, cut at [27] without the four numbers: must differ", scores([27], True, **more)[0], whole)
            words = [i for i, (x, y) in enumerate(BATCHES) if y == x + 1]
            middle = lambda t: statistics.median(t[i] for i in words)
            # the price of being asked about every step, with nothing to see
            idle = load_idle(library, f, more)
            _, asked = through([idle])
            idle.close()
            print(f"one word, whole toy: {middle(times):.2f} ms; asked about every step, never looking: {middle(asked):.2f} ms; in two parts: {middle(scores([27], **more)[1]):.2f} ms")
    cuts, controls = [x for x in found if x[0].startswith("cut")], [x for x in found if x[0].startswith("CONTROL")]
    far = [middle for name, _, middle in found if "against the truth" in name]   # the first is the processor's
    good = max(x[1] for x in cuts) < 1e-3 and min(x[1] for x in controls) > 0.05
    exact = max(far[1:]) < 2 * far[0]
    print("The side door works on this card." if good else "THE SIDE DOOR DOES NOT WORK HERE.")
    print("The card computes about as exactly as the processor." if exact else "THE CARD IS MUCH LESS EXACT THAN THE PROCESSOR.")
    sys.exit(0 if good and exact else 1)


def load_idle(library, folder, more):
    part = folder.part(0, 40, **QUIET)

    class Idle(PartModel):
        def _arrived(self, name, tensor):
            return True
    idle = part._replace(doors=part.doors._replace(looks=("no such step",)))
    return Idle(library, idle, threads=2, **more)


if __name__ == "__main__":
    main()
