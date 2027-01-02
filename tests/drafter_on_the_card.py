"""Does guessing with DSpark work on this machine's graphics card, and how long does a guess take?

    python tests/drafter_on_the_card.py --engine FOLDER                                            with toys
    python tests/drafter_on_the_card.py --engine FOLDER DRAFT.gguf NAME.words.gguf NAME.output.gguf    the real draft model; no big model is needed

With toys it also asks the question of the machine with the last part: do the scores stay the same to the last bit when the rows for the
drafter are read out? The rows for the real draft model are random here, so its guesses mean nothing. But the card must guess like the
processor, and a guess that was taken back must leave nothing behind.
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import toy_deepseek41 as toy
import toy_dspark
from latarnik.dspark import Drafter
from latarnik.engine import Library
from latarnik.part_engine import PartModel, be_exact
from latarnik.parts import Folder, Source, split

QUIET, N = dict(say=lambda *_: None), 330   # longer than the window of 128 and than 256 places
good = []


def say(name, right, more=""):
    good.append(bool(right))
    print(f"{'good' if right else 'NO  '}  {name}{more}", flush=True)


def rows_change_nothing(library, folder, card):
    """The last part with and without the rows. The first part is the processor's, and the same both times."""
    text = np.random.default_rng(7).integers(3, 260, N).tolist()
    batches = [(0, 31), (31, 62), (62, 64)] + [(i, min(i + 3, N)) if i < 130 else (i, i + 1) for i in [*range(64, 130, 3), *range(130, N)]]
    first, came = PartModel(library, folder.part(0, 20, **QUIET), threads=2, card=False), []
    for a, b in batches:
        came.append(first.run(text[a:b], a))
    first.close()
    for name, more in (("experts in RAM", {}), ("expert cache 3 MiB", dict(expert_cache_mib=3)))[:1 + card]:   # the processor has no such cache
        scores = []
        for blocks in (), (), toy_dspark.INPUTS_OF:
            last = PartModel(library, folder.part(20, 40, **QUIET), threads=2, card=card, inputs_of=blocks, **more)
            out = [last.run(text[a:b], a, things) for (a, b), things in zip(batches, came)]
            scores.append(np.concatenate([x["scores"] for x in out]))
            last.close()
        again, rows = (float(np.abs(x - scores[0]).max()) for x in scores[1:])
        say(f"last part, {name}: reading the rows out changes no score", rows <= again, f" (largest difference {rows:.3g}; between two runs without the rows {again:.3g})")
    return text, np.concatenate([x["inputs"] for x in out])


def through(d, text, rows, guessing=True, first=128):
    """The scores of the guesses after every word, and the milliseconds of a true word and of a guess."""
    d.begin()
    d.feed(0, text[:first], rows[:first])
    scores, took = [], []
    for i in range(first, len(text) - 1):
        started = time.perf_counter()
        d.feed(i, text[i:i + 1], rows[i:i + 1])
        between = time.perf_counter()
        if guessing or i == len(text) - 2:
            d.guess(text[i + 1])
            scores.append(d.scores)
        took.append(((between - started) * 1e3, (time.perf_counter() - between) * 1e3))
    return np.stack(scores), np.median(took, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*")
    p.add_argument("--engine", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--processor", action="store_true", help="only to try this program without a card")
    a = p.parse_args()
    be_exact()
    library, card = Library(a.engine), not a.processor
    print(library.name, library.cards)
    if card and not library.cards:
        sys.exit("llama.cpp finds no graphics card here, so there is nothing to test. Is the CUDA runtime in the same folder?")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as place:
        if a.files:
            files, rnd = a.files, np.random.default_rng(1)
            text, rows = rnd.integers(3, 100000, N).tolist(), None
        else:
            path = lambda *x: os.path.join(place, *x)
            toy.write(path("toy.gguf"), real_types=True, hidden=256, heads=toy.REAL, top=256)
            source = Source(path("toy.gguf"))
            split(source, path("all"), range(40), **QUIET)
            source.close()
            folder = Folder(path("all"))
            text, rows = rows_change_nothing(library, folder, card)
            toy_dspark.write(path("draft.gguf"), heads=toy.REAL)
            files = [path("draft.gguf"), folder.file("words"), folder.file("output")]
        for together in 5, 1:
            d = Drafter(library, files, 1024, a.threads, draft=together, card=card)
            if rows is None:
                rows = (rnd.standard_normal((N, d.width)) * .3).astype(np.float32)
            got, (feed, guess) = through(d, text, rows)
            say(f"{together} together: guesses that are taken back leave nothing behind", np.array_equal(through(d, text, rows, guessing=False)[0][-1], got[-1]),
                f"; a true word {feed:.1f} ms, a guess {guess:.1f} ms, free on the card {[c[1] for c in library.find_cards()]} MiB")
            short = slice(0, 150)   # the processor is slow
            wrong = through(d, text[short], np.roll(rows[short], d.width // 3, axis=1))[0]
            d.close()
            d = Drafter(library, files, 1024, a.threads, draft=together, card=False)
            want = through(d, text[short], rows[short])[0]
            d.close()
            got = got[:len(want)]
            far, control = (float(np.median(np.abs(x - want).max(1))) for x in (got, wrong))
            say(f"{together} together: the card guesses like the processor", far < control / 5,
                f": same best word {(got.argmax(1) == want.argmax(1)).sum()} of {len(want)}, middle difference {far:.3g}; CONTROL, rows in the wrong order: {control:.3g}")
    sys.exit(0 if all(good) else 1)


if __name__ == "__main__":
    main()
