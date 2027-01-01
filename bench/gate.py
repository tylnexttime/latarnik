"""Does a stage that was cut from a pattern run as fast as the same stage with its real weights? Planning rests on it.

    python bench/gate.py MODEL.gguf --blocks 49 52 --engine FOLDER --context 2048

Run it on a machine that has the whole model, from this repository's folder, with nothing else on the graphics card. It times the
same blocks in the order real, pattern, pattern, real, so that a card that gets warm cannot decide the result. Passed means: the
medians are within 5 percent. If it fails, try it with --piece 0: then the pattern holds one whole tensor of every kind and is a
few gigabytes large. If that passes, change PIECE in latarnik/gguf.py.
"""
import argparse
import os
import statistics
import sys

from latarnik.__main__ import load
from latarnik.gguf import PIECE, Gguf, patiently, pattern, sizes, stage_problem
from latarnik.measure import Trial, card_mib


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model")
    p.add_argument("--blocks", type=int, nargs=2, required=True, metavar=("FIRST", "END"), help="the first block, and one past the last")
    p.add_argument("--engine", required=True)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--experts-in-ram", type=int, default=0)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--work", default=".")
    p.add_argument("--piece", type=int, default=PIECE, help=f"bytes that the pattern keeps of every kind of tensor (default {PIECE}; 0: all)")
    a = p.parse_args(argv)
    from latarnik.engine import Library
    library, real = Library(a.engine), Gguf(a.model)
    size, (first, end), path = sizes(real), a.blocks, os.path.join(a.work, f"latarnik-gate-{os.getpid()}.gguf")
    problem = stage_problem(size, first, end)
    if len(library.cards) != 1 or problem:
        sys.exit(problem or f"I see {len(library.cards)} graphics cards, and need exactly one")
    settings = lambda in_ram: argparse.Namespace(context=a.context, threads=a.threads, experts_in_ram=in_ram, expert_cache=0)
    took, copy = {"real": [], "pattern": []}, None
    try:
        print(f"pattern: {pattern(real, path, a.piece or 1 << 62) / 1e6:.1f} MB")
        copy = Gguf(path)
        for name in ("real", "pattern", "pattern", "real"):
            print(name)
            with Trial(real if name == "real" else copy, size, "last" if end == size["blocks"] else "far", lambda path, takes, gives, k: load(settings(k), library, path, takes, gives, trial=True),
                       lambda: card_mib(library), card_mib(library), a.work, a.seconds) as attempt:
                point = attempt(first, end, a.experts_in_ram)
            if not point["ms"] or not point["finite"]:
                sys.exit(f"FAILED: the {name} stage {'gave infinite numbers' if point['ms'] else 'did not run'}")
            took[name].append(point["ms"])
    finally:
        if copy:
            copy.close()   # or nobody can delete it on Windows
        if os.path.exists(path):
            patiently(os.remove, path)
    one, other = (statistics.median(took[name]) for name in ("real", "pattern"))
    passed = abs(other / one - 1) <= 0.05
    print(f"{'PASSED' if passed else 'FAILED'}: real {one:.2f} ms, pattern {other:.2f} ms per word ({other / one - 1:+.1%})")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
