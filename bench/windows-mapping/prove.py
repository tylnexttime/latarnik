"""Does a change of the library change a single number? One part of a model runs alone over the words of a saved reference, and every number that
comes out of it is kept. Then two such runs are compared bit for bit, beside a control that must differ.

    python prove.py run OUT.npz --folder D:/blocks --engine D:/llama --blocks 0-19 --reference ref.json --engram D:/table.gguf --batch 5 --expert-cache 9000 --expert-ram 12288
    python prove.py compare OLD.npz NEW.npz CONTROL.npz

The reference comes from `latarnik reference`. CONTROL is a run of the same words with another --batch: its rounding is different, so its numbers must
be too. If they are not, the test cannot fail and proves nothing. For a part that does not begin with block 0, --rows takes the output of a run of the
part before it, made with the same --batch. Needs Latarnik on the path, numpy, and for the speed of the drive bursts.py beside it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def compare(a):
    old, new, control = (np.load(path) for path in (a.old, a.new, a.control))
    keys = [k for k in old.files if k[0] != "_"]
    if not keys or keys != [k for k in new.files if k[0] != "_"]:
        sys.exit("these two runs did not hand out the same things: different words, blocks or batches?")
    same = sum(old[k].tobytes() == new[k].tobytes() for k in keys)
    print(f"{same} of {len(keys)} outputs the same bit for bit, {sum(old[k].size for k in keys):,} numbers:", "RIGHT" if same == len(keys) else "WRONG")
    both = [k for k in keys if k in control.files and old[k].shape == control[k].shape]
    other = sum(old[k].tobytes() != control[k].tobytes() for k in both)
    print(f"control: {other} of {len(both)} comparable outputs differ:", "the test can fail" if other else "IT CHANGED NOTHING, so this test proves nothing")
    sys.exit(same != len(keys) or not other)


def run(a):
    from latarnik import __main__ as program
    from latarnik.parts import Folder
    settings = argparse.Namespace(processor=a.processor, engine=a.engine, log=a.out + ".log", show=4, far=[], here=[a.blocks], engram=a.engram, context=a.context, batch=a.batch,
                                  threads=4, expert_cache=[a.expert_cache], expert_ram=[a.expert_ram], words_back=None, no_card=False, no_pinning=False, also=a.also)
    part = program.part_openers(settings, Folder(a.folder, a.also), program.parts_library(settings), [a.blocks])[0]()
    with open(a.reference, encoding="utf-8") as f:
        reference = json.load(f)
    before = np.load(a.rows) if a.rows else None
    read, text, kept, took = len(reference["prompt"]), reference["prompt"] + reference["words"], {}, []
    for at in [*range(0, read, a.batch), *range(read, len(text))]:
        words = text[at:min(at + a.batch, read)] if at < read else text[at:at + 1]
        came = {k[5:]: before[k] for k in before.files if k.startswith(f"{at:04}-")} if before else None
        began = time.perf_counter()
        out = part.model.run(words, at, came)
        if at >= read:
            took.append((time.perf_counter() - began) * 1e3)
        kept.update({f"{at:04}-{name}": x for name, x in out.items()})
    np.savez(a.out, _ms=np.array(took), **kept)
    print(f"{len(took)} words one by one: mean {np.mean(took):.1f} ms, middle {np.median(took):.1f}; {len(kept)} outputs kept", flush=True)
    if a.drive:
        from bursts import find, line, open_files
        print("the drive while this part is loaded:", line(open_files(find(a.drive))), flush=True)
    part.close()


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = q.add_subparsers(required=True)
    r = what.add_parser("run")
    r.set_defaults(go=run)
    r.add_argument("out")
    r.add_argument("--folder", required=True, help="the model as one file per block, from `latarnik blocks`")
    r.add_argument("--also", nargs="+", default=[], metavar="FOLDER", help="more folders with files of it")
    r.add_argument("--engine", required=True, metavar="FOLDER", help="the llama.cpp library to test")
    r.add_argument("--reference", required=True, metavar="FILE", help="from `latarnik reference`: the words to run")
    r.add_argument("--engram", metavar="FILE", help="the lookup table, if it is not in the folder; only a part that looks things up needs it")
    r.add_argument("--rows", metavar="NPZ", help="what the part before this one handed on")
    r.add_argument("--blocks", required=True, type=lambda s: (int(s.split("-")[0]), int(s.split("-")[1]) + 1), metavar="FIRST-LAST", help="for example 0-19")
    r.add_argument("--batch", type=int, default=5, help="words at once while the question is read (5)")
    r.add_argument("--context", type=int, default=4096)
    r.add_argument("--expert-cache", type=int, required=True, metavar="MIB", help="room for experts on the graphics card")
    r.add_argument("--expert-ram", type=int, required=True, metavar="MIB", help="room for experts in RAM")
    r.add_argument("--processor", action="store_true", help="without a graphics card: give 0 for both sizes. The patch has nothing to do then")
    r.add_argument("--drive", metavar="WHERE", help="measure this drive too while the part is loaded: a folder or a pattern, for example D:/blocks/*.gguf")
    c = what.add_parser("compare")
    c.set_defaults(go=compare)
    for name in ("old", "new", "control"):
        c.add_argument(name, metavar=name.upper() + ".npz")
    a = q.parse_args()
    a.go(a)


if __name__ == "__main__":
    main()
