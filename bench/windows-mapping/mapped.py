"""On Windows, reads past the system's cache become slow as soon as the same file is also mapped into memory. Here is the proof, step by step.

    python mapped.py FOLDER                            about 30 seconds; it only reads
    python mapped.py "D:/my-model/*.block-*.gguf"      only the files that fit this pattern

Nobody else may have the files open, or the first line is slow already. What we measured on three NVMe drives in two laptops (Windows 11, NTFS):

- with a section on the file (CreateFileMapping) these reads take 1.5 to 2.4 times as long, even without a view of it, and even if nothing is ever read through it;
- an ordinary read through an ordinary handle has the same effect, for as long as that handle is open;
- if nothing was read through the mapping, closing it ends the effect at once;
- but once pages WERE read through it, closing the mapping is not enough: as long as any ordinary handle on the file is open, even one that never read a
  byte, the slow way stays. So whoever wants the speed back has to close all of them;
- handles that were opened without buffering do no harm.

llama.cpp maps its model files, and its expert cache reads the same files past the cache. So on Windows it pays for a mapping that it no longer needs.
"""
import argparse
import ctypes as C
import ctypes.wintypes as W
import mmap
import os
import random
import time

from bursts import K, MIB, find, measure, open_files, own_sizes, sizes

K.CreateFileMappingW.restype = W.HANDLE
K.CreateFileMappingW.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, W.DWORD, W.DWORD, W.LPCWSTR]
K.MapViewOfFile.restype = C.c_void_p
K.MapViewOfFile.argtypes = [W.HANDLE, W.DWORD, W.DWORD, W.DWORD, C.c_size_t]
K.UnmapViewOfFile.argtypes = [C.c_void_p]


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sizes(q, 90)
    a = q.parse_args()
    own = own_sizes(q, a)
    random.seed(45)
    names = find(a.where, a.least)
    files, first, shares = open_files(names), [], []

    def say(what):
        rows = measure(files, experts=a.experts, rounds=a.rounds, **own)
        times = [ms for _, ms, _ in rows]
        first.extend([] if first else times)
        shares.append(sum(then / now for now, then in zip(times, first)) / len(first))   # of the median times: one long wait does not count
        print(f"{what:70}", " | ".join("%d: %5.1f ms %5.2f GB/s" % row for row in rows), f"| {shares[-1]:4.0%}", flush=True)

    print(f"{len(files)} file{'s' * (len(files) > 1)}, {sum(size for _, size in files) / 1e9:.1f} GB. Missing experts in a block: time of a burst, speed. Last column: how fast against the first line")
    say("held by nobody else")
    plain = [K.CreateFileW(path, 0x80000000, 7, None, 3, 0, None) for path in names]
    say("+ each opened once more, the ordinary way, nothing read")
    for touch in (False, True):
        sections = [K.CreateFileMappingW(handle, None, 2, 0, 0, None) for handle in plain]
        assert all(sections)
        if not touch:
            say("+ a section on each, no view")
        views = [K.MapViewOfFile(section, 4, 0, 0, 0) for section in sections]
        assert all(views)
        if touch:
            for view, path in zip(views, names):
                for at in range(0, os.path.getsize(path), 16 * MIB):
                    C.c_ubyte.from_address(view + at).value
        say("+ a view of each whole file, " + ("one page in 16 MiB read through it" if touch else "no page touched"))
        for view in views:
            K.UnmapViewOfFile(view)
        for section in sections:
            K.CloseHandle(section)
        say("views and sections closed, files still open" + (" (pages were read)" if touch else " (nothing was read)"))
    for handle in plain:
        K.CloseHandle(handle)
    settle()
    say("all closed")

    readers = [open(path, "rb") for path in names]
    for f in readers:
        f.read(4096)
    say("4 KiB read the ordinary way, files still open")
    for f in readers:
        f.close()
    settle()
    say("all closed")

    for touch in (False, True):
        beside, mapped = [open(path, "rb") for path in names], [open(path, "rb") for path in names]
        maps = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in mapped]
        for m in maps:
            if touch:
                m[len(m) // 2]
            m.close()
        for f in mapped:
            f.close()
        say("only a second handle left open; through the mapping " + ("one page was read" if touch else "nothing was read"))
        for f in beside:
            f.close()
        settle()
    say("all closed")
    if shares[-1] > 1.2:
        print("CAREFUL: the first line was slow already. Had another program the files open, or were they written a moment ago? Run this again.")


def settle():
    time.sleep(1)   # Windows needs a moment to let go of a file


if __name__ == "__main__":
    main()
