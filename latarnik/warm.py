"""Read the experts that stay in RAM once, before the first word is written.

llama.cpp maps the file, so an expert gets into memory only when some text asks for it for the first time, and that text waits for
the disk: a stage that took 19 ms a word on a known text took 60 on a new one. Reading the file in order is much faster than meeting
its experts one by one. This only fills the system's own cache of files. If the RAM is needed for something else, the system takes
it back, and nothing breaks.

With an expert cache on the card, llama.cpp may have read and pinned all of them while it loaded. Free RAM alone does not show that:
0.2.0 wanted room for them a second time, and refused. So this looks first at what is missing.
"""
import ctypes as C
import os
import random
import re
import threading
import time

PIECE, READERS, SPARE = 1 << 24, 4, 2048   # bytes per read, reads at a time, MiB of RAM that stay free
LOOKS, QUICK = 200, 30e-6   # so many samples of 4 KB; memory answers in about 5 microseconds, a fast SSD in 60 to 100


def places(model, blocks):
    """(place in the file, size) of the experts of the first `blocks` blocks, neighbours joined. Only for a model in one file, as every stage is."""
    _, data, _ = model.files[0]
    found = sorted((data + offset, size) for name, _, _, offset, size in model.tensors
                   if (m := re.match(r"blk\.(\d+)\.ffn_.*exps", name)) and int(m[1]) < blocks)
    joined = []
    for start, size in found:
        if joined and start - sum(joined[-1]) < 4096:   # only padding in between
            joined[-1] = (joined[-1][0], start + size - joined[-1][0])
        else:
            joined.append((start, size))
    return joined


def let_go():
    """llama.cpp maps the whole file and copies to the card out of that map. Windows goes on counting those pages as used RAM, until this
    process gives them back. Whatever it still needs comes back from memory by itself."""
    if os.name == "nt":
        kernel = C.WinDLL("kernel32")
        kernel.SetProcessWorkingSetSize.argtypes = (C.c_void_p, C.c_size_t, C.c_size_t)
        kernel.SetProcessWorkingSetSize(C.c_void_p(-1), C.c_size_t(-1), C.c_size_t(-1))   # this process, and as little as possible


def slow(f, start, size):
    """Does a random place in this part come from the disk? The second time it comes from RAM, and shows how fast this processor is:
    a weak core often needs 30 to 50 microseconds for a first look into RAM, and the disk twice as long."""
    at, took = start + random.randrange(max(size - 4096, 1)), []
    for _ in range(2):
        f.seek(at)
        began = time.perf_counter()
        f.read(4096)
        took.append(time.perf_counter() - began)
    return took[0] > min(max(QUICK, 9 * took[1]), 2 * QUICK)   # not more: a drive without a cache is as slow the second time


def cold(path, parts):
    """Which share of these bytes is not in RAM yet? Measured with a few small reads at random places. Other places every time:
    what has been looked at is in RAM afterwards."""
    with open(path, "rb", buffering=0) as f:
        return sum(slow(f, *part) for part in random.choices(parts, [size for _, size in parts], k=LOOKS)) / LOOKS


def split(parts):
    return ((at, min(PIECE, start + size - at)) for start, size in parts for at in range(start, start + size, PIECE))


def absent(path, parts):
    """The pieces that are not in RAM yet, one after the other. They are not spread evenly: llama.cpp pins from the front of the file,
    until it reaches its own limit."""
    with open(path, "rb", buffering=0) as f:
        yield from (piece for piece in split(parts) if slow(f, *piece))


def first(parts, size):
    """The first so many bytes of these parts."""
    some = []
    for start, n in parts:
        if size <= 0:
            break
        some.append((start, min(n, size)))
        size -= n
    return some


def warm(path, parts, free_mib, say=print, pinned=False):
    """Read these parts of the file, or as much of what is missing as there is room for. Returns the seconds it took, or None if it read
    nothing. pinned: what is in RAM already is not part of the free RAM. Without an expert cache it is, because the system may drop it."""
    total = sum(size for _, size in parts)
    if not total:
        return None
    missing, room = cold(path, parts), (free_mib - SPARE) * 2**20
    if missing <= 0.02:   # now and then memory is slow, too
        say(f"the {total / 1e9:.1f} GB of experts are in RAM already")
        return None
    if not pinned:
        room -= total * (1 - missing)
    lacking = f"about {total * missing / 1e9:.1f} of {total / 1e9:.1f} GB of experts are not in RAM yet, and there is room for about {max(room, 0) / 1e9:.1f} GB more"
    if room < total * missing / 20:
        say(f"not warming up: {lacking}, because {SPARE * 2**20 / 1e9:.1f} GB must stay free. New texts will wait for the disk")
        return None
    every, reading = parts, total
    if total * missing > room:
        say(f"warming up: {lacking}. New texts will wait for the disk now and then")
        parts = first(absent(path, parts), int(room))
        reading = sum(size for _, size in parts)
    else:
        say(f"warming up: reading {total / 1e9:.1f} GB of experts once")
    pieces, lock, problems, began = split(parts), threading.Lock(), [], time.perf_counter()

    def read():
        try:
            with open(path, "rb", buffering=0) as f:
                room = bytearray(PIECE)
                while not problems:
                    with lock:
                        at, size = next(pieces, (None, 0))
                    if at is None:
                        return
                    f.seek(at)
                    while size:
                        n = f.readinto(memoryview(room)[:size])
                        if not n:
                            raise OSError(f"{path} ends too early")
                        size -= n
        except OSError as problem:
            problems.append(problem)
    readers = [threading.Thread(target=read, daemon=True) for _ in range(READERS)]   # daemon: after Ctrl+C nobody waits for a slow disk
    for r in readers:
        r.start()
    while any(r.is_alive() for r in readers):
        time.sleep(0.05)   # and not join(): on Windows Ctrl+C cannot interrupt that
    if problems:
        raise problems[0]
    took = time.perf_counter() - began
    say(f"warm after {took:.0f} s ({reading / 1e9 / took:.1f} GB/s): {1 - cold(path, every):.0%} of the experts are in RAM now")
    return took
