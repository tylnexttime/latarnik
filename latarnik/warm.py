"""Read the experts that stay in RAM once, before the first word is written.

llama.cpp maps the file, so an expert gets into memory only when some text asks for it for the first time, and that text waits for
the disk: a stage that took 19 ms a word on a known text took 60 on a new one. Reading the file in order is much faster than meeting
its experts one by one. This only fills the system's own cache of files. If the RAM is needed for something else, the system takes
it back, and nothing breaks.
"""
import ctypes as C
import os
import re
import threading
import time

PIECE, READERS, SPARE = 1 << 24, 4, 2048   # bytes per read, reads at a time, MiB of RAM that stay free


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


def warm(path, parts, free_mib, say=print):
    """Read these parts of the file. Returns the seconds it took, or None if there is no room for them."""
    total = sum(size for _, size in parts)
    if not total:
        return None
    if total / 2**20 + SPARE > free_mib:
        say(f"not warming up: the experts need {total / 1e9:.1f} GB of RAM and {SPARE * 2**20 / 1e9:.1f} GB must stay free, but only {free_mib * 2**20 / 1e9:.1f} GB are free. "
            "New texts will wait for the disk")
        return None
    say(f"warming up: reading {total / 1e9:.1f} GB of experts once")
    pieces = iter([(at, min(PIECE, start + size - at)) for start, size in parts for at in range(start, start + size, PIECE)])
    lock, problems, began = threading.Lock(), [], time.perf_counter()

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
    say(f"warm after {took:.0f} s ({total / 1e9 / took:.1f} GB/s)")
    return took
