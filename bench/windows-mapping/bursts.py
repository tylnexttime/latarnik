"""How fast does a drive deliver the experts of ONE block of a large model? (Windows)

llama.cpp's expert cache (b13880, src/llama-moe-cache.cpp, moe_cache_reader) fetches missing experts like this: a few experts at a time, three
matrices each, in pieces of at most 2 MiB, read past the system's cache by 8 threads. Then the graphics card works for some milliseconds, and the
next block asks. Ordinary disk tests keep the drive busy without a pause and give other, mostly better numbers.

    python bursts.py FOLDER                            about 15 seconds; it only reads
    python bursts.py "D:/my-model/*.block-*.gguf"      only the files that fit this pattern
    python bursts.py FOLDER --matrix 1024 --piece 512  one line with your own sizes, in KiB

One line for every size of an expert. In it, for every number of experts that a block misses: the median time of a burst, and the speed.
"""
import argparse
import ctypes as C
import ctypes.wintypes as W
import glob
import os
import queue
import random
import statistics
import sys
import threading
import time

if os.name != "nt":
    sys.exit("These programs measure something that Windows does. They do not run on another system.")

KIB, MIB = 1 << 10, 1 << 20
SMALL, LARGE = 704 * 4096, 1531 * 4096   # one matrix of an expert of DeepSeek-V4.1-Flash: 2.75 MiB at 2 bits, 5.98 MiB at 4 bits
ROOM = 8 * MIB                           # of each thread: no piece may be larger

K = C.WinDLL("kernel32", use_last_error=True)


class Overlapped(C.Structure):
    _fields_ = [("internal", C.c_size_t), ("internal_high", C.c_size_t), ("low", W.DWORD), ("high", W.DWORD), ("event", W.HANDLE)]


K.CreateFileW.restype = K.CreateEventW.restype = W.HANDLE
K.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
K.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.c_void_p, C.POINTER(Overlapped)]
K.GetOverlappedResult.argtypes = [W.HANDLE, C.POINTER(Overlapped), C.POINTER(W.DWORD), W.BOOL]
K.CreateEventW.argtypes = [C.c_void_p, W.BOOL, W.BOOL, W.LPCWSTR]
K.CloseHandle.argtypes = [W.HANDLE]
K.VirtualAlloc.restype = C.c_void_p
K.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, W.DWORD, W.DWORD]


def find(where, least=1024):
    """The files of a folder, or those that fit a pattern, if they have at least so many MiB."""
    pattern = os.path.join(glob.escape(where), "*") if os.path.isdir(where) else where
    names = [path for path in sorted(glob.glob(pattern)) if os.path.isfile(path) and os.path.getsize(path) >= least * MIB]
    if not names:
        sys.exit(f"no file of {least} MiB or more in {where} (--least MIB takes smaller ones, make_files.py makes some)")
    return names


def open_past_cache(path):
    handle = K.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000 | 0x40000000, None)   # read; share all; existing; no buffering, overlapped
    if handle in (None, C.c_void_p(-1).value):
        raise C.WinError(C.get_last_error())
    return handle


def open_files(names):
    """(handle, size) of each."""
    return [(open_past_cache(path), os.path.getsize(path)) for path in names]


class Readers:
    """Threads that wait for reads. They stay, as in llama.cpp, so that starting them is not measured."""
    made = {}

    @classmethod
    def so_many(cls, threads):
        return cls.made.get(threads) or cls.made.setdefault(threads, cls(threads))

    def __init__(self, threads):
        self.jobs, self.done = queue.SimpleQueue(), queue.SimpleQueue()
        for _ in range(threads):
            threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        room, event = K.VirtualAlloc(None, ROOM, 0x3000, 4), K.CreateEventW(None, True, False, None)
        while True:
            handle, offset, size = self.jobs.get()
            where, got = Overlapped(low=offset & 0xFFFFFFFF, high=offset >> 32, event=event), W.DWORD()
            K.ReadFile(handle, room, size, None, C.byref(where))
            ok = K.GetOverlappedResult(handle, C.byref(where), C.byref(got), True)
            self.done.put(bool(ok) and got.value == size)


def burst(files, experts, matrix=SMALL, piece=2 * MIB, threads=8, pause=.004, rounds=120):
    """Returns (median milliseconds of a burst, GB/s)."""
    readers, took = Readers.so_many(threads), []
    for _ in range(rounds):
        (handle, size), jobs = random.choice(files), []
        for _ in range(3 * experts):
            at = random.randrange(0, (size - matrix) // 4096) * 4096
            jobs += [(handle, at + o, min(piece, matrix - o)) for o in range(0, matrix, piece)]
        time.sleep(pause)
        began = time.perf_counter()
        for job in jobs:
            readers.jobs.put(job)
        if not all([readers.done.get() for _ in jobs]):
            raise OSError("a read failed or was too short")
        took.append(time.perf_counter() - began)
    return statistics.median(took) * 1e3, 3 * experts * matrix / 1e9 / (sum(took) / len(took))


def measure(files, experts=(1, 2, 4), **how):
    """For every number of missing experts: (number, milliseconds, GB/s)."""
    return [(n, *burst(files, n, **how)) for n in experts]


def line(files, **how):
    return " | ".join("%d: %5.1f ms %5.2f GB/s" % row for row in measure(files, **how))


def sizes(q, rounds):
    """The arguments that bursts.py and mapped.py share."""
    q.add_argument("where", help='a folder, or a pattern such as "D:/my-model/*.gguf"')
    q.add_argument("--least", type=int, default=1024, metavar="MIB", help="leave out smaller files (1024)")
    q.add_argument("--matrix", type=int, metavar="KIB", help="size of one matrix of an expert, a multiple of 4 KiB; an expert has three")
    q.add_argument("--piece", type=int, metavar="KIB", help="largest piece that one thread reads at once (2048, as in llama.cpp)")
    q.add_argument("--threads", type=int, metavar="N", help="threads that read (8, as in llama.cpp)")
    q.add_argument("--experts", type=int, nargs="+", default=[1, 2, 4], metavar="N", help="missing experts in a block (1 2 4)")
    q.add_argument("--rounds", type=int, default=rounds, metavar="N", help=f"bursts for every number ({rounds})")


def own_sizes(q, a):
    """What was given, in the words of `burst`; the sizes are checked, because Windows refuses odd ones here."""
    for name in ("matrix", "piece"):
        size = getattr(a, name)
        if size is not None and (size < 4 or size % 4):
            q.error(f"--{name}: reading past the cache goes in steps of 4 KiB")
    if (a.piece or 0) * KIB > ROOM or min(a.threads or 1, a.rounds, a.least, *a.experts) < 1:
        q.error("a piece has at most 8192 KiB, and every number is at least 1")
    if (a.matrix or LARGE // KIB) * KIB >= a.least * MIB:
        q.error("the files must be larger than the matrices: give a larger --least")
    given = {"matrix": a.matrix and a.matrix * KIB, "piece": a.piece and a.piece * KIB, "threads": a.threads}
    return {name: value for name, value in given.items() if value}


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sizes(q, 120)
    a = q.parse_args()
    own = own_sizes(q, a)
    random.seed(41)
    files = open_files(find(a.where, a.least))
    print(f"{len(files)} file{'s' * (len(files) > 1)}, {sum(size for _, size in files) / 1e9:.1f} GB. Missing experts in a block: time of a burst, speed")
    lines = [("your sizes                      ", own)] if own else [
        ("2-bit experts, pieces of 2 MiB  ", {}), ("2-bit experts, pieces of 512 KiB", {"piece": MIB // 2, "threads": 16}), ("4-bit experts, pieces of 2 MiB  ", {"matrix": LARGE})]
    for what, how in lines:
        print(what, line(files, experts=a.experts, rounds=a.rounds, **how), flush=True)


if __name__ == "__main__":
    main()
