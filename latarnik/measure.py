"""Try a few stages on this machine, and write down what they cost.

Nobody copies a real stage for this. A trial stage is cut from the model or from its pattern into a work folder, loaded, timed
in the way the chain would use it, and deleted. Three sizes are enough for a dense model, five for one with experts.
"""
import ctypes as C
import os
import re
import shutil
import statistics
import subprocess
import time

import numpy as np

from .engine import WrongLibrary
from .gguf import cut, patiently, stage_bytes, stage_problem
from .plan import MARGIN, MIB, RAM_MARGIN, described, fit, held, work

ALIVE = 200   # MiB that are still free when a card is not over its limit
START = 256   # words that are read before the clock runs; then one word at a time at the places START to 2 x START - 1


# --- this machine (after Marian's machine.py) ----------------------------------------------------------------------------

class _Memory(C.Structure):   # as Windows describes it
    _fields_ = [("length", C.c_ulong), ("load", C.c_ulong)] + [(n, C.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]


def nvidia_smi(query):
    """[[value, ...] per card], or [] without that program."""
    exe = shutil.which("nvidia-smi")
    try:
        out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout if exe else ""
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def ram_mib():
    """RAM that is free now, in MiB."""
    if os.name != "nt":
        with open("/proc/meminfo", encoding="ascii") as f:
            info = dict(line.split(":", 1) for line in f)
        return int(info["MemAvailable"].split()[0]) >> 10
    status = _Memory(length=C.sizeof(_Memory))
    C.windll.kernel32.GlobalMemoryStatusEx(C.byref(status))
    return status.free >> 20


def card_mib(library):
    """Graphics memory that is free now. Two sources, because each has been wrong somewhere: the smaller one counts."""
    other = [int(r[0]) for r in nvidia_smi("memory.free") if r[0].isdigit()]
    return min([library.find_cards()[0][1]] + (other if len(other) == 1 else []))


def alive(process):
    """Does the process with this number still run?"""
    if os.name != "nt":
        try:
            os.kill(process, 0)   # asks, and sends nothing. On Windows it would end the process
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    kernel, code = C.WinDLL("kernel32", use_last_error=True), C.c_ulong()
    kernel.OpenProcess.restype, kernel.OpenProcess.argtypes = C.c_void_p, (C.c_ulong, C.c_int, C.c_ulong)
    kernel.GetExitCodeProcess.argtypes, kernel.CloseHandle.argtypes = (C.c_void_p, C.POINTER(C.c_ulong)), (C.c_void_p,)
    handle = kernel.OpenProcess(0x1000, False, process)   # the right to ask about it, and no other
    if not handle:
        return C.get_last_error() == 5   # it exists and belongs to somebody else
    kernel.GetExitCodeProcess(handle, C.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 259   # "still active"


def sweep(folder, say):
    """Delete the trial stages of measurements that were killed: each can be as large as the model, and nobody else would."""
    for name in sorted(os.listdir(folder)):
        made_by = re.fullmatch(r"latarnik-trial-(\d{1,9})\.gguf(\.part)?", name)
        if not made_by or int(made_by[1]) == os.getpid():
            continue
        path = os.path.join(folder, name)
        what = f"{name} ({os.path.getsize(path) / 1e9:.1f} GB), from an earlier measurement"
        if alive(int(made_by[1])):
            say(f"{what}: program {made_by[1]} still runs, so I leave it. If you are not measuring there, delete it")
            continue
        try:
            patiently(os.remove, path)
            say(f"{what} that did not end well: deleted")
        except OSError as problem:
            say(f"{what}: I could not delete it ({problem.strerror})")


# --- one trial stage -----------------------------------------------------------------------------------------------------

def _timed(one, seconds, clock=time.perf_counter, before=lambda i: None):
    """Call one(i) for `seconds`. Returns (ms, medians of the four quarters). Only the second half counts: a card that works gets
    warm, and the numbers of its first seconds are too good. What before(i) needs is not counted."""
    took, end = [], clock() + seconds
    while clock() < end or len(took) < 8:
        before(len(took))
        t = clock()
        one(len(took))
        took.append(1e3 * (clock() - t))
    return statistics.median(took[len(took) // 2:]), [round(float(np.median(q)), 3) for q in np.array_split(took, 4)]


def time_words(model, seconds):
    """What one word costs in this stage, timed as the chain does it. Returns dict(ms, windows, finite)."""
    rnd = np.random.default_rng(1)
    shape = START if model.takes == "tokens" else (START, model.width)
    draw = lambda: rnd.integers(0, model.words, shape).astype(np.int32) if model.takes == "tokens" else rnd.standard_normal(shape, np.float32)
    text, x = draw(), draw()

    def read():
        for i in range(0, START, model.batch):
            out = model.run(text[i:i + model.batch], i, last_only=True)
        return bool(np.isfinite(out).all())

    def before(i):
        if i % START == 0 and not model.goes_back:   # it cannot take back words, so it reads its text once more
            read()

    def one(i):
        i %= START
        rows = model.run(x[i:i + 1], START + i)
        return rows.tobytes() if model.gives == "rows" else rows.argmax(1)
    finite = read()
    for i in range(16):
        one(i)
    ms, windows = _timed(one, seconds, before=before)
    before(0)
    return dict(ms=round(ms, 3), windows=windows, finite=finite and bool(np.isfinite(model.run(x[:1], START)).all()))


def time_guesses(small, seconds):
    """What one guess costs, on a text that grows. Returns ms."""
    rnd = np.random.default_rng(2)
    word = lambda: int(rnd.integers(0, small.model.words))
    words = [word() for _ in range(START)]
    small.guess(words)

    def one(i):
        if len(words) >= 2 * START:
            del words[START:]
        words.append(word())
        small.guess(words)
    return round(_timed(one, seconds)[0], 3)


class Trial:
    """Cuts a stage into the work folder, loads it, times it, and deletes it. One file at a time.

    load(path, takes, gives, experts in RAM) returns a model; free() says how many MiB of graphics memory are free;
    before: how many were free before anything was loaded."""

    def __init__(self, model, size, role, load, free, before, work=".", seconds=20, say=print):
        self.model, self.size, self.role, self.load, self.free, self.before, self.seconds, self.say = model, size, role, load, free, before, seconds, say
        self.path, self.holds = os.path.join(work, f"latarnik-trial-{os.getpid()}.gguf"), None

    def __enter__(self):
        sweep(os.path.dirname(os.path.abspath(self.path)), self.say)
        return self

    def __exit__(self, *_):
        self.holds = None
        for path in (self.path, self.path + ".part"):
            if os.path.exists(path):
                patiently(os.remove, path)

    def _cut(self, first, end):
        if self.holds == (first, end):
            return   # only the experts move: the file is right already
        self.__exit__()
        needed, left = stage_bytes(self.size, first, end) + 2e9, shutil.disk_usage(os.path.dirname(os.path.abspath(self.path))).free
        if needed > left:
            raise ValueError(f"the trial stage needs {needed / 1e9:.1f} GB on this disk, {left / 1e9:.1f} are free. Another disk: --work FOLDER")
        self.say(f"{described(first, end)}: writing a trial stage of {stage_bytes(self.size, first, end) / 1e9:.1f} GB")
        cut(self.model, self.path, first, end)
        self.holds = first, end

    def __call__(self, first, end, in_ram):
        what = described(first, end, in_ram)
        self._cut(first, end)
        point = dict(first=first, end=end, in_ram=in_ram, ms=0.0, windows=[], used=self.before, finite=True)
        try:
            model = self.load(self.path, "rows" if first else "tokens", "rows" if self.role == "far" else "scores", in_ram)
        except WrongLibrary:
            raise
        except RuntimeError as problem:
            self.say(f"{what}: {problem}")
            return point
        try:
            point.update(time_words(model, self.seconds))
            point["used"] = max(0, self.before - self.free())
        except RuntimeError as problem:   # it was loaded, and then there was no room to compute
            point.update(ms=0.0, windows=[])
            self.say(f"{what}: {problem}")
        finally:
            model.close()
        self.say(f"{what}: {point['ms']:.2f} ms per word, {point['used']:,} of {self.before:,} MiB")
        return point


# --- which stages --------------------------------------------------------------------------------------------------------


def walk(size, role, free, ram, context, attempt, keep=lambda points, free: None, say=lambda text: None):
    """Which stages to try? Decisions only, `attempt` does the work.

    The smallest stage, about a quarter of the largest, and the largest that should fit. With experts, and if the model does not
    fit, two more: as many blocks as possible with experts in RAM. The first of the two needs clearly less of the card, so that the
    second one has something to be compared with: four more blocks' experts in RAM or, if the RAM is full, two blocks fewer.

    attempt(first, end, in_ram) loads and times one stage: dict(first, end, in_ram, ms, used, ...), with ms 0 if it did not load.
    keep(points, free) is called after every attempt. Returns (points, free): every point says with `ok` whether it ran well, and
    `free` is lower than before if the card holds less than it claims."""
    total, points = size["blocks"], []
    span = (lambda n: (0, n)) if role == "far" else (lambda n: (total - n, total))
    sizes = [n for n in range(1, total + (role == "last")) if not stage_problem(size, *span(n))]
    good = lambda: [p for p in points if p["ok"]]
    longest = lambda: max(p["end"] - p["first"] for p in good())
    extra = lambda: max(p["used"] - held(size, p["first"], p["end"], p["in_ram"], context) for p in good())
    # A card that failed once holds less than it says. What it has really held is all that we believe from then on.
    real = lambda: free if len(good()) == len(points) or not good() else min(free, max(p["used"] for p in good()) + MARGIN)
    expected = lambda n, k: float(np.dot(fit(size, good())[0], (1, *work(size, *span(n), k))))
    fits = lambda n, k: held(size, *span(n), k, context) + extra() + MARGIN <= real()
    room = lambda n, k: sum(size["experts"][span(n)[0]:span(n)[0] + k]) / MIB <= ram - RAM_MARGIN

    def go(n, k=0, at_most=np.inf):
        p = attempt(*span(n), k)
        p["ok"] = bool(0 < p["ms"] <= at_most and free - p["used"] >= ALIVE)
        points.append(p)
        keep(points, real())
        return p["ok"]

    if not sizes:
        raise ValueError("no stage of this model can stand alone")
    if not go(sizes[0]):
        return points, real()
    big = max((n for n in sizes if fits(n, 0)), default=sizes[0])
    middle = min(sizes, key=lambda n: abs(n - big / 4))
    if sizes[0] < middle < big:
        go(middle)
    for _ in range(4):
        if big <= longest() or go(big, 0, 1.3 * expected(big, 0)):
            break
        big = max(n for n in sizes if n <= max(sizes[0], big - max(1, big // 10)))
    if any(size["experts"]) and longest() < sizes[-1]:
        ways = [(n, k) for n in reversed(sizes) if n > longest() for k in range(1, n + 1) if fits(n, k)]   # most blocks, fewest experts in RAM
        n, k = next((way for way in ways if room(*way)), (0, 0))
        if ways and ways[0][0] > n:
            more, in_ram = ways[0]
            needs = sum(size["experts"][span(more)[0]:span(more)[0] + in_ram]) / MIB + RAM_MARGIN
            say(f"RAM is the limit here: {ram:,} MiB are free. With {needs:,.0f} MiB this card could hold {more} blocks instead of {n or longest()}")
        if n:
            safe = max(j for j in range(k, min(n, k + 4) + 1) if room(n, j))
            if safe > k:
                if go(n, safe):
                    go(n, k, 1.05 * points[-1]["ms"])   # fewer experts in RAM must not be slower: then the card is over its limit
            else:
                less = max((m for m in sizes if m <= n - 2), default=sizes[0])
                if go(less, max(j for j in range(min(k, less) + 1) if room(less, j))):
                    go(n, k, 1.3 * expected(n, k))
    return points, real()
