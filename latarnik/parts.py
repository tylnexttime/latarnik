"""A very large model as one file per block, and a stage ("part") made from a list of them.

    NAME.frame.gguf      all settings, the words' names, and the few small tensors that a part may need from blocks it does not hold
    NAME.words.gguf      the table of words; the part with block 0 needs it
    NAME.output.gguf     the output table; the part with the last block needs it
    NAME.block-07.gguf   one block each
    NAME.block-07-up.gguf  a third of its experts, if `share` has given it to another drive
    NAME.engram.gguf     the lookup table, unless the download has it in a file of its own: then that file is used where it is
    NAME.part-00-26.gguf the settings of one part. It is made in a second from the frame, on the machine that holds the part

llama.cpp takes any list of such files. The number of a block stands only in the first 16 KB of its file, so when a cut moves we
write these again, and nothing is copied. Files travel between drives and machines, so each knows its own length and two checksums.
"""
import collections
import glob
import hashlib
import os
import re
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from . import deepseek41, doors
from .gguf import STRING, U32, U64, Gguf, _encode, patiently

HEAD = 16384                # the head of a block file is exactly this long. It is also a good start for reading past the system's cache
SPARE = 1 << 30             # leave this much free on every disk
F32, Q4_0 = 0, 2
KINDS = {"latarnik.kind": STRING, "latarnik.source": STRING, "latarnik.block": U32, "latarnik.shared": U32, "latarnik.whole": STRING, "latarnik.first": U32, "latarnik.end": U32, "latarnik.total": U32,
         "latarnik.bytes": U64, "latarnik.quick": STRING, "latarnik.sha256": STRING, "general.alignment": U32, "general.architecture": STRING}


class Source(Gguf):
    """A downloaded model. The file with the lookup table may be missing, because the table of another edition can take its place."""
    gone = None

    def _add_others(self, count):
        stem = re.fullmatch(r"(.*)-00001-of-\d{5}\.gguf", self.path, re.S)
        paths = [f"{stem[1]}-{i + 1:05}-of-{count:05}.gguf" for i in range(1, count)] if stem else []
        gone = [path for path in paths if not os.path.exists(path)]
        if len(gone) != 1:
            return super()._add_others(count)
        wanted = self.meta.get("split.tensors.count")
        for i, path in enumerate(paths, 1):
            if path not in gone:
                _, meta, _ = self._add(path)
                if [meta.get("split." + key) for key in ("no", "count", "tensors.count")] != [i, count, wanted]:
                    raise ValueError(f"{path} is not part {i + 1} of this model")
        names = {t[0] for t in self.tensors}
        if not len(names) == len(self.tensors) == wanted - 1 or deepseek41.TABLE in names:
            raise ValueError(f"{gone[0]} is missing, and it holds more than the lookup table")
        self.gone = gone[0]


class Alone(Gguf):
    """One file by itself, whatever it belongs to."""

    def __init__(self, path):
        self.path, self.tensors, self.files, self.end, self.stored = path, [], [], 0, {}
        try:
            self.version, self.meta, self.type = self._add(path)
        except (struct.error, KeyError, MemoryError, OverflowError) as problem:
            self.close()
            raise ValueError(f"{path} is incomplete or damaged ({problem!r})") from None
        except BaseException:
            self.close()
            raise


def _round(n, to):
    return -(-n // to) * to


def _head(meta, kinds, tensors, align):
    """All bytes in front of the numbers. tensors: [(name, dims, kind, size, ...)]"""
    head, at = [b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))], 0
    for key, value in meta.items():
        kind = kinds.get(key, KINDS.get(key))
        head.append(_encode(STRING, key.encode()) + struct.pack("<I", kind) + _encode(kind, value))
    for name, dims, kind, size, *_ in tensors:
        head.append(_encode(STRING, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, at))
        at += _round(size, align)
    head = b"".join(head)
    return head + b"\0" * (-len(head) % align)


def _samples(f, start, end):
    """A hash of 65 small pieces from the beginning to the very end: it finds a copy that stopped half way, in milliseconds."""
    h = hashlib.sha256()
    for i in range(65):
        f.seek(start + max(end - start - 4096, 0) * i // 64)
        h.update(f.read(min(4096, end - start)))
    return h.hexdigest()[:16].encode()


class _Job(NamedTuple):
    """A file to write."""
    path: str
    meta: dict
    kinds: dict
    tensors: list               # (name, dims, kind, size, offset in the model; None: zeros). Zeros come last
    align: int

    def head(self, quick=b"0" * 16, sha256=b"0" * 64):
        marks = {"general.alignment": self.align, "latarnik.bytes": 0, "latarnik.quick": quick, "latarnik.sha256": sha256}
        size = len(_head({**self.meta, **marks}, self.kinds, self.tensors, self.align)) + sum(_round(t[3], self.align) for t in self.tensors)
        return _head({**self.meta, **marks, "latarnik.bytes": size}, self.kinds, self.tensors, self.align), size


def _numbers(job, model, write=lambda data: None):
    """Read all numbers of this file from the model and hand them on. Returns their checksum."""
    h = hashlib.sha256()
    with ThreadPoolExecutor(1) as pool:
        hashing = pool.submit(int)

        def put(data):   # hash one piece while the next is read and written: hashing alone is not faster than a good disk
            nonlocal hashing
            hashing.result()
            hashing = pool.submit(h.update, data)
            write(data)
        for *_, n, offset in job.tensors:
            if offset is None:
                break
            source, left = model.at(offset), n
            while left:
                data = source.read(min(left, 1 << 24))
                if not data:
                    raise ValueError(f"{model.path} ends too early: it is incomplete or damaged")
                put(data)
                left -= len(data)
            put(b"\0" * (-n % job.align))
        hashing.result()
    return h.hexdigest()


def _write(job, model):
    head, size = job.head()
    unfinished = job.path + ".part"   # a broken file never carries a good name
    try:
        with open(unfinished, "w+b") as w:
            w.write(head)
            sha256 = _numbers(job, model, w.write)
            w.truncate(size)   # the rest is zeros (Linux writes none of them, Windows does)
            w.flush()
            head, _ = job.head(_samples(w, len(head), size), sha256.encode())
            w.seek(0)
            w.write(head)
            w.flush()
            os.fsync(w.fileno())   # `share` takes these numbers away from the original next
        patiently(os.replace, unfinished, job.path)
    except BaseException:
        if os.path.exists(unfinished):
            patiently(os.remove, unfinished)
        raise
    return size


def fault(path, full=False):
    """What is wrong with this file of ours, or None. Quick: its length and some samples. Full: every byte."""
    if not os.path.exists(path):
        return "it is missing"
    try:
        g = Alone(path)
    except (ValueError, OSError) as problem:
        return str(problem)
    try:
        meta, f = g.meta, g.files[0][0]
        start, size = g.files[0][1], os.path.getsize(path)
        if "latarnik.bytes" not in meta:
            return "it is not one of our files"
        if size != meta["latarnik.bytes"]:
            return f"it has {size} bytes and should have {meta['latarnik.bytes']}"
        if _samples(f, start, size) != meta["latarnik.quick"]:
            return "its content is wrong: a copy that stopped half way?"
        if full:
            h = hashlib.sha256()
            f.seek(start)
            while data := f.read(1 << 24):
                h.update(data)
            if h.hexdigest().encode() != meta["latarnik.sha256"]:
                return "its checksum is wrong"
        return None
    finally:
        g.close()


def _settings(g):
    return {key[len(g.arch) + 1:]: value for key, value in g.meta.items() if key.startswith(g.arch + ".")}


def checksum(path):
    """The one that stands in this file of ours. `fault` compares it with the content."""
    g = Alone(path)
    g.close()
    return g.meta.get("latarnik.whole", g.meta["latarnik.sha256"]).decode()


def holes(f, start, size, pieces=256):
    """How many of so many small samples are nothing but zeros? Trained numbers never are, but an unfinished download may be."""
    empty = 0
    for i in range(pieces):
        f.seek(start + max(size - 4096, 0) * i // (pieces - 1))
        empty += not any(f.read(4096))
    return empty


def check_table(path, f, start, size, say):
    """Nobody else looks at the lookup table: whole model and parts read the same one, so they would agree on wrong words."""
    empty = holes(f, start, size)
    if empty:
        why = f"{path}: {empty} of 256 samples of the lookup table hold only zeros. Is the download complete? Compare its published SHA256"
        if empty > 2:
            raise ValueError(why)
        say("CAREFUL: " + why)


def _jobs(model, out, blocks, say):
    """The files for the frame, these blocks, and the tables that they need."""
    if model.arch != deepseek41.ARCH:
        raise ValueError(f"only {deepseek41.ARCH} can be cut into files of one block, and this is {model.arch}: use `slice`")
    if model.stored:
        raise ValueError(f"{model.path} has the shape of the model but not its weights: give me the model itself")
    if "latarnik.kind" in model.meta:
        raise ValueError(f"{model.path} is a block file already: give me the model itself")
    blocks, s = sorted(set(blocks)), _settings(model)
    if not blocks or blocks[0] < 0 or blocks[-1] >= model.blocks:
        raise ValueError(f"this model has blocks 0 to {model.blocks - 1}")
    name = re.sub(r"(-00001-of-\d{5})?\.gguf$", "", os.path.basename(model.path))
    tensors = {t[0]: (t[0], t[1], t[2], t[4], t[3]) for t in model.tensors}
    meta = {k: v for k, v in model.meta.items() if not k.startswith(("split.", "general.alignment"))}
    mark = {"latarnik.source": model.fingerprint().encode(), "latarnik.total": model.blocks}
    small = {"general.architecture": model.arch.encode(), f"{model.arch}.block_count": model.blocks}

    def job(kind, names, align=32, settings=small, **more):
        label = f"block-{more['block']:02}" if kind == "block" else kind
        marks = {"latarnik.kind": kind.encode(), **mark, **{"latarnik." + key: value for key, value in more.items()}}
        missing = [x for x in names if x not in tensors]
        if missing:
            raise ValueError(f"{model.path} has no {missing[0]}")
        return _Job(os.path.join(out, f"{name}.{label}.gguf"), {**settings, **marks}, model.type, [tensors[x] for x in names], align)
    jobs = [job("frame", ["output_norm.weight"] + [x for x in deepseek41.shared(s) if x in tensors], settings=meta)]
    if blocks[0] == 0:
        jobs.append(job("words", ["token_embd.weight"], HEAD))
    if blocks[-1] == model.blocks - 1:
        jobs.append(job("output", ["output.weight"], HEAD))
    if deepseek41.TABLE in tensors and any(deepseek41.looks_up(s, i, i + 1) for i in blocks):
        home = model.at(tensors[deepseek41.TABLE][4])
        if sum(model.at(t[3]) is home for t in model.tensors) > 1:
            jobs.append(job("engram", [deepseek41.TABLE]))
        else:
            check_table(home.name, home, model.at(tensors[deepseek41.TABLE][4]).tell(), tensors[deepseek41.TABLE][3], say)
            say(f"The lookup table has a file of its own and is not copied. Give it to the part that needs it: --engram {home.name}")
    for i in blocks:
        jobs.append(job("block", [t[0] for t in model.tensors if t[0].startswith(f"blk.{i}.")], HEAD, block=i))
        if len(jobs[-1].head()[0]) != HEAD:
            raise ValueError(f"the head of block {i} does not fit into {HEAD} bytes")
    return jobs


def sums(model, blocks, say=print):
    """{name of the file: checksum} as `split` would write them, without writing anything: to check what other machines cut from the same drive."""
    out = {}
    for j in _jobs(model, "", blocks, say):
        out[os.path.basename(j.path)] = _numbers(j, model)
        say(f"{out[os.path.basename(j.path)]}  {os.path.basename(j.path)}")
    return out


def split(model, out, blocks, say=print):
    """Write the frame, these blocks, and the tables that they need. Files that are already there and complete are left alone."""
    jobs, todo = _jobs(model, out, blocks, say), []
    os.makedirs(out, exist_ok=True)
    for j in jobs:
        done = fault(j.path) is None and _is_ours(j.path, model.fingerprint().encode())
        say(f"{j.path}: already there, complete") if done else todo.append(j)
    need, free = sum(j.head()[1] for j in todo), shutil.disk_usage(out).free
    say(f"{len(todo)} files to write, {need / 1e9:.1f} GB; {free / 1e9:.1f} GB are free in {os.path.abspath(out)}")
    if need + SPARE > free:
        raise ValueError(f"not enough room: {need / 1e9:.1f} GB to write and {SPARE / 1e9:.1f} to spare, but only {free / 1e9:.1f} GB are free")
    for n, j in enumerate(todo, 1):
        started = time.perf_counter()
        size = _write(j, model)
        say(f"{j.path}: {size / 1e9:.2f} GB at {size / 1e6 / (time.perf_counter() - started):.0f} MB/s ({n} of {len(todo)})")
    return [j.path for j in jobs]


SHARED = "ffn_up_exps.weight"   # llama.cpp reads what is missing of a block in the order gate, up, down: the middle one overlaps most


def share(folder, blocks, say=print):
    """Give one of the three expert matrices of every block to the other of two drives, so that both read at the same time.

    Only small things stand behind that matrix in a block file. They move forward into its place, and the file gets a shorter end: so
    a third is copied, and the other two thirds stay where they are. If this is interrupted, `part` refuses the block: cut it again."""
    if len(folder.places) != 2 or os.path.samefile(*folder.places):
        raise ValueError("name two folders, on two different drives")
    for i in blocks:
        path, label = folder.file(f"block-{i:02}"), f"block-{i:02}-up"
        wrong = fault(path) or (None if _is_ours(path, folder.source) else "it belongs to another model")
        if not wrong and is_shared(path):
            wrong = fault(folder.file(label))
            if wrong:
                raise ValueError(f"{folder.file(label)}: {wrong}. It is the other half of block {i}: cut this block again")
            say(f"block {i} is shared already")
            continue
        wrong = wrong or fault(path, full=True)   # the new checksums are made from what is in the file now
        wrong = wrong or ("it is in use: stop the model first" if _open_elsewhere(path) else None)
        if wrong:
            raise ValueError(f"{path}: {wrong}")
        other = next(place for place in folder.places if not os.path.samefile(place, os.path.dirname(path) or "."))
        g, started = Alone(path), time.perf_counter()
        try:
            row = sorted(g.tensors, key=lambda t: t[3])
            last = next((t for t in row if t[0].endswith(SHARED)), None)
            behind = [t for t in row if last and t[3] > last[3]]
            if last is None or sum(t[4] for t in behind) > 1 << 29:   # it goes through memory
                raise ValueError(f"{path} does not hold {SHARED} near its end: cut it again")
            tail = b"".join(g.at(t[3]).read(t[4]) for t in behind)
            free = shutil.disk_usage(other).free
            if last[4] + SPARE > free:
                raise ValueError(f"{other} needs {last[4] / 1e9:.1f} GB and {SPARE / 1e9:.1f} to spare, and {free / 1e9:.1f} GB are free")
            meta = {**{k: v for k, v in g.meta.items() if k not in ("general.alignment", "latarnik.bytes", "latarnik.quick", "latarnik.sha256")}, "latarnik.shared": 1, "latarnik.whole": g.meta["latarnik.sha256"]}
            kinds = {**g.type, "latarnik.shared": U32, "latarnik.whole": STRING}
            twin = _Job(os.path.join(other, f"{folder.name}.{label}.gguf"), {**meta, "latarnik.kind": b"twin"}, kinds, [(*last[:3], last[4], last[3])], HEAD)
            _write(twin, g)
        finally:
            g.close()
        wrong = fault(twin.path, full=True)   # read it back before the original loses its end
        if wrong:
            os.remove(twin.path)
            raise ValueError(f"{twin.path}: {wrong}. Block {i} is as it was")
        rest = _Job(path, meta, kinds, [(*t[:3], t[4], t[3]) for t in row if t is not last], HEAD)
        size = rest.head()[1]
        if size != HEAD + last[3] + len(tail):
            raise ValueError(f"{path} has gaps: cut it again")
        try:
            f = open(path, "r+b")
            try:
                f.truncate(size)   # first of all: from here on the old head does not fit, and nobody takes this file. Windows refuses while a program has it mapped
            except OSError:
                f.close()
                raise
        except OSError as problem:
            os.remove(twin.path)
            raise ValueError(f"{path} is in use ({problem}): stop the model first. Block {i} is as it was") from None
        with f:
            os.fsync(f.fileno())
            f.seek(HEAD + last[3])
            f.write(tail)
            h, left = hashlib.sha256(), size - HEAD
            f.seek(HEAD)
            while left:
                data = f.read(min(left, 1 << 24))
                h.update(data)
                left -= len(data)
            os.fsync(f.fileno())   # the end must be on the drive before a head calls it good: no sample looks at it
            head, _ = rest.head(_samples(f, HEAD, size), h.hexdigest().encode())
            f.seek(0)
            f.write(head)
            f.flush()
            os.fsync(f.fileno())
        say(f"block {i}: {last[4] / 1e9:.2f} GB now at {other}, {time.perf_counter() - started:.0f} s")


def _open_elsewhere(path):
    """Has any program this file open? Only Windows can tell: it refuses to open a file for oneself alone when somebody has it."""
    if os.name != "nt":
        return False
    import ctypes as C
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype, kernel.CloseHandle.argtypes = C.c_void_p, (C.c_void_p,)
    handle = kernel.CreateFileW(os.path.abspath(path), 0xC0000000, 0, None, 3, 0, None)   # to read and write, shared with nobody
    if handle in (None, C.c_void_p(-1).value):
        return C.get_last_error() == 32   # ERROR_SHARING_VIOLATION
    kernel.CloseHandle(handle)
    return False


def is_shared(path):
    g = Alone(path)
    g.close()
    return "latarnik.shared" in g.meta


def _is_ours(path, source):
    g = Alone(path)
    g.close()
    return g.meta.get("latarnik.source") == source


class Part(NamedTuple):
    """Blocks first..end-1, ready to be loaded."""
    files: list
    first: int
    end: int
    total: int
    source: str
    doors: doors.Doors
    expert_bytes: int = 0       # of one expert
    used: int = 0               # experts per word and block
    on_card: int = 0            # bytes that always lie on the card: everything but the experts, the table of words and the lookup table
    frame: str = None
    kinds: tuple = ()           # llama.cpp shares the expert cache among the blocks with the same number types: (blocks, bytes of one expert) for each kind

    def places(self, cache):
        """So many experts of each kind have room on the card, as llama.cpp b13880 divides it: every kind gets the same share of its experts."""
        whole = sum(blocks * size for blocks, size in self.kinds)
        return [max(int(0.99 * cache * blocks / whole) - 1, 0) for blocks, _ in self.kinds]   # one place is kept in reserve, and a little is lost between the matrices

    def too_small(self, cache, batch):
        """If a batch needs more experts than a kind has places, llama.cpp computes those blocks on the processor and does not say so. That is
        slower, and it rounds differently. Gives a sentence about what to do, or None."""
        least = min(self.places(cache), default=0)
        if not cache or not self.kinds or least >= batch * self.used:
            return None
        whole, fewest = sum(blocks * size for blocks, size in self.kinds), min(blocks for blocks, _ in self.kinds)
        enough = int((batch * self.used + 1) * whole / fewest / 0.99 / 2**20) + 2
        smaller = f"--batch {least // self.used} or " if least >= self.used else ""
        return (f"The expert cache is divided among {len(self.kinds)} kinds of blocks, and the smallest share has room for {least} experts. A batch of {batch} words "
                f"may need {batch * self.used}: then the processor computes those blocks, slower and with other rounding. Take {smaller}--expert-cache {enough}")


class Folder:
    """The files of one model, in one folder or in several: a fast disk may have room for some of the blocks only."""

    def __init__(self, path, also=()):
        self.places = [path, *also]
        frames = [x for place in self.places for x in glob.glob(os.path.join(glob.escape(place), "*.frame.gguf"))]
        if not frames or len({os.path.basename(x) for x in frames}) > 1:
            raise ValueError(f"{' and '.join(self.places)} should hold the .frame.gguf of one model; found: {', '.join(frames) or 'none'}")
        self.path, self.name = path, os.path.basename(frames[0])[:-len(".frame.gguf")]
        wrong = fault(frames[0])
        if wrong:
            raise ValueError(f"{frames[0]}: {wrong}")
        self.frame = Alone(frames[0])
        self.frame.close()   # its settings are in memory now
        self.frame.arch = self.frame.meta["general.architecture"].decode()
        self.settings, self.total = _settings(self.frame), self.frame.meta["latarnik.total"]
        self.source = self.frame.meta["latarnik.source"]

    def file(self, label):
        """Where this file is, or where it would be written."""
        paths = [os.path.join(place, f"{self.name}.{label}.gguf") for place in self.places]
        return next(filter(os.path.exists, paths), paths[0])

    def files(self):
        """All files of ours that are here, except the settings of parts, which can be made again."""
        here = (self.file(label) for label in ["frame", "words", "output", "engram"] + [f"block-{i:02}{twin}" for i in range(self.total) for twin in ("", "-up")])
        return [path for path in here if os.path.exists(path)]

    def doors(self, first, end):
        return doors.find(self.frame.arch, self.frame.meta, first, end)

    def part(self, first, end, engram=None, say=print):
        """Blocks first..end-1 as a list of files for llama.cpp. Writes their numbers into the block files where these are not right yet."""
        wrong = deepseek41.problem(self.settings, first, end)
        if wrong:
            raise ValueError(f"blocks {first} to {end - 1} cannot be a part: {wrong}")
        tables = ["words"] * (first == 0) + ["output"] * (end == self.total)
        files = [self.file(label) for label in tables]
        for i in range(first, end):
            twin = self.file(f"block-{i:02}-up")
            files += [self.file(f"block-{i:02}")] + [twin] * os.path.exists(twin)
        for path in files:
            wrong = fault(path) or (None if _is_ours(path, self.source) else "it belongs to another model")
            if wrong:
                raise ValueError(f"{path}: {wrong}")
        if deepseek41.looks_up(self.settings, first, end):
            files.append(self._engram(engram, say))
        names = f"part-{first:02}-{end - 1:02}"
        path = self.file(names)
        self._make(path, first, end, say)
        changed = [i for i in range(first, end) for twin in ("", "-up") if os.path.exists(self.file(f"block-{i:02}{twin}")) and self._number(self.file(f"block-{i:02}{twin}"), i - first)]
        if changed:
            say(f"new numbers written into {len(changed)} block files")
        kinds = _kinds(files, self.settings["expert_count"])
        part = Part([path] + files, first, end, self.total, self.source.decode(), self.doors(first, end), max(size for _, size in kinds),
                    self.settings["expert_used_count"], _on_card([path] + files), self.frame.path, kinds)
        check_numbers(part)
        return part

    def _engram(self, path, say):
        own = self.file("engram")
        path = path or (own if os.path.exists(own) else None)
        if not path:
            raise ValueError("these blocks look up groups of words: say where that table is, --engram FILE")
        g = Alone(path)
        g.close()
        width, rows = deepseek41.table_rows(self.settings)
        if [t[0] for t in g.tensors] != [deepseek41.TABLE] or g.tensors[0][1][0] != width or g.tensors[0][1][1] < rows:
            raise ValueError(f"{path} is not the lookup table of this model: expected {deepseek41.TABLE} of {width} x {rows}, and nothing else")
        with open(path, "rb") as f:
            check_table(path, f, g.files[0][1], g.tensors[0][4], say)
        return path

    def _make(self, path, first, end, say):
        """The settings of a part, its stand-in, and zeros for a table that llama.cpp insists on and that this part does not use."""
        meta, kinds, copies = deepseek41.cut_settings({k: v for k, v in self.frame.meta.items() if not k.startswith(("latarnik.", "general.alignment"))},
                                                      self.frame.type, first, end)
        meta.update({"latarnik.kind": b"part", "latarnik.source": self.source, "latarnik.first": first, "latarnik.end": end, "latarnik.total": self.total})
        have = {t[0]: t for t in self.frame.tensors}
        tensors = [(new, t[1], t[2], t[4], t[3]) for old, new in [("output_norm.weight", "output_norm.weight"), *copies.items()] for t in [have.get(old)] if t]
        words, width = len(self.frame.meta["tokenizer.ggml.tokens"][1]), self.settings["embedding_length"]
        for name, unused in (("token_embd.weight", first > 0), ("output.weight", end < self.total)):
            if unused:
                tensors.append((name, (width, words), Q4_0, width // 32 * 18 * words, None))
        job = _Job(path, meta, kinds, tensors, 32)
        if os.path.exists(path) and fault(path) is None:   # the same as last time?
            g = Alone(path)
            g.close()
            marks = ("latarnik.quick", "latarnik.sha256", "latarnik.bytes", "general.alignment")
            if {k: v for k, v in g.meta.items() if k not in marks} == meta and [t[:3] for t in g.tensors] == [[t[0], tuple(t[1]), t[2]] for t in tensors]:
                return
        need, free = job.head()[1], shutil.disk_usage(os.path.dirname(path) or ".").free
        if need + SPARE // 2 > free:
            raise ValueError(f"{path} needs {need / 1e9:.1f} GB, and only {free / 1e9:.1f} GB are free")
        frame = Alone(self.frame.path)
        try:
            say(f"{path}: {_write(job, frame) / 1e9:.2f} GB, made from the frame")
        finally:
            frame.close()

    def _number(self, path, number):
        """Give the block in this file another number. Says whether that was necessary."""
        g = Alone(path)
        g.close()
        tensors = [(re.sub(r"^blk\.\d+\.", f"blk.{number}.", t[0]), t[1], t[2], t[4]) for t in g.tensors]
        if [t[0] for t in tensors] == [t[0] for t in g.tensors]:
            return False
        head = _head(g.meta, g.type, tensors, HEAD)
        if len(head) != HEAD or g.files[0][1] != HEAD:
            raise ValueError(f"{path} has a head of another length: cut it again")
        with open(path, "r+b") as f:
            f.write(head)
            f.flush()
            os.fsync(f.fileno())
        return True


def _kinds(files, experts):
    """(blocks, bytes of one expert) for each set of number types. A block may lie in two files."""
    blocks = {}
    for path in files:
        g = Alone(path)
        g.close()
        for name, *form, size in g.tensors:
            if re.match(deepseek41.EXPERTS, name):
                _, block, matrix = name.split(".", 2)
                blocks.setdefault(block, {})[matrix] = (str(form[:2]), size)
    count = collections.Counter(tuple(sorted(b.items())) for b in blocks.values())
    return tuple(sorted((n, sum(size for _, (_, size) in kind) // experts) for kind, n in count.items()))


def _on_card(files):
    total = 0
    for path in files:
        g = Alone(path)
        g.close()
        total += sum(t[4] for t in g.tensors if t[0] not in ("token_embd.weight", deepseek41.TABLE) and not re.match(deepseek41.EXPERTS, t[0]))
    return total


def check_numbers(part):
    """Does every file hold the block that belongs at its place? With a wrong number a block would run twice or not at all, and nobody would say so."""
    at, alone = part.first, None   # alone: a block file that waits for its other half
    for path in part.files[1:]:
        g = Alone(path)
        g.close()
        if g.meta.get("latarnik.kind") == b"twin":
            if alone is None or g.meta["latarnik.block"] != alone or {t[0].split(".")[1] for t in g.tensors} != {str(alone - part.first)} or g.meta["latarnik.source"].decode() != part.source:
                raise ValueError(f"{path} does not belong here: it is the other half of block {g.meta['latarnik.block']}")
            alone = None
            continue
        if g.meta.get("latarnik.kind") != b"block":
            continue
        if alone is not None:
            raise ValueError(f"the other half of block {alone} is missing (block-{alone:02}-up): it was shared between two drives, name both folders")
        names = {t[0].split(".")[1] for t in g.tensors}
        if g.meta["latarnik.block"] != at or names != {str(at - part.first)} or g.meta["latarnik.source"].decode() != part.source:
            raise ValueError(f"{path} holds block {g.meta['latarnik.block']} under number {names}, and block {at} should be there")
        alone = at if "latarnik.shared" in g.meta else None
        at += 1
    if alone is not None:
        raise ValueError(f"the other half of block {alone} is missing (block-{alone:02}-up): it was shared between two drives, name both folders")
    if at != part.end:
        raise ValueError(f"the files end with block {at - 1}, and the part with block {part.end - 1}")
