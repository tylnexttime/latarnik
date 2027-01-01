"""Read a GGUF file and cut it into stages. Standard library only.

llama.cpp can show what goes INTO a block, but not what comes out of the last one. So every stage except the last
carries one block more than it is responsible for, the "probe": what goes into the probe is the stage's result.
"""
import hashlib
import os
import re
import struct

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY, U32 = 8, 9, 4


def _least(tensor):
    """A lower limit for the bytes of a tensor whose type stores at least one bit per number."""
    count = 1
    for n in tensor[1]:
        count *= n
    return tensor[3] + {0: count * 4, 1: count * 2}.get(tensor[2], count // 8)


class Gguf:
    def __init__(self, path):
        self.path = path
        self.file = f = open(path, "rb")
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        self.version, tensors, keys = struct.unpack("<IQQ", f.read(20))
        self.meta, self.type = {}, {}
        for _ in range(keys):
            key = self._string().decode()
            kind, = struct.unpack("<I", f.read(4))
            self.type[key], self.meta[key] = kind, self._value(kind)
        self.tensors = []   # [name, dims, type, offset, size]
        for _ in range(tensors):
            name = self._string().decode()
            n, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n}Q", f.read(8 * n))
            self.tensors.append([name, dims, *struct.unpack("<IQ", f.read(12))])
        self.align = self.meta.get("general.alignment", 32)
        self.data = -(-f.tell() // self.align) * self.align
        ends = sorted({t[3] for t in self.tensors}) + [os.path.getsize(path) - self.data]
        following = dict(zip(ends, ends[1:]))
        for t in self.tensors:
            t.append(following[t[3]] - t[3])
        if any(t[4] <= 0 for t in self.tensors) or ends[-1] < _least(max(self.tensors, key=lambda t: t[3])):
            raise ValueError(f"{path} is incomplete or damaged")
        self.arch = self.meta["general.architecture"].decode()
        self.blocks = self.meta[f"{self.arch}.block_count"]

    def _string(self):
        size, = struct.unpack("<Q", self.file.read(8))
        return self.file.read(size)

    def _value(self, kind):
        if kind == STRING:
            return self._string()
        if kind == ARRAY:
            inner, n = struct.unpack("<IQ", self.file.read(12))
            if inner == STRING:
                return inner, [self._string() for _ in range(n)]
            code = SCALAR[inner]
            return inner, list(struct.unpack(f"<{n}{code}", self.file.read(n * struct.calcsize(code))))
        return struct.unpack("<" + SCALAR[kind], self.file.read(struct.calcsize(SCALAR[kind])))[0]

    def fingerprint(self):
        """The same for every stage cut from one file, and another one for its fine-tuned twin: a hash of the architecture's
        settings, of all tensor names, shapes and types, and of the first bytes of every tensor."""
        if "latarnik.source" in self.meta:
            return self.meta["latarnik.source"].decode()
        h = hashlib.sha256()
        for key in sorted(k for k in self.meta if k.startswith(self.arch + ".")):
            h.update(f"{key} {self.meta[key]}\n".encode())
        for name, dims, kind, offset, size in self.tensors:
            self.file.seek(self.data + offset)
            h.update(f"{name} {dims} {kind} {offset} {size}\n".encode() + self.file.read(min(size, 4096)))
        return h.hexdigest()[:16]

    def part(self):
        """(first block, one past the last block, blocks of the whole model)"""
        m = self.meta
        return (m["latarnik.first"], m["latarnik.end"], m["latarnik.total"]) if "latarnik.first" in m else (0, self.blocks, self.blocks)


# Architectures that can be cut, read in llama.cpp b12994's source: one row per word is all that passes from
# block to block, and no block behaves differently because of its number. Others may work, and may also give wrong words
# without any error, so they need an explicit --unchecked. Two that look harmless and are not: openai-moe alternates two
# kinds of blocks by their number, and nanbeige can run all its blocks twice.
CAN_BE_CUT = {"gemma4", "llama", "qwen3", "qwen3moe"}


def can_cut(model):
    """Returns (yes, reason)."""
    if "latarnik.first" in model.meta:
        return False, "this is already a stage: cut the whole model again"
    for key in ("general.tensor_extra.name", "prism.hadamard.version"):
        if key in model.meta:
            return False, f"its settings ({key}) name blocks by their number"
    for key, value in model.meta.items():
        if "hyper_connection.count" in key and value > 1:
            return False, f"{model.arch} passes {value} streams from block to block, and llama.cpp shows only their mean"
    if model.meta.get(f"{model.arch}.embedding_length_per_layer_input", 0):
        return False, f"{model.arch} looks up every word again in every block, and a later stage never sees the words"
    if model.meta.get("split.count", 1) > 1:
        return False, "this model is stored in several files: join them first with llama-gguf-split --merge"
    if model.meta.get(f"{model.arch}.attention.shared_kv_layers", 0):
        return False, f"blocks of this {model.arch} use the memory of other blocks"
    if model.arch not in CAN_BE_CUT:
        return False, f"nobody has checked {model.arch} yet"
    return True, "one row per word"


def _encode(kind, value):
    if kind == STRING:
        return struct.pack("<Q", len(value)) + value
    if kind == ARRAY:
        inner, items = value
        body = b"".join(_encode(STRING, x) for x in items) if inner == STRING else struct.pack(f"<{len(items)}{SCALAR[inner]}", *items)
        return struct.pack("<IQ", inner, len(items)) + body
    return struct.pack("<" + SCALAR[kind], value)


def check_stage(model, first, end):
    """Why blocks first..end-1 cannot be a stage of their own, or None."""
    if model.arch == "gemma4":
        if end - first + (end < model.blocks) < 2:
            return "a stage of gemma4 needs at least two blocks"
        sliding = model.meta.get("gemma4.attention.sliding_window_pattern")
        if sliding and all(sliding[1][first:end + 1]):
            return "a stage of gemma4 needs at least one block with full attention: " + ", ".join(str(i) for i, x in enumerate(sliding[1]) if not x)
    return None


def cut(model, out, first, end):
    """Write blocks first..end-1 of `model` to `out`. Returns the size in bytes."""
    total = model.blocks
    if not 0 <= first < end <= total:
        raise ValueError(f"cannot cut blocks {first} to {end} out of {total}")
    keep = list(range(first, end)) + ([end] if end < total else [])   # the probe
    new = {old: i for i, old in enumerate(keep)}
    meta, kinds = dict(model.meta), dict(model.type)
    meta[f"{model.arch}.block_count"] = len(keep)
    for key, value in model.meta.items():   # settings that are given block by block
        if kinds[key] == ARRAY and key.startswith(model.arch + ".") and len(value[1]) == total:
            meta[key] = (value[0], [value[1][i] for i in keep])
    for key, value in (("first", first), ("end", end), ("total", total)):
        meta["latarnik." + key], kinds["latarnik." + key] = value, U32
    meta["latarnik.source"], kinds["latarnik.source"] = model.fingerprint().encode(), STRING
    tensors = []
    for name, dims, kind, offset, size in model.tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m:
            if int(m[1]) not in new:
                continue
            name = f"blk.{new[int(m[1])]}.{m[2]}"
        tensors.append((name, dims, kind, offset, size))
    unfinished = out + ".part"   # so that a broken stage never carries a good name
    with open(unfinished, "wb") as w:
        w.write(b"GGUF" + struct.pack("<IQQ", model.version, len(tensors), len(meta)))
        for key, value in meta.items():
            w.write(_encode(STRING, key.encode()) + struct.pack("<I", kinds[key]) + _encode(kinds[key], value))
        position = 0
        for name, dims, kind, _, size in tensors:
            w.write(_encode(STRING, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, position))
            position += -(-size // model.align) * model.align
        w.write(b"\0" * (-w.tell() % model.align))
        for _, _, _, offset, size in tensors:
            model.file.seek(model.data + offset)
            left = size
            while left:
                block = model.file.read(min(left, 1 << 24))
                if not block:
                    raise ValueError(f"{model.path} ends too early: it is incomplete or damaged")
                w.write(block)
                left -= len(block)
            w.write(b"\0" * (-size % model.align))
    os.replace(unfinished, out)
    return os.path.getsize(out)


def same_words(big, small):
    """Can `small` guess for `big`? Returns (yes, explanation).

    Every token the small model knows must be the same token in the big one. The big one may have more, as long as the
    rest is padding. A wrong list could never change an answer, because every guess is checked, but it would waste time.
    """
    a, b = (g.meta["tokenizer.ggml.tokens"][1] for g in (big, small))
    wrong = sum(x != y for x, y in zip(a, b))
    if wrong:
        return False, f"{wrong} of the first {min(len(a), len(b))} tokens differ"
    if len(b) > len(a):
        return False, f"the guesser knows {len(b) - len(a)} tokens more than the model"
    extra = a[len(b):]
    real = [x for x in extra if not re.search(rb"pad|unused|reserved", x, re.I)]
    if real:
        return False, f"the model knows {len(real)} real tokens that the guesser does not, for example {real[0]!r}"
    return True, f"{len(b)} tokens equal" + (f", {len(extra)} more in the model are padding" if extra else "")
