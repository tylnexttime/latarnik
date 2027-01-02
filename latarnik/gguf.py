"""Read a GGUF file, cut it into stages, and write its pattern. Standard library only.

llama.cpp can show what goes INTO a block, but not what comes out of the last one. So every stage except the last
carries one block more than it is responsible for, the "probe": what goes into the probe is the stage's result.
Models that pass several streams from block to block (STREAMS) need no probe: llama.cpp gives all their streams.

A pattern has the shape of a model and almost none of its weights. It is small enough to copy in a second, and a stage that is
cut from it has its full size again. Planning uses it to try stages on a machine that does not have the model yet.
"""
import hashlib
import math
import os
import re
import struct
import time

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY, U32, BOOL, U64 = 8, 9, 4, 7, 10
PIECE = 1 << 20   # a pattern keeps about this many bytes of every kind of tensor
PATTERN = "pattern-"   # the fingerprint of a pattern, and of every stage cut from it, starts with this


def patiently(action, *paths):
    """Rename or delete a file. On Windows a virus scanner may hold a new file for a moment, and refuse what works a little later."""
    for _ in range(40):
        try:
            return action(*paths)
        except PermissionError:
            time.sleep(0.05)
    return action(*paths)


def _least(tensor):
    """A lower limit for the bytes of a tensor whose type stores at least one bit per number."""
    count = 1
    for n in tensor[1]:
        count *= n
    return tensor[3] + {0: count * 4, 1: count * 2}.get(tensor[2], count // 8)


def _row(tensor):
    """Bytes of one row. The size may count a few bytes of padding, so this is right only for tensors with many rows."""
    return tensor[4] // math.prod(tensor[1][1:])


class Gguf:
    """One model. It may be stored in several files: then `path` is the first, and all of them together look like one."""

    def __init__(self, path):
        self.path, self.tensors = path, []   # [name, dims, type, offset, size]
        self.files, self.end = [], 0         # (open file, where its tensors begin, their offset if all files were one)
        self.stored = {}                     # only in a pattern: {offset: how many bytes of this tensor are in the file}
        try:
            self.version, self.meta, self.type = self._add(path)
            if self.meta.get("split.count", 1) > 1:
                self._add_others(self.meta["split.count"])
        except BaseException:
            self.close()
            raise
        self.align = self.meta.get("general.alignment", 32)
        self.arch = self.meta["general.architecture"].decode()
        self.blocks = self.listed = self.meta[f"{self.arch}.block_count"]
        if self.arch in STREAMS:   # a last block that only guesses ahead (MTP) is not part of the chain, though it is counted and listed
            self.blocks -= self.meta.get(f"{self.arch}.nextn_predict_layers", 0)
        self.bytes = sum(os.path.getsize(f.name) for f, _, _ in self.files)

    def _add(self, path):
        """Take in the tensors of one file. Returns its version, its settings and their types."""
        self.file = f = open(path, "rb")
        self.files.append((f, 0, self.end))
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version, count, keys = struct.unpack("<IQQ", f.read(20))
        meta, kinds, tensors = {}, {}, []
        for _ in range(keys):
            key = self._string().decode()
            kind, = struct.unpack("<I", f.read(4))
            kinds[key], meta[key] = kind, self._value(kind)
        for _ in range(count):
            name = self._string().decode()
            n, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n}Q", f.read(8 * n))
            tensors.append([name, dims, *struct.unpack("<IQ", f.read(12))])
        align = meta.get("general.alignment", 32)
        data = -(-f.tell() // align) * align
        self.files[-1] = f, data, self.end
        if tensors:
            ends = sorted({t[3] for t in tensors}) + [os.path.getsize(path) - data]
            following = dict(zip(ends, ends[1:]))
            for t in tensors:
                t.append(following[t[3]] - t[3])
            if "latarnik.sizes" in meta:   # a pattern, always in one file
                true = meta["latarnik.sizes"][1]
                for t, size in zip(tensors, true):
                    self.stored[t[3]], t[4] = t[4], size
                damaged = len(true) != len(tensors) or any(self.stored[t[3]] <= 0 or self.stored[t[3]] < t[4] and self.stored[t[3]] % _row(t) for t in tensors)
            else:
                damaged = any(t[4] <= 0 for t in tensors) or ends[-1] < _least(max(tensors, key=lambda t: t[3]))
            if damaged:
                raise ValueError(f"{path} is incomplete or damaged")
            for t in tensors:
                t[3] += self.end
            self.end += -(-ends[-1] // align) * align
            self.tensors += tensors
        return version, meta, kinds

    def _add_others(self, count):
        """llama.cpp finds the other files of a model by their names, and so do we."""
        name = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", self.path, re.S)
        if self.meta.get("split.no") != 0 or not name or int(name[2]) != count:
            raise ValueError(f"{self.path} is one of {count} files of a model: give me the first, whose name must end in -00001-of-{count:05}.gguf")
        wanted = self.meta.get("split.tensors.count")
        for i in range(1, count):
            path = f"{name[1]}-{i + 1:05}-of-{count:05}.gguf"
            if not os.path.exists(path):
                raise ValueError(f"{path} is missing: this model is stored in {count} files")
            _, meta, _ = self._add(path)
            if [meta.get("split." + key) for key in ("no", "count", "tensors.count")] != [i, count, wanted]:
                raise ValueError(f"{path} is not part {i + 1} of this model")
        if not len({t[0] for t in self.tensors}) == len(self.tensors) == wanted:
            raise ValueError(f"the {count} files of {self.path} do not belong together: {len(self.tensors)} tensors, expected {wanted} different ones")

    def at(self, offset):
        """The file that holds this offset, ready to be read there."""
        file, data, start = next(f for f in reversed(self.files) if f[2] <= offset)
        file.seek(data + offset - start)
        return file

    def close(self):
        for file, _, _ in self.files:
            file.close()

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
            h.update(f"{name} {dims} {kind} {offset} {size}\n".encode() + self.at(offset).read(min(size, 4096)))
        return h.hexdigest()[:16]

    def part(self):
        """(first block, one past the last block, blocks of the whole model)"""
        m = self.meta
        return (m["latarnik.first"], m["latarnik.end"], m["latarnik.total"]) if "latarnik.first" in m else (0, self.blocks, self.blocks)

    def probe(self):
        """The number of the probe block of a stage, or None."""
        first, end, _ = self.part()
        return self.blocks - 1 if self.blocks > end - first else None

    def streams(self):
        """How many rows per word pass from block to block, if we know how to hand on more than one."""
        return self.meta.get(f"{self.arch}.hyper_connection.count", 1) if self.arch in STREAMS else 1

    def linear(self):
        """For every block: does it have linear attention, with a running state, instead of full attention? (qwen4exp)"""
        given = self.meta.get(f"{self.arch}.attention.recurrent_layers")
        if given is not None:
            return [bool(x) for x in given[1]][:self.blocks] if isinstance(given, tuple) else [bool(given)] * self.blocks
        every = self.meta.get(f"{self.arch}.full_attention_interval", 4)
        return [(i + 1) % every != 0 for i in range(self.blocks)]

    def by_block(self, key):
        """Is this setting a list with one entry for every block? Two lists of qwen4exp could have that length by chance."""
        return (self.type[key] == ARRAY and key.startswith(self.arch + ".") and len(self.meta[key][1]) == self.listed
                and not re.search(r"\.ple\.|\.rope\.dimension_sections$", key))

    def takes_streams(self):
        """Is this a later stage that tells the patched library to take all streams? The official library does not know this setting."""
        return bool(self.meta.get(f"{self.arch}.hyper_connection.stage_input"))

    def lookup(self):
        """The block that looks up groups of words in a table of its own, and so needs the words themselves, or None. (qwen4exp)"""
        given = self.meta.get(f"{self.arch}.ple.layers")
        return given[1][0] if given and given[1] else None


# Architectures that can be cut, read in llama.cpp b12994's source: one row per word is all that passes from
# block to block, and no block behaves differently because of its number. Others may work, and may also give wrong words
# without any error, so they need an explicit --unchecked. Two that look harmless and are not: openai-moe alternates two
# kinds of blocks by their number, and nanbeige can run all its blocks twice.
# qwen4exp was read in b13880's source (src/models/qwen4exp.cpp). It breaks both rules, and `cut` and the engine know how: several
# streams pass from block to block, and the kind of attention follows from the block's number unless the file lists it.
STREAMS = {"qwen4exp"}
CAN_BE_CUT = {"gemma4", "llama", "qwen3", "qwen3moe"} | STREAMS


def can_cut(model):
    """Returns (yes, reason)."""
    if "latarnik.first" in model.meta:
        return False, "this is already a stage: cut the whole model again"
    if model.arch == "deepseek41":   # see parts.py
        return False, "stages of deepseek41 are made in another way, from files of one block: `latarnik blocks`"
    for key in ("general.tensor_extra.name", "prism.hadamard.version"):
        if key in model.meta:
            return False, f"its settings ({key}) name blocks by their number"
    for key, value in model.meta.items():
        if "hyper_connection.count" in key and value > 1 and model.arch not in STREAMS:
            return False, f"{model.arch} passes {value} streams from block to block, and llama.cpp shows only their mean"
    if model.meta.get(f"{model.arch}.nextn_predict_layers", 0) and model.arch not in STREAMS:
        return False, "its last block only guesses ahead (MTP) and is not part of the chain"
    if model.meta.get(f"{model.arch}.embedding_length_per_layer_input", 0) and model.arch not in STREAMS:
        return False, f"{model.arch} looks up every word again in every block, and a later stage never sees the words"
    if model.meta.get(f"{model.arch}.attention.shared_kv_layers", 0):
        return False, f"blocks of this {model.arch} use the memory of other blocks"
    if model.meta.get(f"{model.arch}.rope.section_order", b"tyxz") != b"tyxz":
        return False, "llama.cpp gives rows other positions than words in this model"   # llama-graph.cpp, lines 271 to 297
    if model.arch not in CAN_BE_CUT:
        return False, f"nobody has checked {model.arch} yet"
    if model.arch in STREAMS:   # llama.cpp takes the heads, the experts used and their width from the first block, for all blocks
        for key in filter(model.by_block, model.meta):
            if not key.endswith(("attention.recurrent_layers", "attention.compress_ratios")) and len(set(model.meta[key][1][:model.blocks])) > 1:
                return False, f"its blocks differ in {key}, and llama.cpp may use the value of a stage's first block for all of them"
    if model.streams() > 1:
        return True, f"{model.streams()} rows per word; every stage but the first needs the patched library, see docs/DESIGN.md"
    return True, "one row per word"


def _encode(kind, value):
    if kind == STRING:
        return struct.pack("<Q", len(value)) + value
    if kind == ARRAY:
        inner, items = value
        body = b"".join(_encode(STRING, x) for x in items) if inner == STRING else struct.pack(f"<{len(items)}{SCALAR[inner]}", *items)
        return struct.pack("<IQ", inner, len(items)) + body
    return struct.pack("<" + SCALAR[kind], value)


def _shape(model):
    """What decides where a model can be cut. full: the blocks with full attention, or None if that does not matter.
    lookup: the block that looks up the words of the text, or None."""
    full, lookup = None, None
    if model.arch == "gemma4":
        sliding = model.meta.get("gemma4.attention.sliding_window_pattern", (None, [False] * model.blocks))[1]
        full = [i for i, x in enumerate(sliding) if not x]
    if model.arch == "qwen4exp":
        full, lookup = [i for i, x in enumerate(model.linear()) if not x], model.lookup()
    return dict(blocks=model.blocks, streams=model.streams(), full=full, lookup=lookup)


def stage_problem(size, first, end):
    """Why blocks first..end-1 cannot be a stage of their own, or None. size: see `sizes`; `_shape` is enough."""
    full, total, lookup = size["full"], size["blocks"], size["lookup"]
    if first and lookup is not None and first <= lookup < end:
        return f"block {lookup} looks up the words of the text, and only the first stage sees them: cut after it"
    if full is None:
        return None
    if size["streams"] > 1:
        if not 0 < sum(first <= i < end for i in full) < end - first:   # llama.cpp stops the whole program when one of its two memories is not used
            return "a stage of qwen4exp needs at least one block of each kind. Full attention: " + ", ".join(map(str, full))
        return None
    if end - first + (end < total) < 2:
        return "a stage of gemma4 needs at least two blocks"
    if not any(first <= i <= end for i in full):   # the probe counts: llama.cpp makes room for its memory too
        return "a stage of gemma4 needs at least one block with full attention: " + ", ".join(map(str, full))
    return None


def check_stage(model, first, end):
    """Why blocks first..end-1 of this model cannot be a stage of their own, or None."""
    return stage_problem(_shape(model), first, end)


def sizes(model):
    """What planning has to know about a model, in numbers that fit into a small file. Per block, in bytes:
    block: all of it; experts: its experts; probe: what a far stage needs of it as its probe; kv: memory per word of context.
    For the whole model, width: numbers per word that go from stage to stage; output: the output table; other: what every stage
    carries in its file besides its blocks; ends: what only the first and only the last stage carry; used: the part of the experts that
    one word uses; streams, full, lookup: see `_shape`."""
    n, a, shape = model.blocks, model.arch, _shape(model)
    get = lambda key, other=None: model.meta.get(f"{a}.{key}", other)
    at = lambda value, i: value[1][i] if isinstance(value, tuple) else value
    wide = shape["streams"] > 1
    block, experts, probe, rest = [0] * n, [0] * n, [0] * n, {}
    for name, _, _, _, size in model.tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if not m:
            rest[name] = size
            continue
        i = int(m[1])
        if i < n:   # a block that only guesses ahead (MTP) is in no stage
            block[i] += size
            experts[i] += size if "_exps" in m[2] else 0
            probe[i] += 0 if wide or m[2].startswith("ffn_") else size
    width, heads, sliding, kv = get("embedding_length", 0), get("attention.head_count", 1), get("attention.sliding_window_pattern"), []
    for i in range(n):
        kind = "_swa" if sliding and at(sliding, i) else ""
        usual = width // (at(heads, i) or 1)
        row = sum(get(f"attention.{x}_length{kind}", get(f"attention.{x}_length", usual)) for x in ("key", "value"))
        row *= at(get("attention.head_count_kv", heads), i)
        if wide:   # the sparse attention keeps one more key per word, plain and pooled; a running state does not grow with the text
            row = row + 2 * get("attention.indexer.key_length", 0) if i in shape["full"] else 0
        kv.append(2 * row)   # two bytes per number
    output, count = rest.get("output.weight", rest.get("token_embd.weight", 0)), get("expert_count", 0)
    ends = [sum(x for name, x in rest.items() if name.startswith(what)) if wide else 0 for what in ("per_layer_token_embd.", "output.")]
    return dict(shape, source=model.fingerprint().replace(PATTERN, ""), width=width * shape["streams"], block=block, experts=experts, probe=probe, kv=kv,
                output=output, other=sum(rest.values()) - sum(ends), ends=ends, used=get("expert_used_count", count) / count if count else 1)


def _settings(model):
    """(settings, their types) for a file made from this model. What is written is always one file."""
    return {k: v for k, v in model.meta.items() if not k.startswith("split.")}, dict(model.type)


def _head(model, meta, kinds, table):
    """All bytes in front of the tensors' numbers. table: (name, dims, type, position) of every tensor."""
    head = [b"GGUF" + struct.pack("<IQQ", model.version, len(table), len(meta))]
    for key, value in meta.items():
        head.append(_encode(STRING, key.encode()) + struct.pack("<I", kinds[key]) + _encode(kinds[key], value))
    for name, dims, kind, position in table:
        head.append(_encode(STRING, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, position))
    head = b"".join(head)
    return head + b"\0" * (-len(head) % model.align)


def _write(model, out, head, pieces):
    """A new GGUF file. pieces: (offset in `model`, size) of the numbers, in order. Returns the size of the file."""
    unfinished = out + ".part"   # so that a broken file never carries a good name
    try:
        with open(unfinished, "wb") as w:
            w.write(head)
            for offset, size in pieces:
                stored, done = model.stored.get(offset, size), 0
                while done < size:   # from a pattern: its few rows, over and over
                    block = model.at(offset + done % stored).read(min(size - done, stored - done % stored, 1 << 24))
                    if not block:
                        raise ValueError(f"{model.path} ends too early: it is incomplete or damaged")
                    w.write(block)
                    done += len(block)
                w.write(b"\0" * (-size % model.align))
        patiently(os.replace, unfinished, out)
    except BaseException:   # a full disk, or Ctrl+C: do not leave gigabytes behind
        if os.path.exists(unfinished):
            patiently(os.remove, unfinished)
        raise
    return os.path.getsize(out)


def _plan(model, first, end):
    """Blocks first..end-1 as a file: what `_write` needs."""
    total = model.blocks
    if not 0 <= first < end <= total:
        raise ValueError(f"cannot cut blocks {first} to {end} out of {total}")
    problem = check_stage(model, first, end)
    if problem:
        raise ValueError(f"blocks {first} to {end - 1} cannot be a stage: {problem}")
    wide = model.streams() > 1
    keep = list(range(first, end)) + ([end] if end < total and not wide else [])   # the probe
    new = {old: i for i, old in enumerate(keep)}
    meta, kinds = _settings(model)
    meta.pop("latarnik.sizes", None)   # a stage cut from a pattern has its full size
    meta[f"{model.arch}.block_count"] = len(keep)
    for key in filter(model.by_block, model.meta):
        meta[key] = (meta[key][0], [meta[key][1][i] for i in keep])
    useless = ()
    if wide:
        meta.pop(f"{model.arch}.nextn_predict_layers", None)
        key = f"{model.arch}.attention.recurrent_layers"   # the blocks get new numbers, so their kinds must be listed
        meta[key], kinds[key] = (U32, [int(x) for x in model.linear()[first:end]]), ARRAY
        if first:   # this tells the patched library to take all streams; the first stage takes words
            key = f"{model.arch}.hyper_connection.stage_input"
            meta[key], kinds[key] = True, BOOL
        if end < total:
            useless += ("output.",)   # only the last stage writes words, and llama.cpp is content with token_embd
        if model.lookup() not in keep:
            useless += ("per_layer_token_embd.",)
            meta = {k: v for k, v in meta.items() if not k.startswith((f"{model.arch}.ple.", f"{model.arch}.embedding_length_per_layer_input"))}
    for key, value in (("first", first), ("end", end), ("total", total)):
        meta["latarnik." + key], kinds["latarnik." + key] = value, U32
    meta["latarnik.source"], kinds["latarnik.source"] = model.fingerprint().encode(), STRING
    table, pieces, position = [], [], 0
    for name, dims, kind, offset, size in model.tensors:
        if name.startswith(useless):
            continue
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m:
            if int(m[1]) not in new:
                continue
            name = f"blk.{new[int(m[1])]}.{m[2]}"
        table.append((name, dims, kind, position))
        pieces.append((offset, size))
        position += -(-size // model.align) * model.align
    return _head(model, meta, kinds, table), pieces


def stage_size(model, first, end):
    """How many bytes `cut` will write."""
    head, pieces = _plan(model, first, end)
    return len(head) + sum(-(-size // model.align) * model.align for _, size in pieces)


def stage_bytes(size, first, end):
    """About the same, when only the numbers of `sizes` are at hand."""
    probe = size["streams"] == 1   # all of it, if there is a next block
    return sum(size["block"][first:end + probe]) + size["other"] + size["ends"][0] * (first == 0) + size["ends"][1] * (end == size["blocks"])


def cut(model, out, first, end):
    """Write blocks first..end-1 of `model` to `out`. Returns the size in bytes."""
    return _write(model, out, *_plan(model, first, end))


def pattern(model, out, piece=PIECE):
    """Write the pattern of `model`: its whole header, but only the first rows of each KIND of tensor. Returns the size in bytes.

    Real rows, not zeros, so that the numbers in them are numbers that a graphics card meets in real life."""
    if model.stored or "latarnik.first" in model.meta:
        raise ValueError(f"{model.path} is not a whole model")
    meta, kinds = _settings(model)
    meta["latarnik.source"], kinds["latarnik.source"] = (PATTERN + model.fingerprint()).encode(), STRING
    meta["latarnik.sizes"], kinds["latarnik.sizes"] = (U64, [t[4] for t in model.tensors]), ARRAY
    places, table, pieces, position = {}, [], [], 0
    for tensor in model.tensors:
        name, dims, kind, offset, size = tensor
        what = re.sub(r"^blk\.\d+\.", "", name), dims, kind, size
        if what not in places:
            stored = size
            if size > piece and math.prod(dims[1:]) >= max(32, model.align):   # with fewer rows, padding could look like a part of them
                row = _row(tensor)
                step = row * (model.align // math.gcd(row, model.align))   # no padding after the last row, or repeating would shift them
                stored = min(size, step * -(-piece // step))
            places[what] = position
            pieces.append((offset, stored))
            position += -(-stored // model.align) * model.align
        table.append((name, dims, kind, places[what]))
    return _write(model, out, _head(model, meta, kinds, table), pieces)


def words_id(g, count=None):
    """A short name for the list of the first `count` tokens, so that two machines can compare their lists."""
    words = g.meta["tokenizer.ggml.tokens"][1][:count]
    return hashlib.sha256(b"".join(len(w).to_bytes(4, "little") + w for w in words)).hexdigest()[:16]


def _fits_words(big, count):
    """The small model knows the first `count` tokens of the big one. Are all others padding? Returns (yes, explanation)."""
    extra = big.meta["tokenizer.ggml.tokens"][1][count:]
    real = [x for x in extra if not re.search(rb"pad|unused|reserved", x, re.I)]
    if real:
        return False, f"the model knows {len(real)} real tokens that the guesser does not, for example {real[0]!r}"
    return True, f"{count} tokens equal" + (f", {len(extra)} more in the model are padding" if extra else "")


def far_same_words(big, count, name):
    """`same_words`, when only the number of the small model's tokens and their `words_id` are known."""
    if count > len(big.meta["tokenizer.ggml.tokens"][1]) or words_id(big, count) != name:
        return False, "the two models do not know the same tokens"
    return _fits_words(big, count)


def same_words(big, small):
    """Can `small` guess for `big`? Returns (yes, explanation).

    Every token the small model knows must be the same token in the big one. The big one may have more, as long as the
    rest is padding. A wrong list could never change an answer, because every guess is checked, but it would waste time.
    """
    for g in (big, small):
        if "tokenizer.ggml.tokens" not in g.meta:
            raise ValueError(f"{g.path} has no list of words")
    a, b = (g.meta["tokenizer.ggml.tokens"][1] for g in (big, small))
    wrong = sum(x != y for x, y in zip(a, b))
    if wrong:
        return False, f"{wrong} of the first {min(len(a), len(b))} tokens differ"
    if len(b) > len(a):
        return False, f"the guesser knows {len(b) - len(a)} tokens more than the model"
    return _fits_words(big, len(b))
