"""Runs one part of a model on the official llama.cpp library and uses the side door (see doors.py) to hand on what comes out of it."""
import ctypes as C
import os
import re
import sys
import time
import zlib

import numpy as np

from . import deepseek41, doors
from .engine import BOOL, I32, P, Model, _Batch, _BufferOverride, _LOG, _ModelParams

_CALL = C.CFUNCTYPE(BOOL, P, BOOL, P)
WORTH_SHOWING = re.compile(r"moe|direct I/O|pin(ned|ning)|pageable|unmapped", re.I)


def be_exact():
    """Call this before the library is loaded. For 4-bit experts the cards of the RTX 50 generation would otherwise also round what goes INTO them
    to 4 bits, in batches of more than 8 words. On our toy model that doubled the error; with this setting it is that of the processor."""
    os.environ.setdefault("GGML_CUDA_MMQ_PREC", "q8")


def listen(library, path=None, show=3):
    """llama.cpp's own messages. Everything from level 2 (information) goes to the file, and to the screen from level `show`.
    What concerns the expert cache is always shown: whether it reads past the system's cache, for example, is said once and never again."""
    out, last = open(path, "a", encoding="utf-8", buffering=1) if path else None, [0]

    def log(level, text, _):
        level = last[0] = last[0] if level == 5 else level   # 5: the message before goes on
        if level >= 2:
            text = text.decode(errors="replace")
            if out:
                out.write(text)
            if level >= show or WORTH_SHOWING.search(text):
                sys.stderr.write(text)
    library._log = _LOG(log)
    library.llama.llama_log_set(library._log, None)


def too_full(free, weights, cache):
    """Why this does not fit on the card, or None. All in MiB. Windows would not say so: it takes slow shared memory, and everything crawls."""
    most = free - weights - 130   # 130: what computing and the memory of the text need at least
    if cache > most:
        return (f"the card has {free} MiB free, and the blocks need {weights} of them: " +
                (f"take --expert-cache {(most - 270) // 100 * 100} or less" if most > 500 else "give this machine fewer blocks, or close what else uses the card"))


class PartModel(Model):
    """Blocks first..end-1. Every part is given the word numbers; what it needs besides comes in and goes out as things by name."""

    def __init__(self, library, part, context=4096, batch=31, threads=4, expert_cache_mib=0, expert_ram_mib=0, words_back=None, card=True, pinning=True, stop_early=True,
                 inputs_of=()):
        """expert_cache_mib: graphics memory for the busiest experts. All the others stay in RAM or on the disk.
        expert_ram_mib: llama.cpp's own tier of experts in RAM, between the card and the disk.
        batch: above 31 words CUDA makes room for a copy of all experts of a block, and llama.cpp does not ask its expert cache.
        words_back: so many words of the last batch can be taken back, and only once: then a new batch must come. None: as many as cost nothing,
        at most 4, and at least the one that the first part needs to work a word ahead. If the expert cache is too small for that, it says so and takes 0.
        pinning: False keeps llama.cpp on Windows from pinning 12 GB of the first blocks' experts in RAM, which it does when there is no tier.
        stop_early: a part that hands on rows need not compute the scores of its unused output table.
        inputs_of: for a draft model (dspark.py). `run` then also returns "inputs", what came into these blocks, numbered as in the whole model:
        for every word the mean over the streams, one block behind the other."""
        L, self.library, self.part, self.doors = library.llama, library, part, part.doors
        if not all(part.first <= i < part.end for i in inputs_of) or inputs_of and part.end < part.total:   # a part that hands on rows may stop before they are copied
            raise ValueError(f"only the last part can show what comes into its blocks, and this one holds blocks {part.first} to {part.end - 1} of {part.total}")
        if not library.new or not doors.same_build(library.name, doors.BUILD):   # another release could compute the same steps in another order
            raise RuntimeError(f"the side doors are known for llama.cpp b13880 only ({doors.BUILD}), and this is {library.name}")
        if not 1 <= batch <= 31 or context > self.doors.most_context:
            raise ValueError(f"at most 31 words in a batch and {self.doors.most_context} in a text: beyond that the words would be wrong or the card full")
        asked = words_back is not None
        words_back = words_back if asked else min(4, max(batch - 2, 1))
        if not 0 <= words_back <= 29:
            raise ValueError(f"{words_back} words to take back: 0 to 29 are possible")
        ready = max(batch, words_back + 2) if words_back else batch   # with less, llama.cpp does not refuse: it ends the whole program (llama-batch.cpp:865)
        small = card and library.cards and part.too_small(expert_cache_mib << 20, batch)
        if small:   # not only slow: a library that has let go of the block files would read from nowhere
            raise ValueError(small)
        if card and library.cards and part.too_small(expert_cache_mib << 20, ready):   # it plans its graph for that many, although we never send them
            why = (f"to take back {words_back} of the last words llama.cpp must be ready for {ready} words at once, and the expert cache has too few places for so many. "
                   "Only the first machine needs this, and only for `write --ahead 1`")
            if asked:
                raise ValueError(f"{why}. Take a larger --expert-cache, or leave --words-back out")
            print(f"blocks {part.first} to {part.end - 1} run with --words-back 0: {why}", file=sys.stderr)
            words_back, ready = 0, batch
        self.L, self.context, self.batch, self.stop_early = L, context, batch, stop_early
        self._base(library)
        mp, cp = L.llama_model_default_params(), L.llama_context_default_params()
        mp.gpu_layers = 999 if card else 0
        if not pinning:
            mp.load_mode = 1   # mapped, and nothing else
        if card and library.cards:
            self._rules = (_BufferOverride * 2)(_BufferOverride(deepseek41.EXPERTS.encode(), library.ram), _BufferOverride(None, None))
            mp.buffer_overrides = C.cast(self._rules, P)
        paths = (C.c_char_p * len(part.files))(*[path.encode() for path in part.files])
        self.model = L.llama_model_load_from_splits(paths, len(part.files), mp)
        if not self.model:
            raise RuntimeError(f"could not load {part.files[0]} and its {len(part.files) - 1} other files")
        cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_seq_max, cp.n_rs_seq = context, ready, ready, 1, words_back
        cp.n_threads = cp.n_threads_batch = threads
        cp.n_outputs_max = batch if self.doors.every_word else 1
        cp.swa_full = cp.op_offload = False   # the full window does not help to take back words here, and costs ten times the memory
        cp.no_perf = True
        cp.moe_cache_size, cp.moe_cache_host_size, cp.moe_cache_cpu_share = expert_cache_mib << 20, expert_ram_mib << 20, 0
        self._call = _CALL(self._passing)   # keep it: llama.cpp goes on calling it
        self._reads = {step.encode(): turn for step, turn in [*self.doors.gives.values(), *((step, 1) for step in self.doors.looks)]}
        self._names = {step.encode(): name for name, (step, _) in self.doors.gives.items()}
        self._writes = {step.encode(): make for step, make in self.doors.takes.items()}
        self._watch = self._reads.keys() | self._writes.keys()
        if self._watch:
            cp.cb_eval = C.cast(self._call, P)
        self.ctx = L.llama_init_from_model(self.model, cp)
        if not self.ctx:
            L.llama_model_free(self.model)
            raise RuntimeError("could not create a context: probably not enough graphics memory")
        self.memory, self.vocab = L.llama_get_memory(self.ctx), L.llama_model_get_vocab(self.model)
        self.words, self.blocks, self.length = L.llama_vocab_n_tokens(self.vocab), L.llama_model_n_layer(self.model), 0
        self._marks = [0]
        self.inputs_of, self._mean = inputs_of, L.llama_model_n_embd(self.model)
        for i in inputs_of:
            L.llama_set_embeddings_layer_inp(self.ctx, i - part.first, True)
        self._zero = np.zeros(1, np.int32)
        self._seq = (P * batch)(*[self._zero.ctypes.data] * batch)
        self.seconds = 0.0          # of the last run
        self.words_back = words_back
        self.back = 0               # so many words can be taken back now
        self.broken = False         # did the last batch stop half-way?

    def _base(self, library):
        base = self.ggml = library.base
        for name, result, arguments in (("ggml_get_name", C.c_char_p, [P]), ("ggml_nbytes", C.c_size_t, [P]),
                                        ("ggml_backend_tensor_get", None, [P, P, C.c_size_t, C.c_size_t]),
                                        ("ggml_backend_tensor_set", None, [P, P, C.c_size_t, C.c_size_t])):
            f = getattr(base, name)
            f.restype, f.argtypes = result, arguments
        f = library.llama.llama_model_load_from_splits
        f.restype, f.argtypes = P, [C.POINTER(C.c_char_p), C.c_size_t, _ModelParams]

    # llama.cpp asks for every step of its computation "do you want to see this?", and if so, calls again when it is computed.
    # If we then say False, it leaves out the rest (of this piece of the graph).
    def _passing(self, tensor, asking, _):
        try:
            name = self.ggml.ggml_get_name(tensor)
            if not asking:
                return self._arrived(name, tensor)
            if name not in self._watch:
                return False
            self._turn[name] = turn = self._turn.get(name, 0) + 1
            return name in self._writes or turn == self._reads[name]
        except BaseException as problem:   # an exception cannot pass through llama.cpp: keep it for `run`
            self._problem = self._problem or problem
            return False

    def _arrived(self, name, tensor):
        size = self.ggml.ggml_nbytes(tensor)
        if name in self._writes:
            x = np.ascontiguousarray(self._writes[name](self._came, self._seen))
            if x.nbytes != size:
                raise RuntimeError(f"{name.decode()} has {size} bytes in llama.cpp, and {x.nbytes} came in")
            self.ggml.ggml_backend_tensor_set(tensor, x.ctypes.data, 0, size)
            self._written.add(name)
        if name in self._reads:
            thing = self._names.get(name)
            x = np.empty(size // 4, self.doors.things[thing].kind if thing else np.float32)
            self.ggml.ggml_backend_tensor_get(tensor, x.ctypes.data, 0, size)
            self._seen[name.decode()] = x
            if thing:
                self._out[thing] = x
        return not (self.stop_early and self.doors.gives and len(self._out) == len(self.doors.gives))

    @property
    def mark(self):
        """A checksum of all words in the memory. The parts of a chain compare it: a row for the right place, but for another word, would otherwise
        give a wrong text without any error."""
        return self._marks[-1]

    def rewind(self, position):
        """Forget everything from `position` on. From 0 on this is always possible."""
        if self.broken and position:   # llama.cpp would take back words even now, from copies that the last batch never made, and the scores would be wrong
            raise RuntimeError("the last batch stopped half-way, so the memory of this text may be wrong. Only a new text can follow, from position 0 on")
        if position < self.length:
            if not self.L.llama_memory_seq_rm(self.memory, 0, position, -1):
                raise RuntimeError(f"cannot take back {self.length - position} words: {self.back} of the last batch are possible now, and --words-back allows {self.words_back}. "
                                   "Start the text again from position 0")
            self.length, self.back, self.broken = position, 0, False
            del self._marks[position + 1:]

    def run(self, words, position, came=None):
        """Run these words from `position` on. Returns the things that the next part needs, or {"scores": of the last word} and perhaps "inputs"."""
        self.rewind(position)
        n = len(words)
        if position != self.length or not 0 < n <= self.batch or position + n > self.context:
            raise ValueError(f"cannot run {n} words at position {position}: {self.length} are in memory, and {self.context} fit")
        if min(words) < 0 or max(words) >= self.words:
            raise ValueError("a word with a number that this model does not know")
        lacking = [name for name in self.doors.needs if name not in (came or {})]
        if lacking:
            raise ValueError(f"this part needs {', '.join(lacking)} from the part before")
        for name in self.doors.needs:
            if self.doors.things[name].kind is np.int32 and not 0 <= came[name].min() <= came[name].max() < self.context:
                raise ValueError(f"`{name}` points outside of the memory")   # llama.cpp would look there without asking
        for name in self.doors.needs:
            self._sound(came[name], f"came in as `{name}` for")
        self._came, self._seen, self._out, self._turn, self._written, self._problem = came or {}, {}, {}, {}, set(), None
        x, at, one = np.array(words, np.int32), np.arange(position, position + n, dtype=np.int32), np.ones(n, np.int32)
        wanted = np.full(n, self.doors.every_word, np.int8)
        wanted[-1] = 1   # with no wanted word at all llama.cpp would leave out the last block
        self.length, self.back, self.broken = self.length + n, min(n, self.words_back), True   # broken until all of it has gone well
        for word in x:
            self._marks.append(zlib.crc32(word.tobytes(), self._marks[-1]))
        started = time.perf_counter()
        try:
            result = self.L.llama_decode(self.ctx, _Batch(n, x.ctypes.data, None, at.ctypes.data, one.ctypes.data, C.cast(self._seq, P), wanted.ctypes.data))
        except OSError as problem:   # llama.cpp read where nothing is, and what it has in memory now may be wrong: nobody may go on with it
            print(f"llama.cpp failed inside: {problem}. This program ends here, because its next words could be wrong", file=sys.stderr, flush=True)
            os._exit(1)
        scores = None if result or self.doors.gives else self._view(self.L.llama_get_logits(self.ctx), (1, self.words)).copy()
        inputs = {}
        if self.inputs_of and not result:   # a copy: the next run writes over them
            shown = [self._view(self.L.llama_get_embeddings_layer_inp(self.ctx, i - self.part.first), (n, self._mean)) for i in self.inputs_of]
            inputs["inputs"] = np.concatenate(shown, axis=1)
        self.seconds = time.perf_counter() - started
        if self._problem:
            raise self._problem
        if result:
            raise RuntimeError(f"llama_decode returned {result}")
        missed = [step for step in self._writes if step not in self._written] + [step.encode() for name, (step, _) in self.doors.gives.items() if name not in self._out]
        if missed:
            raise RuntimeError(f"llama.cpp never computed {b', '.join(missed).decode()}: another release, or another kind of model?")
        if not self.doors.gives:
            self._sound(scores.max(), "came out as scores of")   # of the best one: a model may forbid words with minus infinity
            self.broken = False
            return {"scores": scores, **inputs}
        out = {}
        for name in (name for name in self.doors.things if name in self._out):   # always in the same order
            thing, x = self.doors.things[name], self._out[name]
            width = x.size // n
            if x.size % n or not (width == thing.width or not thing.fixed and 0 < width < thing.width):
                raise RuntimeError(f"{x.size} numbers of `{name}` for {n} words, and {thing.width} were expected for each")
            self._sound(x, f"came out as `{name}` of")
            out[name] = x.reshape(n, width)
        self.broken = False
        return out

    def _sound(self, x, what):
        """A single broken number spoils all later ones, and then the best word is always number 0. Say at once where it began."""
        if not np.isfinite(x).all():
            raise RuntimeError(f"something that is not a number {what} blocks {self.part.first} to {self.part.end - 1}")
