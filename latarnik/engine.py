"""A thin wrapper around the official, prebuilt llama.cpp library. No compiler is needed on any machine.

llama.cpp passes its settings by value, and their order changes between releases. We know the layouts below and recognise
them by their default values. With any other layout `Library` refuses to run, because guessing here means crashes at best.
"""
import ctypes as C
import os
import sys

import numpy as np

BUILDS = "b12994 or b13880"   # the releases that we have run; another one may have another layout
P, I32, U32, F32, BOOL = C.c_void_p, C.c_int32, C.c_uint32, C.c_float, C.c_bool


class _ModelParams(C.Structure):
    _fields_ = [("devices", P), ("buffer_overrides", P), ("gpu_layers", I32), ("split_mode", I32), ("load_mode", I32),
                ("lazy_mode", I32), ("main_gpu", I32), ("tensor_split", P), ("progress", P), ("progress_data", P),
                ("kv_overrides", P)] + [(n, BOOL) for n in ("vocab_only", "check_tensors", "use_extra_bufts", "no_host",
                                                            "no_alloc", "load_mtp")]


def _context_params(new):
    """`new`: with the type of activations, the RAM tier for experts and the folder for offloaded memory."""
    fields = ([(n, U32) for n in ("n_ctx", "n_batch", "n_ubatch", "n_seq_max", "n_rs_seq", "n_outputs_max", "n_outputs_max_per_seq")]
              + [(n, I32) for n in ("n_threads", "n_threads_batch", "ctx_type", "rope_scaling", "pooling", "attention", "flash_attn")]
              + [(n, F32) for n in ("rope_base", "rope_scale", "yarn_ext", "yarn_attn", "yarn_fast", "yarn_slow")]
              + [("yarn_orig", U32), ("cb_eval", P), ("cb_eval_data", P), ("type_k", I32), ("type_v", I32)]
              + ([("type_act", I32)] if new else [])
              + [("moe_cache_size", C.c_size_t), ("moe_cache_cpu_share", F32)]
              + ([("moe_cache_host_size", C.c_size_t), ("kv_offload_dir", C.c_char_p)] if new else [])
              + [("abort", P), ("abort_data", P)]
              + [(n, BOOL) for n in ("embeddings", "offload_kqv", "no_perf", "op_offload", "swa_full", "kv_unified")]
              + [("samplers", P), ("n_samplers", C.c_size_t), ("ctx_other", P)]
              + [("spare", C.c_char * 256)])   # so that a longer structure of a later release cannot write over anything
    return type("ContextParams", (C.Structure,), {"_fields_": fields})


def _fits(p):
    """Are these llama.cpp's default values?"""
    return ((p.n_batch, p.n_ubatch, p.type_k, p.type_v) == (2048, 512, 1, 1) and p.flash_attn == -1
            and (p.embeddings, p.offload_kqv, p.op_offload, p.swa_full) == (False, True, True, True)
            and not any(getattr(p, name, None) for name in ("cb_eval", "cb_eval_data", "type_act", "moe_cache_size", "moe_cache_cpu_share",
                                                            "moe_cache_host_size", "kv_offload_dir", "abort", "abort_data", "kv_unified",
                                                            "samplers", "n_samplers", "ctx_other")))


class _Batch(C.Structure):
    _fields_ = [("n_tokens", I32)] + [(n, P) for n in ("token", "embd", "pos", "n_seq_id", "seq_id", "logits")]


class _BufferOverride(C.Structure):
    _fields_ = [("pattern", C.c_char_p), ("buffer_type", P)]


_LOG = C.CFUNCTYPE(None, C.c_int, C.c_char_p, P)


class Library:
    """The llama.cpp library in `folder`, with the devices of this machine."""

    def __init__(self, folder):
        folder = os.path.abspath(folder)
        if os.name == "nt":
            os.add_dll_directory(folder)
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]
        name = (lambda n: n + ".dll") if os.name == "nt" else (lambda n: "lib" + n + ".so")
        base, ggml, self.llama = (C.CDLL(os.path.join(folder, name(n)), mode=C.RTLD_GLOBAL) for n in ("ggml-base", "ggml", "llama"))
        self._log = _LOG(lambda level, text, _: sys.stderr.write(text.decode(errors="replace")) if level == 4 else None)
        for function, result, arguments in (
                ("llama_log_set", None, (_LOG, P)), ("llama_backend_init", None, ()),
                ("llama_model_default_params", _ModelParams, ()),
                ("llama_model_load_from_file", P, (C.c_char_p, _ModelParams)), 
                ("llama_free", None, (P,)), ("llama_model_free", None, (P,)),
                ("llama_decode", I32, (P, _Batch)), ("llama_get_memory", P, (P,)),
                ("llama_memory_seq_rm", BOOL, (P, I32, I32, I32)), ("llama_get_logits", P, (P,)),
                ("llama_set_embeddings_layer_inp", None, (P, U32, BOOL)), ("llama_get_embeddings_layer_inp", P, (P, U32)),
                ("llama_model_get_vocab", P, (P,)), ("llama_vocab_n_tokens", I32, (P,)), ("llama_vocab_is_eog", BOOL, (P, I32)),
                ("llama_model_n_embd", I32, (P,)), ("llama_model_n_layer", I32, (P,)),
                ("llama_tokenize", I32, (P, C.c_char_p, I32, P, I32, BOOL, BOOL)),
                ("llama_detokenize", I32, (P, P, I32, P, I32, BOOL, BOOL))):
            f = getattr(self.llama, function, None)
            if f is None:
                raise RuntimeError(f"this llama.cpp has no {function}. Please use release {BUILDS}")
            f.restype, f.argtypes = result, list(arguments)
        self.llama.llama_log_set(self._log, None)
        for new in (True, False):
            self.llama.llama_context_default_params.restype = layout = _context_params(new)
            if _fits(self.llama.llama_context_default_params()):
                break
        else:
            raise RuntimeError(f"this llama.cpp has settings in an order that I do not know. Please use release {BUILDS}")
        self.has_ram_tier = new
        base.ggml_version.restype = base.ggml_commit.restype = C.c_char_p
        self.name = f"ggml {base.ggml_version().decode()} {base.ggml_commit().decode()}"
        self.llama.llama_init_from_model.restype, self.llama.llama_init_from_model.argtypes = P, [P, layout]
        ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
        ggml.ggml_backend_load_all_from_path(folder.encode())
        base.ggml_backend_cpu_buffer_type.restype = P
        self.ram = base.ggml_backend_cpu_buffer_type()
        self.llama.llama_backend_init()
        self.cards = self._find_cards(ggml, base)


    @staticmethod
    def _find_cards(ggml, base):
        """[(name, free MiB, MiB)] of the graphics cards that llama.cpp can use."""
        ggml.ggml_backend_dev_count.restype = C.c_size_t
        ggml.ggml_backend_dev_get.restype, ggml.ggml_backend_dev_get.argtypes = P, [C.c_size_t]
        base.ggml_backend_dev_type.restype, base.ggml_backend_dev_type.argtypes = C.c_int, [P]
        base.ggml_backend_dev_description.restype, base.ggml_backend_dev_description.argtypes = C.c_char_p, [P]
        base.ggml_backend_dev_memory.restype, base.ggml_backend_dev_memory.argtypes = None, [P, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
        cards = []
        for i in range(ggml.ggml_backend_dev_count()):
            device = ggml.ggml_backend_dev_get(i)
            if base.ggml_backend_dev_type(device) == 1:   # a graphics card with its own memory
                free, total = C.c_size_t(), C.c_size_t()
                base.ggml_backend_dev_memory(device, C.byref(free), C.byref(total))
                cards.append((base.ggml_backend_dev_description(device).decode(), free.value >> 20, total.value >> 20))
        return cards


class Model:
    """A whole model or one stage of it.

    takes: "tokens" (the first stage, or a whole model) or "rows" (hidden rows from the stage before)
    gives: "rows" (what goes into the probe block) or "scores" (one score per known token)
    """

    def __init__(self, library, path, takes="tokens", gives="scores", context=4096, batch=512, threads=4,
                 experts_in_ram=0, expert_cache_mib=0, probe=0):
        """experts_in_ram: the experts of the first N blocks stay in RAM and run on the processor.
        expert_cache_mib: graphics memory for the busiest of those experts (llama.cpp's own expert cache).
        probe: the number of the probe block, for a stage that gives rows."""
        L = self.L = library.llama
        self.library = library   # keep it: llama.cpp goes on calling its log function
        mp, cp = L.llama_model_default_params(), L.llama_context_default_params()
        mp.gpu_layers = 999
        in_ram = [rf"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps" for i in range(experts_in_ram)]
        if gives == "rows" and probe:   # a far stage never writes a word: these would fill its graphics memory for nothing
            in_ram += [r"^output\.weight", r"^token_embd\.weight", rf"blk\.{probe}\.ffn_"]
        if in_ram:
            rules = [_BufferOverride(pattern.encode(), library.ram) for pattern in in_ram]
            self._rules = (_BufferOverride * (len(rules) + 1))(*rules, _BufferOverride(None, None))
            mp.buffer_overrides = C.cast(self._rules, P)
        self.model = L.llama_model_load_from_file(path.encode(), mp)
        if not self.model:
            raise RuntimeError(f"could not load {path}")
        cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_seq_max = context, batch, batch, 1
        cp.n_threads = cp.n_threads_batch = threads
        cp.swa_full = cp.no_perf = True   # the full sliding window: wrong guesses must be forgettable
        cp.moe_cache_size = expert_cache_mib << 20
        if gives == "rows" and probe and not experts_in_ram:
            cp.op_offload = False   # or llama.cpp keeps graphics memory free for copying those unused tables back
        self.ctx = L.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("could not create a context: probably not enough graphics memory")
        self.memory, self.vocab = L.llama_get_memory(self.ctx), L.llama_model_get_vocab(self.model)
        self.takes, self.gives, self.context, self.batch = takes, gives, context, batch
        self.words, self.width, self.blocks = L.llama_vocab_n_tokens(self.vocab), L.llama_model_n_embd(self.model), L.llama_model_n_layer(self.model)
        if gives == "rows":
            L.llama_set_embeddings_layer_inp(self.ctx, self.blocks - 1, True)
        self.length = 0
        self._pos, self._one, self._zero = np.zeros(batch, np.int32), np.ones(batch, np.int32), np.zeros(1, np.int32)
        self._seq = (P * batch)(*[self._zero.ctypes.data] * batch)
        self._out = np.zeros(batch, np.int8)

    def close(self):
        self.L.llama_free(self.ctx)
        self.L.llama_model_free(self.model)
        self.ctx = self.model = None

    def rewind(self, position):
        """Forget everything from `position` on."""
        if position < self.length:
            if not self.L.llama_memory_seq_rm(self.memory, 0, position, -1):
                raise RuntimeError("this model cannot take back words (recurrent layers?): run it without guessing")
            self.length = position

    def run(self, x, position, last_only=False):
        """Run tokens or rows from `position` on. The result is a view that the next run overwrites."""
        self.rewind(position)
        n = len(x)
        if position != self.length or not 0 < n <= self.batch:
            raise ValueError(f"cannot run {n} at position {position}: {self.length} are in memory")
        x = np.ascontiguousarray(x, np.int32 if self.takes == "tokens" else np.float32)
        token, rows = (x.ctypes.data, None) if self.takes == "tokens" else (None, x.ctypes.data)
        self._pos[:n] = np.arange(position, position + n)
        self._out[:n] = self.gives == "scores" and not last_only
        self._out[n - 1] = self.gives == "scores"   # no outputs at all: the probe's second half has nothing to do
        result = self.L.llama_decode(self.ctx, _Batch(n, token, rows, self._pos.ctypes.data, self._one.ctypes.data,
                                                      C.cast(self._seq, P), self._out.ctypes.data))
        if result:
            raise RuntimeError(f"llama_decode returned {result}")
        self.length += n
        if self.gives == "rows":
            return self._view(self.L.llama_get_embeddings_layer_inp(self.ctx, self.blocks - 1), (n, self.width))
        return self._view(self.L.llama_get_logits(self.ctx), (1 if last_only else n, self.words))

    @staticmethod
    def _view(pointer, shape):
        return np.ctypeslib.as_array(C.cast(pointer, C.POINTER(F32)), shape)

    def tokens(self, text):
        raw = text.encode()
        out = np.zeros(len(raw) + 8, np.int32)
        n = self.L.llama_tokenize(self.vocab, raw, len(raw), out.ctypes.data, len(out), False, True)
        return out[:n].tolist()

    def text(self, tokens):
        ids, out = np.array(tokens, np.int32), C.create_string_buffer(len(tokens) * 64 + 64)
        n = self.L.llama_detokenize(self.vocab, ids.ctypes.data, len(ids), out, len(out), False, True)
        return out.raw[:max(n, 0)].decode(errors="replace")

    def ends(self, token):
        return self.L.llama_vocab_is_eog(self.vocab, int(token))
