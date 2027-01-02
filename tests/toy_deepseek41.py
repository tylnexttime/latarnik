"""A toy model of the architecture deepseek41 with random weights and the real structure: 40 blocks in the same groups, 43 compress
ratios, two blocks that look up groups of words (Engram), four streams, experts.

Write one by hand:  python tests/toy_deepseek41.py toy.gguf
"""
import os
import struct
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latarnik.gguf import _encode

ARCH, BLOCKS, WIDTH, STREAMS = "deepseek41", 40, 64, 4
HEADS, LOW_Q, GROUPS, LOW_OUT = 4, 8, 2, 16
# size of a head, numbers that turn with the position, heads of the index, their size. With fewer heads many scores of the index would be
# exactly 0, and llama.cpp picks among equals at random.
SMALL = 16, 8, 8, 16
REAL = 512, 64, 32, 128                         # those of the real model: only for some sizes can a card do "flash attention", which is another route
EXPERTS, USED, HIDDEN = 8, 2, 32
KV, INDEXED, LOOKUP = [2, 8, 14, 20], [2, 8, 14, 20, 24, 28, 32, 36], [1, 14]
RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0] * 3
TABLE, PER_GRAM, COLUMNS = 8, 8, 24
PRIMES = [p for p in range(101, 500) if all(p % q for q in range(2, 23))][:2 * COLUMNS]
WORDS = [b"<s>", b"</s>", b"<pad>"] + [b"<0x%02X>" % i for i in range(256)] + ["\u2581".encode()] + [b"[PAD%d]" % i for i in range(4)]
I32, U32, F32, BOOL, STRING, ARRAY, U64, U16 = 5, 4, 6, 7, 8, 9, 10, 2
Q8_0, MXFP4 = 8, 39


def settings(window=128, top=24, candidates=2048, hidden=HIDDEN, heads=SMALL):
    head, turning, index_heads, index = heads
    out = [("general.architecture", STRING, ARCH.encode()), ("general.name", STRING, b"toy")]

    def add(kind, **more):
        out.extend((f"{ARCH}.{key.replace('__', '.')}", kind, value) for key, value in more.items())
    add(U32, block_count=BLOCKS, context_length=65536, embedding_length=WIDTH, expert_count=EXPERTS, expert_used_count=USED, expert_gating_func=4,
        expert_feed_forward_length=hidden, expert_shared_count=1, hash_layer_count=0, embedding_length_per_layer_input=TABLE,
        attention__head_count=HEADS, attention__head_count_kv=1, attention__key_length=head, attention__value_length=head, rope__dimension_count=turning,
        attention__q_lora_rank=LOW_Q, attention__sliding_window=window, attention__output_group_count=GROUPS, attention__output_lora_rank=LOW_OUT,
        attention__indexer__head_count=index_heads, attention__indexer__key_length=index, attention__indexer__top_k=top,
        attention__indexer__candidate_top_k_blocks=candidates, attention__indexer__candidate_block_size=8,
        hyper_connection__count=STREAMS, hyper_connection__sinkhorn_iterations=20, ple__ngram_size=4, ple__heads_per_ngram=PER_GRAM,
        engram__pad_token_id=2, rope__scaling__original_context_length=1024)
    add(F32, rope__scaling__factor=16.0, rope__scaling__yarn_beta_fast=32.0, rope__scaling__yarn_beta_slow=1.0, rope__freq_base=10000.0,
        attention__layer_norm_rms_epsilon=1e-20, expert_weights_scale=1.5, attention__compress_rope_freq_base=160000.0, hyper_connection__epsilon=1e-6)
    add(STRING, rope__scaling__type=b"yarn")
    add(BOOL, expert_weights_norm=True)
    add(I32, attention__indexer__candidate_source_layer=20)
    add(ARRAY, swiglu_clamp_exp=(F32, [10.0] * BLOCKS), swiglu_clamp_shexp=(F32, [10.0] * BLOCKS), attention__compress_ratios=(I32, RATIOS),
        attention__kv_source_layers=(U32, KV), attention__indexer__source_layers=(U32, INDEXED), ple__layers=(U32, LOOKUP),
        ple__layer_multipliers=(U64, [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915, 30921347202721, 82619226485591]),
        ple__head_offsets=(U64, [sum(PRIMES[:i]) for i in range(len(PRIMES))]), ple__head_vocab_sizes=(U64, PRIMES), engram__token_map=(I32, list(range(len(WORDS)))))
    return out + [("tokenizer.ggml.model", STRING, b"llama"), ("tokenizer.ggml.tokens", ARRAY, (STRING, WORDS)),
                  ("tokenizer.ggml.scores", ARRAY, (F32, [0.0] * len(WORDS))), ("tokenizer.ggml.token_type", ARRAY, (I32, [3] * 3 + [6] * 256 + [1] + [5] * 4)),
                  ("tokenizer.ggml.bos_token_id", U32, 0), ("tokenizer.ggml.eos_token_id", U32, 1), ("tokenizer.ggml.add_bos_token", BOOL, False)]


def as_q8(x):
    """Rows of 32 numbers as llama.cpp's Q8_0: one 16-bit scale and 32 whole numbers."""
    x = x.reshape(-1, 32)
    scale = (np.abs(x).max(1, keepdims=True) / 127).astype(np.float16)
    whole = np.round(x / np.maximum(scale.astype(np.float32), 1e-12)).clip(-127, 127).astype(np.int8)
    return np.concatenate([scale.view(np.uint8), whole.view(np.uint8)], 1).tobytes()


def as_mxfp4(x):
    """Rows of 32 numbers as llama.cpp's MXFP4, the type of the real model's experts: one power of two and 32 numbers of 4 bits."""
    x, known = x.reshape(-1, 32), np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    power = np.ceil(np.log2(np.maximum(np.abs(x).max(1, keepdims=True), 1e-9) / 6))
    small = x / 2.0 ** power
    code = np.abs(np.abs(small)[:, :, None] - known).argmin(2) + 8 * (small < 0)
    return np.concatenate([(power + 127).astype(np.uint8), (code[:, :16] | code[:, 16:] << 4).astype(np.uint8)], 1).tobytes()


def opened(kind, data):
    """The same numbers in 32 bits: with them every machine computes (almost) exactly, and that is the truth to compare with."""
    if kind == Q8_0:
        x = np.frombuffer(data, np.uint8).reshape(-1, 34)
        return (x[:, :2].copy().view(np.float16).astype(np.float32) * x[:, 2:].copy().view(np.int8)).astype(np.float32).tobytes()
    x = np.frombuffer(data, np.uint8).reshape(-1, 17)
    code = np.concatenate([x[:, 1:] & 15, x[:, 1:] >> 4], 1)
    known = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    return (known[code] * 2.0 ** (x[:, :1].astype(np.float32) - 127)).astype(np.float32).tobytes()


def tensors(real_types=False, seed=41, hidden=HIDDEN, heads=SMALL):
    """[(name, dims, kind, bytes)]. real_types: those of the real model's tensors, or "opened": the same numbers in 32 bits."""
    rnd, out, (head, _, index_heads, index) = np.random.default_rng(seed), [], heads

    def keep(name, dims, kind, data):
        out.append((name, dims, 0, opened(kind, data)) if real_types == "opened" else (name, dims, kind, data))

    def add(name, *dims, size=None, near_one=False):
        x = rnd.standard_normal(dims[::-1]).astype(np.float32) * np.float32(size or dims[0] ** -0.5)
        x = np.abs(x) + np.float32(.5) if near_one else x
        if real_types and "_exps" in name:
            return keep(name, dims, MXFP4, as_mxfp4(x))
        if real_types and len(dims) > 1 and dims[0] % 32 == 0 and "ffn_gate_inp" not in name:
            return keep(name, dims, Q8_0, as_q8(x))
        out.append((name, dims, 0, x.tobytes()))
    add("output.weight", WIDTH, len(WORDS))
    add("output_norm.weight", WIDTH, near_one=True)
    add("per_layer_token_embd.weight", TABLE, sum(PRIMES), size=1)
    add("token_embd.weight", WIDTH, len(WORDS), size=1)
    for i in range(BLOCKS):
        b = f"blk.{i}."
        for name, n in (("attn_norm", WIDTH), ("attn_q_a_norm", LOW_Q), ("attn_kv_a_norm", head), ("ffn_norm", WIDTH)):
            add(f"{b}{name}.weight", n, near_one=True)
        add(b + "attn_sinks.weight", HEADS, size=1)
        add(b + "attn_q_a.weight", WIDTH, LOW_Q)
        add(b + "attn_q_b.weight", LOW_Q, HEADS * head)
        add(b + "attn_kv.weight", WIDTH, head)
        add(b + "attn_output_a.weight", HEADS * head // GROUPS, LOW_OUT * GROUPS)
        add(b + "attn_output_b.weight", GROUPS * LOW_OUT, WIDTH)
        for half in ("attn", "ffn"):
            add(f"{b}hc_{half}_fn.weight", STREAMS * WIDTH, 24)
            add(f"{b}hc_{half}_base.weight", 24, size=1)
            add(f"{b}hc_{half}_scale.weight", 3, size=1)
        if i in KV:
            add(b + "attn_compressor_kv.weight", WIDTH, head)
            add(b + "attn_compressor_norm.weight", head, near_one=True)
            add(b + "indexer.attn_k.weight", head, index)
            add(b + "indexer.k_norm.weight", index, near_one=True)
            if RATIOS[i] > 1:
                add(b + "attn_compressor_gate.weight", WIDTH, head)
        if i in INDEXED:
            add(b + "indexer.attn_q_b.weight", LOW_Q, index_heads * index)
            add(b + "indexer.proj.weight", WIDTH, index_heads)
        if i in LOOKUP:
            add(b + "engram_kv.weight", COLUMNS * TABLE, WIDTH * 5)
            add(b + "engram_gate.weight", WIDTH, STREAMS, size=1)
        add(b + "ffn_gate_inp.weight", WIDTH, EXPERTS)
        add(b + "exp_probs_b.bias", EXPERTS, size=.1)
        add(b + "exp_probs_b_vl.bias", EXPERTS, size=1)   # the router for pictures: whoever feeds rows instead of words gets this one
        for name, here, there in (("gate", WIDTH, hidden), ("down", hidden, WIDTH), ("up", WIDTH, hidden)):
            add(f"{b}ffn_{name}_exps.weight", here, there, EXPERTS)
            add(f"{b}ffn_{name}_shexp.weight", here, there)
    return out


def store(path, meta, parts):
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(parts), len(meta)))
        for key, kind, value in meta:
            f.write(_encode(STRING, key.encode()) + struct.pack("<I", kind) + _encode(kind, value))
        at = 0
        for name, dims, kind, data in parts:
            f.write(_encode(STRING, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, at))
            at += -(-len(data) // 32) * 32
        f.write(b"\0" * (-f.tell() % 32))
        for *_, data in parts:
            f.write(data + b"\0" * (-len(data) % 32))


def write(path, files=1, real_types=False, hidden=HIDDEN, heads=SMALL, **more):
    """`files`: like the download: the first file holds the settings only, the second the output table, the third the lookup table."""
    meta, parts = settings(hidden=hidden, heads=heads, **more), tensors(real_types, hidden=hidden, heads=heads)
    if files == 1:
        return store(path, meta, parts)
    rest, n = parts[3:], files - 3
    groups = [[], parts[:2], parts[2:3]] + [rest[len(rest) * i // n:len(rest) * (i + 1) // n] for i in range(n)]
    for i, group in enumerate(groups):
        split = [("split.no", U16, i), ("split.tensors.count", I32, len(parts)), ("split.count", U16, files)]
        store(f"{path[:-5]}-{i + 1:05}-of-{files:05}.gguf", (meta if i == 0 else []) + split, group)


if __name__ == "__main__":
    write(sys.argv[1], real_types="--real-types" in sys.argv)
