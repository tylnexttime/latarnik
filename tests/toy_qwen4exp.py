"""A toy model of the architecture qwen4exp with random weights, small enough to run on any processor in a moment.

Four streams, every 4th block with full (sparse) attention, the others linear, experts, and one block that looks up words.
Write one by hand:  python tests/toy_qwen4exp.py toy.gguf [blocks]
"""
import os
import struct
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latarnik.gguf import _encode

ARCH, WIDTH, STREAMS, LOW = "qwen4exp", 64, 4, 8
HEADS, HEADS_KV, HEAD = 4, 2, 16                # full attention
STATE, KEYS, VALUES, CONV = 8, 4, 8, 4          # linear attention
EXPERTS, USED, HIDDEN = 4, 2, 48
GRAM, PER_GRAM, ROWS, KERNEL = 3, 2, 37, 3      # the table of word groups
INTERVAL, POOL, TOP = 4, 4, 16                  # the sparse attention keeps 16 of the earlier words, so texts must be longer
TABLE = WIDTH // ((GRAM - 1) * PER_GRAM)

WORDS = [b"<unk>", b"<s>", b"</s>"] + [b"<0x%02X>" % i for i in range(256)] + ["\u2581".encode()] + [b"[PAD%d]" % i for i in range(4)]
U32, I32, F32, STRING, ARRAY, U64, U16 = 4, 5, 6, 8, 9, 10, 2


def settings(blocks, ple, mtp=False):
    """[(key, kind, value)], as llama.cpp's own converter writes them."""
    linear = [(i + 1) % INTERVAL != 0 for i in range(blocks)] + [False] * mtp
    a = ARCH + "."
    out = [("general.architecture", STRING, ARCH.encode()), ("general.name", STRING, b"toy"), (a + "block_count", U32, blocks + mtp),
           (a + "context_length", U32, 4096), (a + "embedding_length", U32, WIDTH), (a + "feed_forward_length", U32, HIDDEN),
           (a + "attention.head_count", U32, HEADS), (a + "attention.head_count_kv", U32, HEADS_KV), (a + "attention.key_length", U32, HEAD),
           (a + "attention.value_length", U32, HEAD), (a + "attention.layer_norm_rms_epsilon", F32, 1e-6), (a + "rope.freq_base", F32, 10000.0),
           (a + "rope.dimension_count", U32, HEAD), (a + "rope.dimension_sections", ARRAY, (I32, [3, 3, 2, 0])),
           (a + "expert_count", U32, EXPERTS), (a + "expert_used_count", U32, USED), (a + "expert_feed_forward_length", U32, HIDDEN),
           (a + "expert_shared_feed_forward_length", U32, HIDDEN), (a + "ssm.conv_kernel", U32, CONV), (a + "ssm.inner_size", U32, STATE * VALUES),
           (a + "ssm.state_size", U32, STATE), (a + "ssm.time_step_rank", U32, VALUES), (a + "ssm.group_count", U32, KEYS),
           (a + "full_attention_interval", U32, INTERVAL), (a + "hyper_connection.count", U32, STREAMS), (a + "hyper_connection.low_rank", U32, LOW),
           (a + "attention.indexer.head_count", U32, 2), (a + "attention.indexer.key_length", U32, HEAD), (a + "attention.indexer.top_k", U32, TOP),
           (a + "attention.compress_ratios", ARRAY, (I32, [0 if x else POOL for x in linear]))]
    if ple is not None:
        heads = (GRAM - 1) * PER_GRAM
        out += [(a + "ple.layers", ARRAY, (I32, [ple])), (a + "ple.ngram_size", U32, GRAM), (a + "ple.heads_per_ngram", U32, PER_GRAM),
                (a + "ple.conv_kernel", U32, KERNEL), (a + "ple.eos_token_id", U32, 2), (a + "ple.image_token_id", U32, 260),
                (a + "embedding_length_per_layer_input", U32, TABLE), (a + "ple.layer_multipliers", ARRAY, (U64, [34359738421, 17179869209, 8589934609])),
                (a + "ple.head_offsets", ARRAY, (U64, [ROWS * i for i in range(heads)])), (a + "ple.head_vocab_sizes", ARRAY, (U64, [ROWS - i for i in range(heads)]))]
    if mtp:   # one more block that only guesses ahead; real files with it also list the kinds of all blocks
        out += [(a + "nextn_predict_layers", U32, 1), (a + "attention.recurrent_layers", ARRAY, (7, linear))]
    return out + [("tokenizer.ggml.model", STRING, b"llama"), ("tokenizer.ggml.tokens", ARRAY, (STRING, WORDS)),
                  ("tokenizer.ggml.scores", ARRAY, (F32, [0.0] * len(WORDS))),
                  ("tokenizer.ggml.token_type", ARRAY, (I32, [2, 3, 3] + [6] * 256 + [1] + [5] * 4)),
                  ("tokenizer.ggml.bos_token_id", U32, 1), ("tokenizer.ggml.eos_token_id", U32, 2), ("tokenizer.ggml.add_bos_token", 7, False)]


def tensors(blocks, ple, seed, first=0, mtp=False):
    """[(name, dims, numbers)]. The weights of block i depend on the seed and on i only, so a model with fewer blocks has the same ones."""
    wide, out = STREAMS * WIDTH, []

    def group(number):
        rnd = np.random.default_rng([seed, number])

        def matrix(name, *dims):   # dims[0] numbers go in
            out.append((name, dims, rnd.normal(0, 1.4 / dims[0] ** 0.5, dims[::-1]).astype(np.float32)))

        def near(name, value, *dims):
            out.append((name, dims, (value + rnd.normal(0, 0.2, dims[::-1])).astype(np.float32)))
        return matrix, near

    matrix, near = group(1000)
    out.append(("token_embd.weight", (WIDTH, len(WORDS)), np.random.default_rng([seed, 1001]).normal(0, 1, (len(WORDS), WIDTH)).astype(np.float32)))
    matrix("output.weight", WIDTH, len(WORDS))
    near("output_hc_norm.weight", 1, wide)
    matrix("output_hc_down.weight", wide, LOW)
    matrix("output_hc_up.weight", LOW, wide)
    if ple is not None:
        out.append(("per_layer_token_embd.weight", (TABLE, ROWS * (GRAM - 1) * PER_GRAM),
                    np.random.default_rng([seed, 1002]).normal(0, 1, (ROWS * (GRAM - 1) * PER_GRAM, TABLE)).astype(np.float32)))
    for i in range(first, blocks + mtp):
        matrix, near = group(i)
        b, merged = f"blk.{i - first}.", i % 2 == 0   # the converter writes some pairs as one tensor; older files have them apart
        for half in ("attn", "ffn"):
            near(f"{b}hc_{half}_norm.weight", 1, wide)
            matrix(f"{b}hc_{half}_up.weight", LOW, wide)
            if merged:
                matrix(f"{b}hc_{half}_down_inject.weight", wide, LOW + STREAMS)
            else:
                matrix(f"{b}hc_{half}_down.weight", wide, LOW)
                matrix(f"{b}hc_{half}_inject.weight", wide, STREAMS)
        if i == blocks:
            matrix(b + "nextn.eh_proj.weight", 2 * WIDTH, WIDTH)
            near(b + "nextn.enorm.weight", 1, WIDTH)
            near(b + "nextn.hnorm.weight", 1, wide)
            near(b + "nextn.hc_head_norm.weight", 1, wide)
            matrix(b + "nextn.hc_head_down.weight", wide, LOW)
            matrix(b + "nextn.hc_head_up.weight", LOW, wide)
        if (i + 1) % INTERVAL == 0 or i == blocks:
            matrix(b + "attn_q.weight", WIDTH, 2 * HEAD * HEADS)
            matrix(b + "attn_k.weight", WIDTH, HEAD * HEADS_KV)
            matrix(b + "attn_v.weight", WIDTH, HEAD * HEADS_KV)
            matrix(b + "attn_output.weight", HEAD * HEADS, WIDTH)
            matrix(b + "indexer.q_proj.weight", WIDTH, 2 * HEAD)
            matrix(b + "indexer.k_proj.weight", WIDTH, HEAD)
            for name in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"):
                near(f"{b}{name}.weight", 1, HEAD)
        else:
            qkv, value = 2 * STATE * KEYS + STATE * VALUES, STATE * VALUES
            if merged:
                matrix(b + "attn_qkv_gate.weight", WIDTH, qkv + value)
                matrix(b + "ssm_beta_alpha.weight", WIDTH, 2 * VALUES)
            else:
                matrix(b + "attn_qkv.weight", WIDTH, qkv)
                matrix(b + "attn_gate.weight", WIDTH, value)
                matrix(b + "ssm_beta.weight", WIDTH, VALUES)
                matrix(b + "ssm_alpha.weight", WIDTH, VALUES)
            matrix(b + "ssm_conv1d.weight", CONV, qkv)
            near(b + "ssm_dt.bias", -1, VALUES)
            near(b + "ssm_a", -1, VALUES)
            near(b + "ssm_norm.weight", 1, STATE)
            matrix(b + "ssm_out.weight", value, WIDTH)
        if i == ple:
            matrix(b + "ple_key.weight", WIDTH, wide)
            matrix(b + "ple_value.weight", WIDTH, WIDTH)
            for name in ("key", "query", "conv"):
                near(f"{b}ple_norm_{name}.weight", 1, wide)
            matrix(b + "ple_conv1d.weight", KERNEL, wide)
        matrix(b + "ffn_gate_inp.weight", WIDTH, EXPERTS)
        matrix(b + "ffn_gate_exps.weight", WIDTH, HIDDEN, EXPERTS)
        matrix(b + "ffn_up_exps.weight", WIDTH, HIDDEN, EXPERTS)
        matrix(b + "ffn_down_exps.weight", HIDDEN, WIDTH, EXPERTS)
        matrix(b + "ffn_gate_inp_shexp.weight", WIDTH)
        matrix(b + "ffn_gate_shexp.weight", WIDTH, HIDDEN)
        matrix(b + "ffn_up_shexp.weight", WIDTH, HIDDEN)
        matrix(b + "ffn_down_shexp.weight", HIDDEN, WIDTH)
    return out


def store(path, meta, parts):
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(parts), len(meta)))
        for key, kind, value in meta:
            f.write(_encode(STRING, key.encode()) + struct.pack("<I", kind) + _encode(kind, value))
        at = 0
        for name, dims, numbers in parts:
            f.write(_encode(STRING, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, 0, at))
            at += -(-numbers.nbytes // 32) * 32
        f.write(b"\0" * (-f.tell() % 32))
        for _, _, numbers in parts:
            f.write(numbers.tobytes() + b"\0" * (-numbers.nbytes % 32))


def write(path, blocks=10, ple=1, seed=1, files=1, first=0, mtp=False, extra=()):
    """`files`: in so many files, like llama-gguf-split does it. `first`: leave out the blocks before this one.
    `mtp`: one more block that only guesses ahead. `extra`: more settings, or other values."""
    meta, parts = settings(blocks - first, ple, mtp), tensors(blocks, ple, seed, first, mtp)
    meta = [m for m in meta if m[0] not in {e[0] for e in extra}] + list(extra)
    if files == 1:
        return store(path, meta, parts)
    for i in range(files):
        split = [("split.no", U16, i), ("split.count", U16, files), ("split.tensors.count", I32, len(parts))]
        store(f"{path[:-5]}-{i + 1:05}-of-{files:05}.gguf", (meta if i == 0 else []) + split, parts[len(parts) * i // files:len(parts) * (i + 1) // files])


if __name__ == "__main__":
    write(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
