"""A toy of the draft model DSpark with random weights and the real structure: three blocks with experts and four streams, one window,
a head that looks at the word before, and one that says how sure it is. It fits the toy of toy_deepseek41.py and borrows its tables.

Write one by hand:  python tests/toy_dspark.py toy-draft.gguf
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toy_deepseek41 import (ARRAY, BOOL, EXPERTS, F32, GROUPS, HEADS, HIDDEN, I32, LOW_OUT, LOW_Q, SMALL, STREAMS, STRING, U32, USED, WIDTH, WORDS, settings, store)

ARCH, BLOCKS, TOGETHER, RANK, MASK = "dflash", 3, 5, 16, 260
INPUTS_OF = 37, 38, 39                          # blocks of the big model


def own_settings(heads):
    head, turning = heads[:2]
    out = [("general.architecture", STRING, ARCH.encode()), ("general.name", STRING, b"toy draft")]

    def add(kind, **more):
        out.extend((f"{ARCH}.{key.replace('__', '.')}", kind, value) for key, value in more.items())
    add(U32, block_count=BLOCKS, context_length=65536, embedding_length=WIDTH, feed_forward_length=HIDDEN, block_size=TOGETHER,
        attention__head_count=HEADS, attention__head_count_kv=1, attention__key_length=head, attention__value_length=head, rope__dimension_count=turning,
        attention__q_lora_rank=LOW_Q, attention__sliding_window=128, attention__output_group_count=GROUPS, attention__output_lora_rank=LOW_OUT,
        expert_count=EXPERTS, expert_used_count=USED, expert_feed_forward_length=HIDDEN, expert_shared_count=1, expert_gating_func=4,
        hyper_connection__count=STREAMS, hyper_connection__sinkhorn_iterations=20)
    add(F32, rope__freq_base=10000.0, attention__layer_norm_rms_epsilon=1e-20, expert_weights_scale=1.5, hyper_connection__epsilon=1e-6)
    add(BOOL, expert_weights_norm=True, hyper_connection__single_pass=True, sample_from_anchor=True, has_confidence_head=True)
    add(ARRAY, target_layers=(I32, list(INPUTS_OF)), swiglu_clamp_exp=(F32, [10.0] * BLOCKS), swiglu_clamp_shexp=(F32, [10.0] * BLOCKS),
        attention__compress_ratios=(I32, [0] * BLOCKS))
    return out + [x for x in settings() if x[0].startswith("tokenizer.")] + [("tokenizer.ggml.mask_token_id", U32, MASK)]


def tensors(heads, seed=5):
    rnd, out, head = np.random.default_rng(seed), [], heads[0]

    def add(name, *dims, size=None, near_one=False):
        x = rnd.standard_normal(dims[::-1]).astype(np.float32) * np.float32(size or dims[0] ** -0.5)
        out.append((name, dims, 0, (np.abs(x) + np.float32(.5) if near_one else x).tobytes()))
    add("fc.weight", len(INPUTS_OF) * WIDTH, WIDTH)
    add("enc.output_norm.weight", WIDTH, near_one=True)
    add("output_norm.weight", WIDTH, near_one=True)
    add("markov_w1.weight", RANK, len(WORDS), size=1)
    add("markov_w2.weight", RANK, len(WORDS))
    add("conf_proj.weight", WIDTH + RANK, 1)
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
        add(b + "ffn_gate_inp.weight", WIDTH, EXPERTS)
        add(b + "exp_probs_b.bias", EXPERTS, size=.1)
        for name, here, there in (("gate", WIDTH, HIDDEN), ("down", HIDDEN, WIDTH), ("up", WIDTH, HIDDEN)):
            add(f"{b}ffn_{name}_exps.weight", here, there, EXPERTS)
            add(f"{b}ffn_{name}_shexp.weight", here, there)
    return out


def write(path, heads=SMALL):
    store(path, own_settings(heads), tensors(heads))


if __name__ == "__main__":
    write(sys.argv[1])
