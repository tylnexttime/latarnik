"""What is special about DeepSeek-V4.1, read in llama.cpp b13880 (src/models/deepseek41.cpp) and tried on a toy model.

- Four streams of rows pass from block to block, and with them four weights per word (`mix`): how the next block's first half
  adds the streams up is decided in the last half of the block before.
- Blocks use a memory of compressed earlier words that only a few blocks write (the sources: 2, 8, 14, 20). A stage that begins
  between two sources gets a stand-in: its first block also plays the source. It needs the source's small tensors, and for every
  word the source's compressed row (`latent`) and, unless the block has an index of its own, which rows were picked (`picks`).
- Two blocks look up groups of words in a large table (Engram). Every stage is given the word numbers, so they can do it anywhere.
"""
import numpy as np

from .doors import Doors, Thing

ARCH = "deepseek41"
SOURCE = ("attn_compressor_kv.weight", "attn_compressor_norm.weight", "attn_compressor_gate.weight", "indexer.attn_k.weight", "indexer.k_norm.weight")
INDEX = ("indexer.attn_q_b.weight", "indexer.proj.weight")
TABLE = "per_layer_token_embd.weight"
EXPERTS = r"blk\.\d+\.ffn_(up|down|gate)_exps"


def _sources(s):
    return s["attention.kv_source_layers"][1], s["attention.indexer.source_layers"][1], s["attention.compress_ratios"][1]


def _stands_in(s, block):
    """Does a stage that begins with this block need a stand-in?"""
    writers, _, ratios = _sources(s)
    return block < s["block_count"] and ratios[block] != 0 and block not in writers


def problem(s, first, end):
    """Why blocks first..end-1 cannot be a stage, or None."""
    if not 0 <= first < end <= s["block_count"]:
        return f"there are only blocks 0 to {s['block_count'] - 1}"
    for cut in (first, end):
        if _stands_in(s, cut) and _sources(s)[2][cut] != 1:
            return f"a cut before block {cut} is not possible: its memory holds one row for two words"   # they would depend on the batches
    return None


def shared(s):
    """The small tensors that a stand-in may need, by their names in the whole model."""
    writers, index, ratios = _sources(s)
    return [f"blk.{i}.{name}" for i in writers if ratios[i] == 1 for name in SOURCE] + [f"blk.{i}.{name}" for i in index if ratios[i] == 1 for name in INDEX]


def cut_settings(meta, kinds, first, end):
    """The settings of blocks first..end-1, counted from 0 again: (settings, their types, {tensor of the whole model: its copy in the stand-in})."""
    a = ARCH + "."
    meta, s = dict(meta), {key[len(a):]: value for key, value in meta.items() if key.startswith(a)}
    writers, index, _ = _sources(s)
    inside = lambda blocks: [i - first for i in blocks if first <= i < end]
    copies = {}
    if first and _stands_in(s, first):
        source, by = max(i for i in writers if i < first), max(i for i in index if i <= first)
        copies = {f"blk.{source}.{name}": f"blk.0.{name}" for name in SOURCE}
        if by != first:
            copies.update({f"blk.{by}.{name}": f"blk.0.{name}" for name in INDEX})
        writers, index = [first] + writers, sorted({first, *index})

    def put(key, items):
        meta[a + key] = meta[a + key][0], items
    meta[a + "block_count"] = end - first
    for key in ("swiglu_clamp_exp", "swiglu_clamp_shexp", "attention.compress_ratios"):   # the last one is longer than the model has blocks
        put(key, s[key][1][first:end])
    put("attention.kv_source_layers", sorted(inside(writers)))
    put("attention.indexer.source_layers", inside(index))
    key = "attention.indexer.candidate_"
    if first <= s[key + "source_layer"] < end:
        meta[a + key + "source_layer"] = s[key + "source_layer"] - first
    else:
        for name in ("source_layer", "top_k_blocks", "block_size"):
            del meta[a + key + name]
    mine = [n for n, block in enumerate(s["ple.layers"][1]) if first <= block < end]
    if mine:
        gram, columns = s["ple.ngram_size"], (s["ple.ngram_size"] - 1) * s["ple.heads_per_ngram"]
        put("ple.layers", inside(s["ple.layers"][1]))
        for key, n in (("ple.layer_multipliers", gram), ("ple.head_offsets", columns), ("ple.head_vocab_sizes", columns)):
            put(key, [x for i in mine for x in s[key][1][i * n:i * n + n]])
    else:
        meta = {k: v for k, v in meta.items() if not k.startswith((a + "ple.", a + "engram.", a + "embedding_length_per_layer_input"))}
    return meta, {key: kinds[key] for key in meta}, copies


def looks_up(s, first, end):
    return any(first <= block < end for block in s["ple.layers"][1])


def table_rows(s):
    """(numbers per row, rows) of the lookup table that these settings expect."""
    return s["embedding_length_per_layer_input"], s["ple.head_offsets"][1][-1] + s["ple.head_vocab_sizes"][1][-1]


def _mixed(rows, mix, streams):
    """The four streams, added up with their weights. In one rounding per step, as llama.cpp does it: then the result is the same to the last bit."""
    rows, out = rows.reshape(len(mix), streams, -1), 0
    for i in range(streams):
        out = np.float32(out + rows[:, i].astype(np.float64) * mix[:, i:i + 1].astype(np.float64))
    return out


def doors(s, first, end):
    writers, index, _ = _sources(s)
    streams, width = s["hyper_connection.count"], s["embedding_length"]
    things = {"rows": Thing(streams * width), "mix": Thing(streams), "latent": Thing(s["attention.key_length"]),
              "picks": Thing(s["attention.indexer.top_k"], np.int32, False)}
    gives, takes, needs, looks = {}, {}, (), ()
    if end < s["block_count"]:
        last = end - first - 1
        gives = {"rows": (f"l_out-{last}", 1), "mix": (f"hc_pre-{last}", 2)}   # the first hc_pre belongs to the attention, and would be wrong
        if _stands_in(s, end):   # if the source is in an earlier stage, our own stand-in has it
            gives["latent"] = f"comp_latent-{max(max(i for i in writers if i < end) - first, 0)}", 1
            if end not in index:
                gives["picks"] = f"idx_top_k-{max(max(i for i in index if i < end) - first, 0)}", 1
    if first:
        needs = "rows", "mix"
        looks = ("engram_out-0",) if first in s["ple.layers"][1] else ()   # such a block changes the streams before it adds them up
        takes = {"hc_init": lambda came, seen: came["rows"],
                 "hc_attn_pre-0": lambda came, seen: _mixed(seen["engram_out-0"] if looks else came["rows"], came["mix"], streams)}
        if _stands_in(s, first):
            needs += "latent",
            takes["comp_latent-0"] = lambda came, seen: came["latent"]
            if first not in index:
                needs += "picks",
                takes["idx_top_k-0"] = lambda came, seen: came["picks"]
    # Beyond this many words block 20 leaves some of them out for the blocks after it, and a stage behind it would not know which.
    most = s["attention.indexer.candidate_top_k_blocks"] * s["attention.indexer.candidate_block_size"]
    return Doors(things, gives, takes, needs, looks, most_context=most)
