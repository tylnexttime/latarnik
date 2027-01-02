"""The side door: what has to pass between two stages, and where it goes out and in.

llama.cpp can call us after every step of its computation (`cb_eval`, a public setting). There we may read the result of a step,
or write over it. So a stage of a model that hands on more than one row per word needs no patched library: it runs the WORDS as
if it were a whole model, and at the door we put in what really came out of the block before.

For every architecture one function says which steps these are. It was found by reading the source of llama.cpp b13880; another
release may use other names, and then the engine says that a step never came by.
"""
from typing import NamedTuple

import numpy as np


BUILD = "ggml 1.4.0 2836c22f3"   # what the official library of llama.cpp b13880 says about itself


def same_build(a, b):
    """Two such names. Another system may have cut the last word at another place."""
    (a, x), (b, y) = a.rsplit(" ", 1), b.rsplit(" ", 1)
    return a == b and (x.startswith(y) or y.startswith(x))


class Thing(NamedTuple):
    """Something that passes from stage to stage, for every word."""
    width: int                  # numbers per word
    kind: type = np.float32
    fixed: bool = True          # False: at the beginning of a text there may be fewer


class Doors(NamedTuple):
    things: dict                # name: Thing, in the order in which they travel
    gives: dict                 # name of a thing: (step, which time a step of this name comes by: 1 is the first)
    takes: dict                 # step: function(things that came, steps looked at) -> the numbers to put there
    needs: tuple = ()           # names of the things that must come in
    looks: tuple = ()           # steps that are read because a function in `takes` wants them
    every_word: bool = False    # must all words of a batch ask for scores, or does llama.cpp drop their rows?
    most_context: int = 1 << 30


def qwen4exp(s, first, end):
    """`s`: the settings without the name of the architecture in front. Four rows per word, and nothing else."""
    rows = Thing(s["hyper_connection.count"] * s["embedding_length"])
    last = end < s["block_count"]
    return Doors({"rows": rows}, {"rows": (f"l_last-{end - first - 1}", 1)} if last else {},
                 {"hc_init": lambda came, seen: came["rows"]} if first else {}, ("rows",) if first else (), every_word=True)


def find(arch, settings, first, end):
    """The doors of blocks first..end-1. `settings`: those of the WHOLE model."""
    from .deepseek41 import doors as deepseek41
    known = {"deepseek41": deepseek41, "qwen4exp": qwen4exp}
    if arch not in known:
        raise ValueError(f"nobody has looked for the side doors of {arch} yet")
    return known[arch]({key[len(arch) + 1:]: value for key, value in settings.items() if key.startswith(arch + ".")}, first, end)
