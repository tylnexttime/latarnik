"""Are the parts right? Compare them with what one machine wrote with the whole model.

A reference is a fixed prompt, the words that came after it, and for every place the ten best words with their scores (as logarithms of
their probabilities, which is what llama-server gives). The parts are then fed with exactly this text. Equal words alone prove little:
on a toy model two real faults left 223 to 228 of 230 words as they were. So we compare scores, and run a control that must be much worse.

Two kinds of reference, and both are needed. Latarnik's own run of the whole model, compared on the SAME machine with the same batches,
must give a difference of exactly 0: that shows that the cut is right. llama-server is an independent witness, and another machine is what we
want in the end, but there the rounding can differ too: a card computes a word in a batch of 31 a little differently from the same word alone.
A fault may also begin late. Our own reference therefore has the scores after every batch of the prompt too: the model picks the 512 best
earlier rows, and up to 512 words these are simply all of them. Only a prompt of more than 600 words shows whether the right ones are picked.
So start the server with `-b 31 -ub 31 --ctx-checkpoints 0`: for its checkpoints it would cut the end of the prompt into other batches. On our toy
model that alone moved the scores by 0.05 in the middle, more than the control; without checkpoints server and parts agreed to 7e-7.
"""
import json
import urllib.request

import numpy as np

from .part_chain import without_mix

BEST, NEAR, TIMES = 10, 0.2, 10   # how many best words; how close two scores are "nearly equal"; how much worse the control must be


def logs(scores):
    x = scores.astype(np.float64) - scores.max()
    return x - np.log(np.exp(x).sum())


def best(scores):
    x = logs(scores)
    return [[int(i), float(x[i])] for i in np.argsort(-x, kind="stable")[:BEST]]


def from_server(url, text, count):
    """Let a running llama-server write. Returns the reference."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through somebody else's computer

    def ask(path, **body):
        request = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with opener.open(request, timeout=3600) as answer:
            return json.load(answer)
    prompt = ask("/tokenize", content=text, add_special=False, parse_special=True)["tokens"]
    got = ask("/completion", prompt=prompt, n_predict=count, temperature=0, samplers=["temperature"], n_probs=BEST, cache_prompt=False, return_tokens=True)
    words, places = got["tokens"], got["completion_probabilities"]
    # The server gives no scores for a word that ends in the middle of a character. From there on the two lists do not belong together.
    n = next((i for i, word in enumerate(words) if i == len(places) or places[i]["id"] != word), len(words))
    while n < len(words) and n and words[n - 1] == words[n]:   # with equal neighbours we cannot know which one was left out
        n -= 1
    if n < min(count, 8):
        raise ValueError(f"llama-server gave scores for only {n} words in a row: take another prompt")
    return dict(made_by="llama-server", prompt=prompt, words=words[:n], top=[[[t["id"], t["logprob"]] for t in p["top_logprobs"]] for p in places[:n]],
                timings=got.get("timings"), answer=got["content"])


def feed(reference, batch):
    """The batches of a fixed text: the prompt in large ones, then word by word, as when it was written. The scores of the last
    len(words) batches are those to compare."""
    prompt, words = reference["prompt"], reference["words"]
    return [(prompt[i:i + batch], i) for i in range(0, len(prompt), batch)] + [([word], len(prompt) + i) for i, word in enumerate(words[:-1])]


def same_batches(reference, batch, exact=False):
    """The reference as it is good for batches of this size. The scores after each batch of the prompt belong to the same batches only."""
    if reference.get("batch") == batch:
        return reference
    if exact:
        raise ValueError(f"the reference was made in batches of {reference.get('batch', '?')} words and this is {batch}: then the scores cannot be exactly equal")
    return {**reference, "early": []}


def both(chain, batches):
    """The scores of the chain as it is, and of the control."""
    out = []
    for change in (None, without_mix):
        chain.change = change
        out.append([chain.run(words, at) for words, at in batches])
    chain.change = None
    return out


def one_by_one(openers, batches):
    """The same, but only one part is in memory at a time: each works through the whole text, then the next. openers: functions that load a part."""
    good = bad = [{}] * len(batches)
    for load in openers:
        part = load()
        try:
            was = good
            good = [part.run(1, words, at, came) for (words, at), came in zip(batches, was)]
            bad = [part.run(2, words, at, without_mix(came)) for (words, at), came in zip(batches, bad)] if part.part.first else good
        finally:
            part.close()
    return [x["scores"][0] for x in good], [x["scores"][0] for x in bad]


def judge(reference, good, bad, exact=False, say=print):
    """Say what was found. Returns (is it right?, all numbers). exact: on one machine, with the same batches, not the smallest difference is allowed."""
    tops, rows = reference.get("early", []) + reference["top"], []
    n = len(tops)
    for top, *runs in zip(tops, good[-n:], bad[-n:]):
        word = top[0][0]
        ids, want = [t[0] for t in top], np.array([t[1] for t in top])
        row = dict(word=word, lead=float(want[0] - want[1]))
        for name, scores in zip(("good", "control"), runs):
            x = logs(scores)
            row[name] = dict(best=int(x.argmax()), difference=float(np.abs(x[ids] - want).max()))
        rows.append(row)
    middle, tenth, largest = ({name: float(np.quantile([r[name]["difference"] for r in rows], q)) for name in ("good", "control")} for q in (.5, .9, 1))
    for name, label in (("good", "the parts"), ("control", "control, without the four weights")):
        same = sum(r[name]["best"] == r["word"] for r in rows)
        say(f"{label}: same best word at {same} of {n} places; difference of the {BEST} best scores: middle {middle[name]:.4g}, worst tenth from {tenth[name]:.4g}, largest {largest[name]:.4g}")
    missed = [(i, r) for i, r in enumerate(rows) if r["good"]["best"] != r["word"]]
    for i, r in missed:
        say(f"  place {i}: {r['good']['best']} instead of {r['word']}, which led by {r['lead']:.3f}" + (" (nearly equal)" if r["lead"] < NEAR else " (NOT nearly equal)"))
    if not middle["control"] > 0:
        say("The control changed nothing, so this test proves nothing. Is there a cut at all?")
        return False, rows
    nearer = sum(r["good"]["difference"] < r["control"]["difference"] for r in rows)
    say(f"the parts are nearer to the reference than the control at {nearer} of {n} places")
    if largest["good"] > (0 if exact else 1e-5):
        first = next(i for i, r in enumerate(rows) if r["good"]["difference"])
        say(f"the first difference is at place {first} of {n}" + (f": in the prompt, which has {len(reference['prompt'])} words" if first < n - len(reference["words"]) else ""))
    if exact:
        right = largest["good"] == 0
        say("RIGHT: exactly the scores of the reference" if right else
            "WRONG: on one machine, with the same settings, the difference must be 0. Were reference and parts made with the same --expert-cache, --batch and engine?\n"
            "If so, the cut is wrong: do not go on to two machines.")
        return right, rows
    # the worst tenth too: a fault that begins late leaves the middle as it was
    right = all(x["good"] * TIMES <= x["control"] for x in (middle, tenth)) and all(r["lead"] < NEAR for _, r in missed)
    if right:
        say("RIGHT" + (": exactly the scores of the reference" if largest["good"] < 1e-5 else ""))   # a server rounds them for its answer
    else:
        say(f"NOT SHOWN TO BE RIGHT (wanted: the control at least {TIMES} times worse in the middle and in the worst tenth, and another word only where two were nearly equal).\n"
            "Either a part is wrong, or the reference was computed in another way: another card or other batches (llama-server without --ctx-checkpoints 0?) can move the scores as much.\n"
            "To find out, on ONE machine: `latarnik reference --engine ...` and then `latarnik compare --one-by-one --exact ...` with the same settings.")
    return right, rows
