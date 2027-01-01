# How Latarnik works

The times and memory sizes on this page are from our notes of the day; most of them are not in `results/`.

## Where the time goes

Per token, a model cut into stages costs the computing of every stage plus one trip through the network. On our cable a
trip takes 0.5 ms for a small message and 1.2 to 1.5 ms with the rows of a real model. The computing takes 15 to 40 ms. So
the network is 4 to 7% of the time. What matters more is that in a plain split **only one machine works at a time**.

| Per token, Nanbeige 33B, cut at 49 of 52 | |
|---|---|
| 49 blocks and the probe on the RTX 4090 Laptop | about 30 ms |
| 3 blocks and the output on the 8 GB laptop | about 8 ms |
| network | about 1.5 ms |

## The cut

`latarnik/gguf.py` writes new GGUF files with some of the blocks, numbered from 0 again. Settings that are given block by
block are cut in the same way. Three extra keys (`latarnik.first`, `latarnik.end`, `latarnik.total`) and a fingerprint of
the original file (its settings, its tensors' names and shapes, and the first bytes of each) let the coordinator refuse
parts that do not belong together.

llama.cpp's public interface can show what goes *into* a block (`llama_get_embeddings_layer_inp`), not what comes out of
the last one. So every stage except the last carries one more block, the **probe**, only to read its input. Its second half
(the feed-forward part, or the experts) has nothing to compute and stays in RAM, and so does the output table, which only
the last stage needs. For three blocks of the 33B that took the graphics memory of a far stage from 2,130 to 858 MiB.

The next stage takes these rows through the ordinary embedding input. Rows travel as 32-bit floats, exactly as the library
gives them. On one machine, parts and whole gave identical scores (largest difference 0.0 over 48 tokens, in two and in
three parts).

## The wire

One TCP connection per far stage, opened by the coordinator, so the machine in front of you needs no open port. Each
message has a 16-byte header: operation, a note, epoch, position, count. Operations are numbers that both sides know.
With three or more stages the coordinator passes the rows on from one stage to the next. That costs one more trip per
stage, and keeps the far machines from having to reach each other.

## Guessing ahead

The coordinator keeps one list of words. The first `known` of them are the truth, the rest are guesses.

- While the far stages are busy, it adds guesses and sends each at once.
- A stage takes everything that waits for it, up to 512 tokens, as one batch. So batches grow when a stage is slow and
  shrink when it is fast, without any setting.
- When rows come back, the last stage scores all of them in one go. Every score that confirms the next guess moves `known`
  forward. At the first wrong guess the model's own word takes its place, and the **epoch** rises by one.
- Work of an older epoch is thrown away wherever it is found: in a stage's queue, on the way, or on arrival. A batch that
  is already being computed cannot be stopped.

**Copying** looks for the last 4 to 8 words earlier in the text and sends up to 24 following words in one burst. It is
free, and very good at code. **The small model** is asked only when there is nothing to copy. It may run `--ahead` words
ahead and stops as soon as its two best words are closer than `--sure`. Without that rule a slow guesser made stories 12%
slower.

## Sharing the work

Equal shares are wrong almost always. Count what each machine must do for one word: its blocks, a part of the probe on
every stage but the last, the output matrix on the last one, and the guesser. Then move blocks until the times are close, or until the fast card is full. Two lessons we paid
for:

- We once gave the faster laptop 23 of 36 blocks because it was faster, and forgot that it also ran the guesser. The even
  split was better.
- Going a little over the graphics memory does not cost a little. On one 26B model, moving the experts of two blocks back
  onto the card took it from 47 to 9 tokens per second, because the system began to swap graphics memory.

## Why guesses are safe, and one caution

Every word that is written is the last stage's own best word. But it is its best word *in the batch that was computed*.
Rounding differs a little between batch shapes, so two words with nearly equal scores can change places. In our tests on
the 4B model the texts parted at places where the two best scores were 0.001 to 0.012 apart; typical distances were 1.75 to
13.8. On the 33B, 7 of 21 guessing runs (15.9 GB, two machines) and 10 of 21 (20.8 GB, three machines) parted from plain writing
somewhere. In both tests the same settings gave different texts from run to run on four of seven tasks, because batches depend on
when things arrive. We have not measured the distances
there.
