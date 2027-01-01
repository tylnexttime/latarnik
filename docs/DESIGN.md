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
A far stage writes no words either, so llama.cpp need not keep memory free for a batch of scores (`n_outputs_max`). On the
processor that took the working memory of a stage of the 4B model from 323 to 64 MiB. We have not measured it on a graphics card.

A model in several files is read as if it were one, and every stage is written as one file.

The next stage takes these rows through the ordinary embedding input. Rows travel as 32-bit floats, exactly as the library
gives them. On one machine, parts and whole gave identical scores (largest difference 0.0 over 48 tokens, in two and in
three parts).

### Several streams: qwen4exp

We read this in the source of llama.cpp b13880, and use that release only. Four things are different here.

**Four rows per word.** Every block passes on four streams, and the probe would show only their mean. But llama.cpp keeps what
comes out of the last block, all streams of it, for models that guess ahead (`llama_set_embeddings_nextn`, not masked: then it
gives the rows of every word, in the order of the batch, whether or not a word asks for scores). So these stages have no probe.
A row on the wire is four times as wide: 41 KB per word for Qwen3.8-Flash-Next, 33 KB for the 35B.

**The way in needs a patch** ([patches/qwen4exp-stage-input-b13880.patch](../patches/qwen4exp-stage-input-b13880.patch), 27 lines, written by a colleague; only the
machines after the first need a library with it, and only `llama.dll` or `libllama.so` changes). For a row llama.cpp expects one stream, and copies it into all four. A patched library takes all
of them if the file asks for it, so `slice` writes `hyper_connection.stage_input = true` into every stage but the first. The
library then says so: `llama_model_n_embd_inp` is the full width. The official library does not know the setting and answers with
the width of one stream, and then Latarnik refuses. The first stage takes words and runs on the official library.

**Positions.** These models have four position numbers per word (M-RoPE). For words, llama.cpp makes them from one: `p, p, p, 0`
(`src/llama-batch.cpp`, lines 241 to 259). For rows it takes what we give: first the first number of every row, then the second
of every row, and so on (lines 1760 to 1770). So we give exactly these. (llama.cpp's own helper for sound writes `p` in the
fourth place too. That makes no difference in these models, whose fourth section is empty.) If a file has another
`rope.section_order`, llama.cpp changes the order of the positions for rows and not for words (`src/llama-graph.cpp`, lines 271 to
297). No numbers of ours could repair that, so such a file is refused. We know of none for this architecture.

**Blocks are not alike.** Every fourth has full attention, the others a running state, and llama.cpp counts that from the block's
number. A stage counts from 0 again, so `slice` writes the kinds down as a list (`attention.recurrent_layers`), and a cut need
not be at a multiple of four. But a stage needs at least one block of each kind: llama.cpp ends the whole program if one of its
two memories is unused. One early block also looks up groups of words in a large table. It needs the words themselves, which only
the first stage gets, so that block and its table must be there. The other stages get neither the table nor its settings. A block
that only guesses ahead (MTP) is left out. And llama.cpp reads the number of heads, the number of experts used and their width from
block 0 and uses them for all blocks. If a file lists them block by block with different values, a stage would take those of its own
first block, so that is refused too.

`output.weight` is only in the last stage. `token_embd.weight` is in every stage because the loader insists, and so is the
small final mixer. In the stages before the last, both word tables stay in RAM, as for other models. The last stage gets memory for
the scores of one word at a time, because without guessing it never needs more. For a whole batch that would be 485 MiB in the 35B.

*Memory.* Nothing is new here. llama.cpp maps the file, so what stays in RAM (`--experts-in-ram`, the word tables) is read from
disk when it is first needed (the experts once at the start, as many as there is room for: `warm.py`), and the system may drop it
again when RAM is short. A stage larger than the RAM therefore runs, but experts that were dropped come from the disk once more, and
that is slow. With an expert cache, b13880 pins experts in RAM while it loads, from the front of the file and up to half of the RAM
minus 4 GiB, and the system cannot drop those. If the others are more than 1.2 times the RAM that is then available, it reads them
past the system's cache of files each time, and the warm-up does not help them. The large word table is mapped too, and only the rows
that the text needs are read. b13880 also has a RAM tier of its own between the expert cache and the file (`moe_cache_host_size`); the
commands of this version leave it off. In the 68 GB runs ([RESULTS.md](RESULTS.md), section 5) the second laptop used it, with
9,000 MiB, and without it a short test was 6 to 9% slower.

*No way back.* A running state cannot be rewound to any earlier word. Between texts everything is forgotten, and that works. But no
wrong guess can be taken back, so there is no guessing and no copying. (b13880 can keep what it needs for a few steps back,
`n_rs_seq`. We have not tried it.)

*What is shown on a processor* with b13880, the official library if nothing else is said, one word or up to 200 at a time, every
difference 0.0:

- The rows that a first stage gives are those that the whole model has at that place. We looked into the whole model while it
  computed (llama.cpp calls a function of ours after any step we name), and compared with a model made with fewer blocks too. Toy
  model, every cut from 4 to 11 of 12 blocks.
- Two and three stages give the scores of the whole toy model, for nine cuts, also over real connections. With the official library
  the test has to put the rows into the running library by the same function. With a patched one the same tests pass without that.
- Blocks 6 to 11 of the real 35B, as one stage and cut at 10, the later part filled in the same way: the same rows for 48 words of a sentence.

*What is shown on a graphics card*: the real 68 GB Qwen3.8-Flash-Next with its real word table, cut at 32, the later part with the
patched library. Both parts on one card against the whole model: the same best word at 1,419 of 1,419 places, every score identical on
six of seven texts, and a largest difference of 0.54 on the seventh ([RESULTS.md](RESULTS.md), section 5).

*What is not shown*: the whole 35B in parts, a real model in more than two stages, or texts long enough for the real sparse
attention to leave words out (more than 2,048). `latarnik verify WHOLE PART1 PART2` with the patched library is the test to run
first. On a real model its short text says nothing about that last point: give it a text of more than 2,100 tokens with
`--prompt-file TEXT --context 4096`. (The toy keeps only 16 words, so its tests do cover this.)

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

**A guesser on a machine of its own** works without being asked. The coordinator tells it every new truth in one small message,
and it keeps guessing beyond that truth until it is `--ahead` words ahead or not sure. Each version of the text has a number, and
guesses for an older version are dropped on arrival. When the truth turns out to be what it had guessed anyway, it sends the rest
of its guesses again under the new number instead of thinking twice. So the coordinator never waits for a guess, and its graphics
card only checks. When a text begins, the guesser forgets the last one: our first version did not, and "wrote" 430 tokens per
second when it was asked the same question twice.

## Sharing the work

Equal shares are wrong almost always. Count what each machine must do for one word: its blocks, a part of the probe on
every stage but the last, the output matrix on the last one, and the guesser. Then move blocks until the times are close, or until the fast card is full. Two lessons we paid
for:

- We once gave the faster laptop 23 of 36 blocks because it was faster, and forgot that it also ran the guesser. The even
  split was better.
- Going a little over the graphics memory does not cost a little. On one 26B model, moving the experts of two blocks back
  onto the card took it from 47 to 9 tokens per second, because the system began to swap graphics memory.

## Planning the cut

[PLANNING.md](PLANNING.md) is the guide. This is how it works inside.

- **`gguf.py`, the numbers.** `sizes` reads from the header what every block weighs, what it needs as a probe, and how much memory it
  takes per word of context. For `qwen4exp` only every fourth block takes any, and there is no probe; a test compares the sum with
  what llama.cpp says that it takes. `stage_problem` is the one place that knows which stages cannot stand alone. `slice` asks it
  about a file, and `plan` about these numbers.
- **`gguf.py`, the pattern.** The whole header, and the first rows of every *kind* of tensor: same name without the block's number,
  same shape, type and size. All tensors of one kind point to the same place. `latarnik.sizes` holds the true sizes, and the
  fingerprint begins with `pattern-`. `cut` repeats the rows until a stage has its full size. The stored rows end without padding:
  otherwise every repetition would shift the next rows by a few bytes, and a quantised row whose scale is read from the wrong place
  can hold any number, infinite ones included.
- **`measure.py`, the walk.** The smallest stage, about a quarter of the largest, and the largest that should fit. A stage is
  healthy if it takes at most 1.3 times what the smaller ones promise and 200 MiB are still free. If not, 10% fewer blocks, four
  tries at most, and from then on the card's free memory is what it has really held, plus the margin. With experts there are two more,
  and the first of them needs clearly less of the card, so that the second can be compared with it: four more blocks' experts in RAM
  or, if the RAM is full, two blocks fewer. Timing copies the chain: one
  word at a time, with the copy of the rows or the choice of the word included. Only the second half of the readings counts. A model
  that cannot take back words reads its text once more before it starts over, and that is not counted.
- **`plan.py`, the choice.** Memory is counted in bytes from the file, plus the largest extra that was measured. Time is a line
  through the healthy points (least squares on relative misses, never below zero). Then every subset of machines and every cut is
  tried, as numpy columns: one row per plan, one column per machine. A test compares that with a slow search that tries one cut after
  the other. It knows no engine and no network.
- **`keeper.py`, the check.** A stage has always sent its computing time with its rows, in the header's note. The keeper adds it up
  per stage. What is left of the time per word is the network and the rest, so the reported times may not be more than the whole.
- **What `load` knows.** `stage`, `run`, `bench` and `measure` load with the same function, so a trial stage takes the memory of the
  real one, with room for the same number of scores. Its warning before a stage that is too large counts that room and 60 MiB for other
  buffers. On an 8 GB laptop card the last block and the last six blocks of the 33B took 66 and 70 MiB besides the 326 MiB for scores.
- **`bench --plan` with a far guesser.** The plan is for plain writing, so only that is compared. If that guesser helps, `bench`
  proposes no other cut, because it could only look for one that is faster without guesses.
- **Planning is not on the wire.** A far machine is measured by the person in front of it. There is no message that starts a
  measurement, and none that names a file.

Three things that we found while building it: a plan may not need even 1% more memory than a card has really held, or one of 1,800
made-up clusters goes over its limit; the same source file has other bytes on Windows, so the hash that compares versions ignores
line ends; and a model stays in graphics memory when only its context fails, unless somebody frees it.

## Why guesses are safe, and one caution

Every word that is written is the last stage's own best word. But it is its best word *in the batch that was computed*.
Rounding differs a little between batch shapes, so two words with nearly equal scores can change places. In our tests on
the 4B model the texts parted at places where the two best scores were 0.001 to 0.012 apart; typical distances were 1.75 to
13.8. On the 33B, 7 of 21 guessing runs (15.9 GB, two machines) and 10 of 21 (20.8 GB, three machines) parted from plain writing
somewhere. In both tests the same settings gave different texts from run to run on four of seven tasks, because batches depend on
when things arrive. We have not measured the distances
there.
