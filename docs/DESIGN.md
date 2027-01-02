# How Latarnik works

The times and memory sizes on this page are from our notes of the day; most of them are not in `results/`.

There are two ways to cut a model. Most of this page is about **stages**, where every machine gets one file. **Files of one
block**, for DeepSeek-V4.1, work in another way and have their own section: [the side door](#the-side-door-deepseek-v41). The last
section says [which file does what](#which-file-does-what).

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
commands for stages leave it off (`hold` and `write` have it, as `--expert-ram`). In the 68 GB runs ([RESULTS.md](RESULTS.md), section 5) the second laptop used it, with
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

### The side door: DeepSeek-V4.1

llama.cpp can call a function of ours after any step of its computation (`cb_eval`, a public setting). There we may read a step's
result, or write over it. So a later part needs no patched library: it runs the **words**, as if it were a whole model, and where its
first block takes its rows we put in what really came out of the block before. `latarnik/doors.py` says for every architecture which
steps these are, `latarnik/part_engine.py` does the work. For DeepSeek-V4.1 (`latarnik/deepseek41.py`) this passes between two parts:

| | Numbers per word | Out of the last block | Into the first block |
|---|---|---|---|
| the words themselves | 1 | | the normal input |
| four streams of rows | 4 x 5,120 | `l_out` | `hc_init` |
| how to add the streams up | 4 | the **second** `hc_pre` | `hc_attn_pre-0`, as the finished sum |
| the source's compressed row, if the cut is between two sources | 512 | `comp_latent` | `comp_latent-0` |
| which earlier rows were picked, unless the first block picks itself | up to 512 | `idx_top_k` | `idx_top_k-0` |

*Why words, and not rows.* Fed with rows, the library would leave out the lookup of word groups and take the router for pictures, and say nothing.

*A cut between two sources.* Only blocks 2, 8, 14 and 20 write the memory of compressed earlier words that the others read. If a part
begins elsewhere, its first block also plays the source: it gets a copy of the source's small tensors (8.6 MB), so that the library
builds this memory, and we put the true numbers in. Possible before blocks 1, 2, 8, 14 and 20 to 39. In blocks 2 to 19 one
row stands for two words, and we refuse cuts inside those groups.

*Stopping early.* The library wants an output table in every part, and computes the scores of any word that is wanted. A part that hands
on rows gets a table of zeros, and when everything has been read, our function says "stop".

*One word ahead.* With two machines each one waits while the other computes. While a prompt is read, nobody has to: up to four batches are on
the way, and the first machine computes the next one while the last is busy with the one before. When a text is written, the next word is not known yet. With
`latarnik write --ahead 1` the first machine gets a guess for it, copied from earlier in the text (see "Guessing ahead" below) or made by a draft model (see below), and begins at once. If the guess was right, neither
machine has waited. If it was wrong, the epoch rises, the right word follows, and the useless answer is thrown away. Three rules keep the scores the same to the last bit:

- A guess travels alone. In a batch with the true word it would be computed by another routine: two true words in one batch already round differently from one and one.
- At most one word is unconfirmed. The library takes back only words of the last batch, and only once.
- The parts after the first compute nothing but true words. So only the first one ever has to go back.

After a batch that stopped half-way the library would go back without an error, and what follows is wrong (on the toy by up to 0.9). So a part then refuses everything but a new text.

*Who guesses?* DSpark, the draft model that DeepSeek trained for this model, on a machine of its own (`latarnik drafter`). It does not read the text as we do. For every true word it takes what
goes into blocks 37, 38 and 39, the mean of the four streams each time. The last part computes that anyway and sends it: 61 KB per word. From the last 128 of these rows and the newest
word it guesses five words together, as in its training, and we use the first. The library has the model but not the loop around it, so `latarnik/dspark.py` follows the order of calls in
llama.cpp's `common/speculative.cpp`. If something can be copied from earlier in the text, the copy goes first. If the drafter goes away, the text goes on without guesses.

*Files.* A part is a small file with its settings and its copies, and one file per block, in any folders. Every block file says which block of which
model it is, how long it is and what its checksum is, and the numbers of all blocks are checked before llama.cpp sees them: with a wrong
number a block would run twice, or not at all, without any error.

*Settings that matter.* At most 31 words in a batch: from 32 on CUDA makes room for a copy of all experts of a block. `swa_full` off: it
would copy the whole window for every word. `n_rs_seq` is 4, so up to 4 words of the last batch can be taken back (with batches
of 5 words or fewer it is less, but at least the one that `--ahead 1` needs: llama.cpp must be ready for two words more than that at once, or it ends the whole program.
If the expert cache has no room for 3 words at once, no word can be taken back. The part says so and runs all the same, because only the first one ever goes back). No
text over 16,384 words: beyond that block 20 leaves some rows out, and a part behind it would not know which. And `GGML_CUDA_MMQ_PREC=q8`, which
Latarnik sets itself: in batches of more than 8 words the cards of the RTX 50 generation otherwise round what goes into 4-bit experts to 4 bits as well.

*What nobody else would notice.* A broken number (NaN) makes word 0 the best one for ever, without an error: every part looks at what comes in and goes out, and
names the blocks. The doors are known for one release, so a part says which library it has. A damaged block file gives wrong words, and so does an unfinished lookup table, in
which `latarnik` looks for empty pieces. If a fault begins late in a text, the middle difference stays 0: so the worst tenth counts too, and on one machine every difference.

**Shown with a toy model** (1 January 2027; random weights, the real structure and the real types of tensors):

- Parts against the whole on the same machine, difference of all scores: **0.0**. On the processor with 13 different sets of cuts. On the 8 GB laptop card
  with three to four, with the experts in RAM, with llama.cpp's expert cache, and with its RAM tier and its direct reading from the disk;
  with the head sizes of the real model too, because only then does a card use flash attention.
- llama-server with the whole toy on that card against two parts over a connection on the same card: 1e-6. That needs the same batches (`--ctx-checkpoints 0`) and, on
  that card, the same `GGML_CUDA_MMQ_PREC=q8` in the server's shell: without it the difference was 0.18 in the middle, as large as without the four weights.
  With its default the server cuts the end of a prompt differently, and that alone moved the scores by 0.05 in the middle: more than a real mistake.
- Without the four weights the scores differ by up to 0.2 to 1.4, depending on the cut, and yet 66 to 99% of the best words stay the same. The first
  `hc_pre` instead of the second is such a mistake too. So `latarnik compare` looks at scores, not at words.
- Being called after every step costs 1.1 to 2.9 ms per word for all 40 blocks, where the toy itself needs 6 to 9 ms.
- With the real types and experts on that card, the middle distance from the same model in 32-bit numbers was 0.43 by default and 0.20 with
  `GGML_CUDA_MMQ_PREC=q8`; the processor's was 0.26. (A random model makes much of small differences. A trained one should not.)
- The real model's settings and the shapes and types of all its 1,043 tensors, in empty files: the official library accepted the parts 0-26, 27-39, 0-23, 24-26 and 0-39.
- The same engine ran the toy `qwen4exp` in two and three parts on the official library, difference 0.0. The commands do not offer that yet.
- One word ahead, on the processor, two cuts, over a local connection, 400 words each: all guesses right, all wrong (398 times gone back), and a random half, some of them overtaken by
  the truth. Every score differs by 0.0 from writing without guesses. The control, in which the last part gets the rows of the wrong guess, differs by 2.

**Shown with the real model** (2 January 2027; [DEEPSEEK.md](DEEPSEEK.md#are-the-words-right) has the numbers and their conditions):

- Parts against the whole model on the same card: largest difference 0, at 64 places with 4 bits (cut before 27) and at 78 with 2 bits (cut before 27, batches of 2 words).
- Over two laptops, whose cards round differently, against the whole model on one of them: five checks. Our rule asks that a control with a built-in mistake is at least ten times worse. Both checks with the
  cut before 20 passed it, one of them with words up to number 1,017. The three with the cut before 27 did not: there the control was only 1.8 to 8.3 times worse in the middle.
- One word ahead, over two laptops and with DSpark on the GTX 1070: the checksums of all scores were the same as without guesses at 2,588 of 2,588 words, 1,088 times after a wrong guess had been computed and taken back.
- Version 0.3.0 itself, over two laptops with the real 2-bit edition: the five texts twice, 266 of 266 checksums as before the two lines were joined, with 1 and 129 wrong guesses taken back.

**Not shown:** the scores of three parts that all compute, texts beyond 1,017 words with this version, and other graphics cards than our three. In the joined program 0.3.0 the drafter has run on a card with a
toy model only, and stages have not run again with a real model. To test one word ahead on your
machines, write the same text with `--out a.json --ahead 0` and with `--out b.json --ahead 1 --wrong-every 2`: all `checksums` must be equal, and `taken_back` must not be 0.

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

## Which file does what

| File in `latarnik/` | What it does | Used for |
|---|---|---|
| `__main__.py` | the commands and their options | both |
| `engine.py` | loads the official library and knows the layout of its settings | both |
| `wire.py` | the messages between machines | both |
| `stage.py` | waits for one address, answers it, and stops when its time is over | both |
| `guess.py` | copying, and the small model on the same machine | both |
| `gguf.py` | reads GGUF files, cuts stages, writes patterns | stages |
| `keeper.py` | the coordinator: the last stage, the guesses, and the truth | stages |
| `far_guess.py` | the small model on a machine of its own | stages |
| `warm.py` | reads the experts into RAM before the first word | stages |
| `measure.py` | trial stages on this machine; free RAM and free graphics memory | stages (the memory readers: both) |
| `plan.py` | where to cut | stages |
| `parts.py` | files of one block, their checksums, parts, sharing between two drives | files of one block |
| `doors.py`, `deepseek41.py` | what passes between two parts, and which cuts are possible | files of one block |
| `part_engine.py` | runs one part, and reads and writes at the side door | files of one block |
| `part_chain.py` | the coordinator for parts, and one word ahead | files of one block |
| `dspark.py` | the draft model | files of one block |
| `meter.py` | what a batch cost: milliseconds, bytes from the disk, free memory (`--lines`) | files of one block |
| `reference.py` | are the parts right? The comparison with the whole model | files of one block |
