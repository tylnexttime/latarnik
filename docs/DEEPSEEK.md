# DeepSeek-V4.1 on two laptops and an old desktop: the technical report

On 2 January 2027 we ran DeepSeek-V4.1-Flash, a model of 433 GB, over three ordinary home computers. This page has every
experiment of that day in order: the question, the setting, the numbers, and what we learned. What went wrong is here too. The
tables were computed by a script from the raw files, and the same numbers are in [`results/deepseek/`](../results/deepseek).

Some things come from our notes and logs instead, and their raw files are not in this repository: the runs of A alone in step 4, the
tests of one part alone bit for bit, the scores on one card, what B's card found in its memory, the speeds of B's SSD and of A's
fast one, the times of the guesser, nearly all reading times of step 23, and the predictions.

The same morning we also tried the warm-up of 0.2.1 with another model. That is in [RESULTS.md](RESULTS.md), section 5. How the
day went, without so many tables, is in [JOURNEY.md](JOURNEY.md). How to run such a model yourself is in [BLOCKS.md](BLOCKS.md).

## The short version

Words per second, written one after the other, 64 words out. The bar is **A alone at its best of the day, with the same cure**
(step 13 explains the cure).

**The 2-bit edition** (138.8 GB and a lookup table):

|  | Sea | Python | Cable | Lighthouse | Runs |
|---|---|---|---|---|---|
| A alone, llama.cpp as it is | 3.06 | 2.62 | 3.20 | 3.34 | one |
| **A alone with the cure: the bar** | 5.34 | 4.76 | 5.52 | 5.69 | the best of three |
| A alone with the cure and a guesser that never errs | 6.65 | 5.51 | 6.68 | 7.11 | one |
| A and B with the cure, no guesses | 7.49 | 6.70 | 7.09 | 7.47 | mean of two |
| **A, B and C with the cure, C guesses with DSpark** | 10.74 | 10.75 | 10.44 | 11.15 | mean of two |
| A and B against the bar | 1.40x | 1.41x | 1.29x | 1.31x |  |
| A, B and C against the bar | 2.01x | 2.26x | 1.89x | 1.96x |  |

**These factors are upper limits.** The bar at 2 bits is the best of three runs. We did not search for a better setting of A alone,
and half of its blocks lay on the slower SSD.

**The 4-bit edition** (433.0 GB with its lookup table):

|  | Sea | Python | Cable | Lighthouse | Runs |
|---|---|---|---|---|---|
| A alone, llama.cpp as it is | 1.31 | 1.15 | 1.23 | 1.30 | one |
| **A alone with the cure: the bar** | 2.23 | 2.00 | 2.26 | 2.37 | the best of four |
| A and B with the cure, no guesses | 3.07 | 3.04 | 3.42 | 3.44 | mean of two |
| A and B against the bar | 1.37x | 1.52x | 1.51x | 1.45x |  |

- **A single laptop gained nothing from guessing** at 2 bits, in one run. With guesses as often right as those of DSpark it
  wrote 4.45 to 5.27, and that is less than the bar on all four texts. Over several machines the guess costs almost nothing,
  because the first machine would otherwise stand idle (steps 19 to 22).
- **The largest single gain came from a detail of Windows.** It reads a file more slowly past its cache while the same file is
  also mapped. Releasing the mapping made one laptop 1.7 to 1.8 times as fast at 2 bits, one run each (step 13).
- **The words are the same with and without guessing**, to the last bit of every score, at 2,588 of 2,588 places compared.
- **Version 0.3.0 itself**, made on the same day from two lines of the program, wrote the same scores at the same speed (step
  24).
- **Small numbers.** One model family, five short prompts and one long one, one or two runs per cell, no steady run, no test of
  quality. At 4 bits we had to stop, because an SSD reached 86 degrees. See [What we do not know](#what-we-do-not-know).

## Words used on this page

| Word | Meaning |
|---|---|
| word | a token |
| block | a layer of the model; this one has 40 (0 to 39) |
| expert | one of 384 small networks in every block; each word uses 6 of them |
| part | the blocks that one machine holds |
| cut before block 20 | the first machine holds blocks 0 to 19, the next one begins with block 20 |
| expert cache | room on the graphics card for the experts that are used most |
| RAM tier | room in RAM for those that were used lately and are not on the card |
| first word | the time from the question to the first word of the answer |
| A, B, C | the machines, see below |

The five prompts, in this order in every run, so that the first one fills the caches:

| Name | Prompt |
|---|---|
| Lighthouse | Explain in a few sentences why a lighthouse turns its light, and how a sailor at sea can tell two lighthouses apart. |
| Hello | Say hello. |
| Sea | Why is the sea salty? |
| Python | Write a Python function that removes duplicates from a list. |
| Cable | Tell a short story about a cable between two houses. |

"Hello" gives only 10 or 12 words, so its speed is a weak number. We leave it out of some tables. Speed is (words - 1) / (time
from the first word to the last). Always the word with the best score, never by chance. Context 4,096.

## The model and its two editions

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) has 763 billion parameters. Most of them
are experts: 384 in each of 40 blocks, and a word needs 6 of them per block, 240 in all. Besides that, a large lookup table
("Engram") is read in blocks 1 and 14, 48 rows of 176 bytes for a word.

| | 4-bit edition | 2-bit edition |
|---|---|---|
| Name | AD-MXFP4, by AtomicChat | GSQ-RCO IQ2_XXS, by DASLab at ISTA |
| Files | 433.0 GB, 10 files | 138.8 GB, 5 files, without the lookup table |
| Of these, experts | 288.8 GB | nearly all |
| Lookup table | 135.2 GB | we used the table of the 4-bit edition |
| One expert | 18.8 MB | about 8.7 MB |
| Experts for one word | 4.51 GB | about 2.1 GB |
| One block | 7.4 GB | 3.1 to 4.1 GB (blocks 20 to 39) |

So one word touches gigabytes, and no machine here has the memory for all experts. Each expert is on the card, in RAM, or must
come from an SSD. **The whole report is about that last case.**

## The machines

| | Graphics card | Memory | SSD | System |
|---|---|---|---|---|
| A, a laptop | RTX 4090 Laptop, 16 GB | 32 GB | two, both NVMe: "the fast one" and "the slow one", which was nearly full | Windows 11 |
| B, a laptop | 8 GB, one generation newer than A's | 32 GB | one, NVMe and fast | Windows 11 |
| C, a desktop | GTX 1070, 8 GB, from 2016 | 26 GB | hardly used | Linux |

One ordinary 1 Gbps switch. llama.cpp b13880 on all of them, the official release. Where a patched library ran, the step says so.

The program was still growing on that day, and every step ran with the state of its hour. Version 0.3.0 joins that line of the
program with 0.2.1. Step 24 shows what 0.3.0 itself did on both laptops.

## How the model is cut

**One file per block.** `latarnik blocks` writes every block into a file of its own, with a checksum and its number. A part is a
list of such files and a small file with settings. llama.cpp takes such a list as it is. When a cut moves, only the first 16 KB of
some files are written again.

**What travels.** For every word:

| | Numbers | Bytes | When |
|---|---|---|---|
| the word itself | 1 | 4 | always: every part runs the words |
| four streams of rows | 4 x 5,120 | 81,920 | always |
| how the next block adds them up | 4 | 16 | always |
| a compressed row of the earlier words | 512 | 2,048 | cut before blocks 21 to 39 |
| which 512 earlier rows were picked | up to 512 | up to 2,048 | the same, but not before blocks 24, 28, 32 and 36, which pick for themselves |

That is 82 to 86 KB a word, under a millisecond on a 1 Gbps cable.

**The side door.** The official library has no entrance for these rows. But it can call a function of ours after every step of its
computation (`cb_eval`, a public setting), and there we may read a result or write over it. So the later part runs the words as if
it were a whole model, and where its first block takes its rows, we put in what really came out of the block before. No patch is
needed for that. [DESIGN.md](DESIGN.md) has the names of the steps.

**Which cuts are legal.** Before block 1, 2, 8, 14, and every block from 20 to 39. In blocks 2 to 19 one compressed row stands for
two words, and a cut inside one of the three groups there (2 to 7, 8 to 13, 14 to 19) would depend on how the words are split into
batches, so `latarnik` refuses it. We used the cuts before 20, 25 and 27.

**A limit.** Beyond 16,384 words block 20 leaves some rows out, and a part behind it would not know which. `latarnik` stops there.

## How a part is run

- **Everything but the experts is on the card.** For the 4-bit edition that is about 173 MiB per block.
- **The expert cache** takes the rest of the card (`--expert-cache`). It is llama.cpp's own.
- **The RAM tier** (`--expert-ram`), also llama.cpp's own, holds more of them in RAM that the card can reach directly. Windows
  allows about half of the RAM for that. 14,336 MiB worked on both laptops. With 16,087 llama.cpp stopped on A the evening
  before, on another model.
- **Missing experts come straight from the SSD**, past the system's file cache: 8 threads, pieces of 2 MiB.
- **Small batches.** A batch of n words needs up to 6 x n places in the expert cache. Where that is too little, llama.cpp
  computes those blocks on the processor, slowly and with other rounding. The 2-bit edition has blocks of several kinds, and
  each kind gets its own share of the cache, so its batches were 5, 3 or 2 words, and 31 for the 4-bit edition (later 5). More
  than 31 is not allowed: from 32 on llama.cpp makes room on the card for a copy of all experts of a block. `latarnik` now
  refuses a batch that is too large. The batch matters while the question is read; answers are written word by word.
- **One setting for 8-bit rounding.** Newer cards otherwise round what goes into 4-bit experts to 4 bits as well. `latarnik`
  sets `GGML_CUDA_MMQ_PREC=q8` itself.

What B's card found in its memory, counted by llama.cpp over the whole run of five texts:

| Setting of B | on the card | in the RAM tier | from the SSD |
|---|---|---|---|
| 2 bits, blocks 27 to 39, cache 3,700, tier 8,192 MiB (step 9) | 62.8% | 15.5% | 21.7% |
| 2 bits, blocks 20 to 39, cache 3,600, tier 14,336 MiB (steps 11 to 21, and 24) | 56.6% | 24.3% | 19.1% |
| 4 bits, blocks 27 to 39, cache 3,700, tier 14,336 MiB (step 17) | 47.3% | 26.1% | 26.6% |

In all 19 runs of the five texts with the second setting these counts were the same to the last expert, with and without the cure,
with and without guesses. B only ever computes true words, so the guesses cannot disturb its cache.

## The experiments, in order

The sizes of A's memories in step 2 to 8 come from our written plan, because A's own logs are not at hand; the free memory on A's
card fits them. From step 11 on they are the ones that llama.cpp made: 8,979 MiB was asked for as 9,000, and 14,304 as 14,336.

### Step 1. Can one laptop run it at all? (4 bits, A alone)

Cache 6,500 MiB, RAM tier 8,192 MiB, no cure, the first text after a start, one run each:

| | Words per second | First word |
|---|---|---|
| llama.cpp's own server | 0.95 | 25.0 s |
| Latarnik with the whole model | 0.99 | 23.8 s |

It runs, one word per second, and both wrote the same 64 words. Our own loop cost nothing that one run could show. Then the same
card computed the two parts one after the other (cut before 27): the same best word at 64 of 64 places, and the largest difference
of any score was 0. So the cut itself is right.

### Step 2. Two laptops (4 bits)

Cut before block 27. Cache 9,000 MiB on A and 3,700 on B, RAM tier 8,192 MiB on both, batch 31, no cure, one run. The lighthouse
text had run just before, as a test of the scores.

| Words per second | Hello | Sea | Python | Cable |
|---|---|---|---|---|
| A and B | 1.59 | 1.46 | 1.36 | 1.49 |
| A alone with a larger RAM tier (step 4) | 1.06 | 1.09 | 0.98 | 1.05 |
| first word, seconds, A and B | 6.9 | 8.2 | 11.5 | 11.8 |

A needed 540 ms for a word and read 1,103 MB for it, B 151 ms and 488 MB. So nearly four fifths of the time was A, and most of
that was waiting for its SSDs. Everything that follows is about that.

### Step 3. More RAM for A's experts

A's RAM tier from 8,192 to 12,288 MiB, nothing else. One run.

| Words per second | Hello | Sea | Python | Cable |
|---|---|---|---|---|
| 8,192 MiB | 1.59 | 1.46 | 1.36 | 1.49 |
| 12,288 MiB | 1.83 | 1.62 | 1.44 | 1.65 |
| A alone, 12,288 MiB (step 4) | 1.06 | 1.09 | 0.98 | 1.05 |
| A reads less, by | 19% | 12% | 11% | 12% |

Both of us had said 12% less from the SSD. It was 11 to 12% on the three longer texts.

### Step 4. The same texts on A alone

Cache 6,500, RAM tier 12,288 MiB, no cure, one run each: Hello 1.06, Sea 1.09, Python 0.98, Cable 1.05 words per second. Two
laptops were 1.47 to 1.57 times as fast on the three longer texts. A alone had to read 1,802 to 2,041 MB from its SSDs for a word.

### Step 5. Both SSDs of A at the same time

Every block has three expert matrices. `latarnik share` lays one of the three on A's other SSD, so that one missing expert is read
from both at once. The lookup table moved from a USB drive to the slow SSD in the same step. One run.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| step 3 | 1.62 | 1.44 | 1.65 | 1.66 | 1.83 |
| with `share` | 2.02 | 1.83 | 2.05 | 2.04 | 2.23 |
| A alone, also without the cure (step 6) | 1.31 | 1.15 | 1.23 | 1.30 | 1.24 |

The bytes were the same. A straight line through A's single words (milliseconds against gigabytes read) went from 69 + 425 per GB
to 33 + 333 per GB. The first number is mostly the lookup table, the second the SSDs. So both changes helped, and the two numbers
are an estimate of how much each did. The speed of both SSDs together was simulated before the run; the simulation was too
careful.

*A fault we found in time.* Two readers looked at the code of `share`. Stopped in its last step, it would have overwritten the
first experts of a block, and the quick check would have said "good". It was repaired, and all shared blocks were compared with
the checksums of the originals.

### Step 6. A alone with shared blocks

A alone must have the same advantage, or the comparison is unfair. Blocks 0 to 31 shared, no cure, one run each: Sea 1.31, Python
1.15, Cable 1.23, Lighthouse 1.30, Hello 1.24. Against that, two laptops were 1.54 to 1.80 times as fast. Eight of A's blocks were
not shared in this run.

### Step 7. Three machines, the GTX 1070 computes

A has blocks 0 to 24, C 25 and 26 with almost all their experts in RAM, B 27 to 39. One run.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| A and B (step 5) | 2.02 | 1.83 | 2.05 | 2.04 | 2.23 |
| A, C and B | 1.95 | 1.74 | 2.06 | 1.97 | 1.99 |
| A alone, also without the cure (step 6) | 1.31 | 1.15 | 1.23 | 1.30 | 1.24 |

No gain, as expected, and four of the five texts were a little slower. C needed 36 ms for its two blocks in the mean. The middle
word took 24 with the trip, but 82 of 200 words still had to wait for its disk. A saved 23 ms. An old card is no help as a
calculator here.

*A correction.* Our log said that all five texts were the same as over two machines. They were not: three were. The lighthouse
text parted after 40 words, at a place where the two best words were only 0.065 apart in the whole model's scores, and the cable
story after 36. We have no scores of the whole model for that story, so we cannot say whether that was a near tie too.

### Step 8. A patch for the reader of llama.cpp

llama.cpp reads the missing pieces of a block in the order of the files. With a block on two SSDs, one of them often waits. The
patch ([`moe-cache-two-drives`](../patches)) takes the pieces of both files side by side. Only A had it. One run.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| step 5 | 2.02 | 1.83 | 2.05 | 2.04 | 2.23 |
| with the patch | 2.10 | 1.90 | 2.11 | 2.09 | 2.29 |
| A alone, also without the cure (step 6) | 1.31 | 1.15 | 1.23 | 1.30 | 1.24 |

| A reads the question, seconds | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| step 5 | 5.5 | 8.2 | 8.6 | 14.1 | 4.9 |
| with the patch | 4.2 | 6.1 | 6.3 | 10.7 | 3.6 |

3 to 4% more for writing, and about a quarter less time to read the question. Both of us had expected more for writing (2.2 and
2.3 words per second). When only one or two experts of a block are missing, which is the usual case, both SSDs are busy without
the patch.

### Step 9. The 2-bit edition

The same cut before 27, batch 5, A's blocks on the slow SSD only, B as before with a tier of 8,192 MiB, no cure. One run.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| 4 bits (step 8) | 2.10 | 1.90 | 2.11 | 2.09 | 2.29 |
| 2 bits | 3.06 | 2.67 | 3.24 | 3.49 | 3.00 |
| 2 bits against 4 bits | 1.46x | 1.41x | 1.54x | 1.67x | 1.31x |
| A alone, also without the cure (step 13) | 3.06 | 2.62 | 3.20 | 3.34 | 3.07 |

So with the slow SSD the second laptop brought nothing. (A alone had half of its blocks on the fast one, which makes the last row
better than a fair twin would be.) We had expected 4.0 and 4.2 on sea and cable for both laptops. Both wrong. A read only 269 MB
per word instead of 973, but still needed 269 ms instead of 340. The line through its words was 91 + 673 per GB, and B's 29 + 294
per GB.

Before any timing we had checked the cut on A alone. With batch 5 it failed our own test: 69 of 69 best words the same, but a
score was up to 0.399 away. The reason was the batch: two kinds of blocks had 18 places in the cache where 30 were needed, so the
processor computed them in the whole model and not in the parts. With batch 2: 78 of 78, and the largest difference 0.

### Step 10. Why the slow SSD is so slow here

The colleague wrote a test that reads as llama.cpp does: a few pieces, then a pause while the card works, then the next few
([`bursts.py`](../bench/windows-mapping)). For the small experts of the 2-bit edition, A's slow SSD gave 1.6 to 1.75 GB/s and the
fast one 4.8 to 5.9. Ordinary disk tests keep a drive busy without a pause, and did not show that.

*A correction.* The number for the slow SSD was too low, because its files were still mapped (step 13). When nobody else has them
open, it reads such pieces at 2.5 to 3.4 GB/s, and the fast one at 5.6 to 6.7. So the fast one is about twice as fast, and not
three times.

### Step 11. The fast SSD, and a new cut

All of A's blocks on the fast SSD, cut before 20, B's RAM tier 14,336 MiB, batch 3, no cure. One run.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| step 9 | 3.06 | 2.67 | 3.24 | 3.49 | 3.00 |
| step 11 | 5.55 | 4.92 | 5.72 | 6.13 | 4.52 |
| A alone, also without the cure (step 13) | 3.06 | 2.62 | 3.20 | 3.34 | 3.07 |
| first word, seconds | 1.4 | 2.9 | 3.1 | 6.1 | 1.8 |

A and B now needed about the same time: 95 and 91 ms. We had also planned to try a cut before 14, and left it out for that reason.
The SSD, the cut, B's RAM tier and the batch changed at once, so the table does not say how much each of them brought.

### Step 12. A larger expert cache brings nothing

A's card had room left. Its cache from 8,979 to 11,280 MiB, nothing else. Two rounds.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| 8,979 MiB, one run | 5.55 | 4.92 | 5.72 | 6.13 | 4.52 |
| 11,280 MiB, two rounds | 5.47, 5.50 | 5.02, 5.06 | 5.70, 5.53 | 5.80, 6.52 | 5.85, 5.85 |
| A alone, also without the cure (step 13) | 3.06 | 2.62 | 3.20 | 3.34 | 3.07 |

A read 7% less, but the speed stayed inside the noise. Both of us had predicted a gain. We went back to 8,979.

### Step 13. The mapping brake of Windows, the cure, and the honest bar

It began with a doubt about a number. The fast SSD was slower inside llama.cpp than alone, and the colleague found out why:

> On Windows, reads past the file cache become slower as soon as the same file is also mapped into memory. A mapping that nobody
> uses is enough; even the "section", the object that Windows makes first, without any view of the file.

llama.cpp maps its model files, and its expert cache reads the same files past the cache. So it pays for a mapping that it hardly
needs any more. How fast the missing experts of one block arrive, 2-bit edition. For A's fast SSD the speed was noted, for the others
the time:

| SSD | State | 1 expert | 2 experts | 4 experts |
|---|---|---|---|---|
| A, fast SSD | nobody else has the files open | 5.6 GB/s | 6.3 GB/s | 6.7 GB/s |
| A, fast SSD | mapped (a section on each file, no view) | 3.2 GB/s | 3.5 GB/s | 3.8 GB/s |
| A, fast SSD | while 20 blocks are loaded, switch off | 3.5 GB/s | 3.7 GB/s | 3.6 to 4.1 GB/s |
| A, fast SSD | while 20 blocks are loaded, switch on | 5.3 GB/s | 6.1 GB/s | 6.6 GB/s |
| B, its SSD | nobody else has the files open | 1.6 ms | 2.8 ms | 5.2 ms |
| B, its SSD | mapped (a section on each file, no view) | 2.5 to 2.9 ms | 4.3 ms | 8.1 ms |
| B, its SSD | after closing the section | 1.6 ms | 2.8 ms | 5.1 ms |
| A, slow SSD, two runs | nobody else has the files open | 3.2, 3.1 ms | 5.4, 5.4 ms | 10.1, 10.1 ms |
| A, slow SSD, two runs | mapped (a section on each file, no view) | 6.1, 6.1 ms | 12.1, 12.1 ms | 24.2, 24.0 ms |
| A, slow SSD, two runs | closed again, nothing was read through the mapping, files still open | 3.3, 3.3 ms | 5.9, 5.8 ms | 10.8, 10.8 ms |
| A, slow SSD, two runs | closed again, pages were read through it, files still open | 6.0, 6.0 ms | 11.7, 11.8 ms | 23.5, 23.4 ms |
| A, slow SSD, two runs | only a second handle left open, one page was read through the mapping | 5.9, 5.9 ms | 11.7, 11.7 ms | 23.3, 23.3 ms |

So these reads take 1.5 to 1.8 times as long on B's SSD, 1.8 times on A's fast one, and 1.8 to 2.4 times on A's slow one: **1.5 to
2.4 times, on three NVMe drives in two Windows 11 laptops.** The first lines of both runs on the slow SSD were a little slower,
because the drive had to wake up, and something else disturbed one line of the second run (18.4, 38.2 and 77.5 ms). The raw files
show both.

What exactly ends the effect, tested side by side:

- If **nothing was read** through the mapping, closing the mapping is enough. The speed is back at once, and other open handles do
  no harm.
- If **at least one page was read** through it, closing is not enough. Any ordinary handle that stays open keeps the slow way,
  even one that never read a byte. All of them must be closed.
- **An ordinary read** through an ordinary handle has the same effect, without any mapping, for as long as that handle stays open.

**The probable cause, and who knew it before us.** [Strata](https://github.com/Niko1221/Strata) (MIT) had found this effect and its cure earlier: they are in
[its source of October 2026](https://github.com/Niko1221/Strata/blob/v0.2.2/include/strata/core/expert_source.hpp#L871-L874). We came upon it by measuring on 2 January and wrote our patch without using Strata's. A copy of
that source had been on one of our disks since October, and we had not noticed the passage. We read it only after 0.3.0 was out. It also names a cause: NTFS serves the reads past the cache of a mapped file one at a time. Then a single reader should
lose nothing. We wrote that down and measured it, on B's SSD with three files of random bytes, two rounds, medians:

| Readers at once | Free: 1, 2, 4 experts | Mapped, or kept in the cache by an open handle | Time against free |
|---|---|---|---|
| 1 | 2.9, 5.8, 10.9 ms | 3.0, 5.8, 11.0 ms | 1.00 to 1.02x |
| 2 | 2.0, 3.9, 7.6 ms | 2.3, 4.4, 8.6 ms | 1.12 to 1.15x |
| 8, as in llama.cpp | 1.6, 2.8, 5.2 ms | 2.6, 4.7, 8.9 ms | 1.6 to 1.7x |

With one reader the mapping costs nothing, as predicted. We had also predicted that eight readers of a mapped file are only as fast as one reader, within 10%. That was wrong: they needed 14 to 19%
less time. So "one at a time" explains most of the brake, and perhaps not all of it. The output is in `mapped-readers.txt`.

llama.cpp always reads pages while it loads, so the cure needs both steps. The patch ([`moe-cache-unmap`](../patches)) releases
the block files when loading is done, and closes the handles that are left. Readers of the first version saw that from then on
nobody kept other programs from changing the files; the second version does.

**When it works:** only with `LLAMA_MOE_CACHE_UNMAP=1`, on Windows, with direct reading on, and when llama.cpp has pinned no
experts in place. On Linux the patch does nothing, and we have not measured whether Linux has such an effect at all. We measured the
brake on three NVMe SSDs in two Windows 11 laptops, and not more.

**Does it change a number?** One part alone, 64 words one by one, every number that comes out compared bit for bit:

| Part | Library | Milliseconds per word | Outputs equal, bit for bit |
|---|---|---|---|
| A, 0 to 19 | the library before the cure | 77.0 | |
| | first version, switch off, two runs | 76.4, 77.2 | 140 of 140 |
| | first version, switch on, two runs | 64.9, 56.4 | 140 of 140 (1.9 million numbers) |
| | control: another batch size | | 0 of 128 |
| B, 20 to 39 | official library | 71.9 | |
| | first version, switch off | 71.0 | 74 of 74 |
| | first version, switch on, two runs | 57.8, 59.5 | 74 of 74 (9.57 million numbers) |
| | second version, switch on | 58.7 | 74 of 74 |
| | control: another batch size | | 0 of 69 |

And the patch as we publish it, alone on the official source, against the official library (A, blocks 0 to 19, one run each):
official 83.1 ms, switch off 77.9, switch on 55.8; 140 of 140 outputs the same with the switch on and off; control 0 of 128. 20 of
23 files were released.

**The honest bar.** The whole 2-bit model on A alone, blocks 0 to 19 on the fast SSD and the rest on the slow one, batch 3, cache
8,500, RAM tier 12,288 MiB, one run each:

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| switch off | 3.06 | 2.62 | 3.20 | 3.34 | 3.07 |
| **switch on: the bar** | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |
| on against off | 1.74x | 1.82x | 1.72x | 1.70x | 1.73x |
| A and B without the cure (step 11) | 5.55 | 4.92 | 5.72 | 6.13 | 4.52 |
| first word, seconds, off | 3.8 | 7.1 | 7.2 | 13.6 | 4.1 |
| first word, seconds, on | 1.9 | 3.9 | 3.8 | 7.5 | 2.1 |

With the cure one laptop was nearly as fast as two without it. So from here on, every number of several machines stands beside A
alone **with** the cure. The gain is larger here than on two laptops: A alone has to read 495 to 621 MB for every word.

**Is this the best that A alone can do? We do not know.** It is one setting. We did not search for a better one, and half of the
blocks lay on the slower SSD. Two more runs without guesses (step 22) were not faster. So all factors against this bar are upper
limits for what the other machines are worth.

### Step 14. The cure on both laptops

The setting of step 11 with the cure. Two rounds.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| without (step 11) | 5.55 | 4.92 | 5.72 | 6.13 | 4.52 |
| with the cure, two rounds | 7.18, 7.34 | 6.21, 6.52 | 7.41, 7.05 | 7.04, 7.79 | 7.32, 7.69 |
| the bar: A alone with the cure | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |
| against the bar | 1.36x | 1.34x | 1.31x | 1.30x | 1.41x |

The words were the same as without it. (Our program had unsaved changes in places that this run does not use.) The line through
A's single words went from 49 + 284 per GB to 38 + 190 per GB, B's from 49 + 260 per GB to 49 + 150 per GB.

### Step 15. More RAM for A, once more

A's RAM tier from 12,259 to 14,304 MiB, and the second version of the cure. Two rounds.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| with the cure, two rounds | 7.27, 7.38 | 6.48, 6.62 | 7.59, 7.25 | 7.57, 8.27 | 7.37, 7.64 |
| mean, against step 14 | +1% | +3% | +3% | +7% | +0% |
| the bar: A alone with the cure | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |

1 to 3% on sea, Python and cable, and two rounds of the same setting differ by more than that.

### Step 16. 4 bits again: A alone with the cure

The whole 4-bit model on A, blocks on both SSDs, batch 5, cache 6,500, RAM tier 14,336 MiB, four rounds:

| Words per second | Sea | Python | Cable | Lighthouse |
|---|---|---|---|---|
| round 1 | 1.38 * | 1.42 * | 1.36 * | 2.05 |
| round 2 | 2.23 | 2.00 | 2.26 | 2.37 |
| round 3 | 2.10 | 1.50 * | 2.16 | 2.23 |
| round 4 | 1.63 * | 1.56 * | 1.52 * | 2.28 |
| without the cure (step 6) | 1.31 | 1.15 | 1.23 | 1.30 |

\* The slow SSD was in its slow phase for some or all of that text. It has two speeds: 2.6 GB/s for about 15 seconds of steady
reading, then 1.75. **We suspected heat, and that was wrong:** a recorder showed it slow at 49 degrees and quick at 62. We do not
know the reason.

### Step 17. 4 bits over two laptops with the cure

Cut before 27, batch 5. A: cache 8,983, RAM tier 14,326 MiB, blocks on both SSDs, most on the fast one. B: cache 3,700, tier
14,336 MiB. Two rounds.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| without the cure (step 8) | 2.10 | 1.90 | 2.11 | 2.09 | 2.29 |
| with the cure, two rounds | 3.19, 2.95 | 3.21, 2.86 | 3.25, 3.59 | 3.34, 3.53 | 2.69, 2.64 |
| the bar: A alone with the cure, best of four | 2.23 | 2.00 | 2.26 | 2.37 | 2.39 |
| mean, against the bar | 1.37x | 1.52x | 1.51x | 1.45x | 1.12x |

A needed 217 ms and 883 MB per word, B 100 ms and 335 MB. The slow SSD had slow phases in both rounds here too. The fast one went
from 53 to 80 degrees in five minutes.

### Step 18. One word ahead at 4 bits, and why we stopped

*The idea.* A and B take turns: while B computes, A waits for the word that B will find. If somebody guesses that word, A can
begin at once. If the guess was right, nobody has waited. If it was wrong, A forgets it and computes the right word. B never
computes a guess. So the text should stay the same, and that can be tested.

First we wanted the ceiling and the floor, with guesses from the known answer. One run each:

| Words per second (do not count, see below) | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| no guesses | 2.59 | 2.99 | 3.37 | 3.36 | 3.46 |
| every guess right | 3.29 | 3.00 |  | 4.90 | 5.50 |
| the bar: A alone with the cure (step 16) | 2.23 | 2.00 | 2.26 | 2.37 | 2.39 |

**We broke this off.** A's fast SSD went from 66 to 86 degrees in four minutes. Its own warning begins at 85, and we had said
before that we would stop at 86. So the cable story is missing, and the speeds do not count. **If you try this, watch the
temperature of your SSD.** Nearly 900 MB for every word, without a pause, is hard work for an SSD in a laptop.

One thing does count: all scores of the 204 words were the same as without guesses, to the last bit.

### Step 19. One word ahead at 2 bits: ceiling and floor

The setting of step 15. A ran a slightly older state of our program than B in steps 19 to 21; the program said so, and the parts
understood each other. Every text began only when A's SSD was below 65 degrees. Before the run we had simulated it from the times
of step 15: at most 13.0 words per second, and 8.3, 9.3, 10.4 or 12.0 if 30, 50, 70 or 90% of the guesses are right. One run each,
two without guesses.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| no guesses, two rounds | 7.33, 7.64 | 6.46, 6.95 | 7.00, 7.19 | 6.46, 8.47 | 7.38, 7.77 |
| every guess right | 14.05 | 12.43 | 13.77 | 15.34 | 12.07 |
| every second guess right | 10.30 | 8.66 | 9.97 | 10.33 | 9.15 |
| every guess another word of the same text | 8.74 | 6.95 | 8.22 | 8.57 | 7.95 |
| **every guess a word of another text** | 7.96 | 6.69 | 7.64 | 7.81 | 7.83 |
| the bar: A alone with the cure | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |

- **The ceiling** is 1.9 to 2.1 times the speed without guesses on the four longer texts, and 1.6 times on Hello. Then only B's time
  counts. The simulation was too careful.
- **The first floor was none.** "Every guess wrong" was faster than no guesses. Our wrong word was one that stood a little later
  in the same text: in 236 of 261 places it was among the next seven true words. So it fetched experts that were needed soon. That
  run is void as a floor.
- **The honest floor** uses words of another text. On these texts it is as fast as no guesses at all. A wrong guess costs A time that
  it would have spent waiting. (On the cut long text of step 23 it was 6% slower, one run each, which may be chance.) It still makes
  A's SSD work more.
- All scores were the same to the last bit in every run, with 255, 128 and 250 words really computed and taken back (another word
  of the same text, every second one, a word of another text).

### Step 20. DSpark on the GTX 1070 guesses

DeepSeek trained a small model, DSpark, that guesses the next words of this very model. It looks at what goes into blocks 37, 38
and 39. So B sends 61 KB per word to C, and C answers with a guess. C holds no block of the big model. We used the 2-bit edition
by MicaQuant (4.14 GB); it borrows two tables of the big model, and needs 4.5 GB on the card. Tried alone with made-up rows, a
guess took the GTX 1070 15.6 ms (middle of 180).

It guesses five words together, as in its training, and we use only the first. All the rest as in step 19. Two rounds.

|  | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| words per second, two rounds | 10.65, 10.83 | 10.70, 10.80 | 10.43, 10.44 | 10.93, 11.37 | 10.51, 10.28 |
| first guesses right | 60% | 85% | 65% | 66% | 75% |
| no guesses, mean (step 19) | 7.49 | 6.70 | 7.09 | 7.47 | 7.57 |
| the bar: A alone with the cure | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |
| against no guesses | 1.43x | 1.60x | 1.47x | 1.49x | 1.37x |
| against the bar | 2.01x | 2.26x | 1.89x | 1.96x | 1.96x |

Together 69% of the guesses were right, and the simulation had said 10.4 for 70%. A guess came 20 ms after the question (middle),
while B was busy for about 70. It came too late for 3 of 514 questions. (`runs.csv` has 509 guesses: in each round the answer to the
last question of Hello came in time and was not needed any more.) All 266 checksums of scores were the same as without
guesses, in both rounds. The first word came after 0.7 to 3.1 seconds.

So the old card that was no help as a calculator (step 7) is a good guesser.

### Step 21. Shorter drafts

If DSpark guesses only one or three words together, its answer comes sooner. One round each; five words with two rounds.

| Words guessed together | Answer after | First guesses right | Sea | Python | Cable | Lighthouse |
|---|---|---|---|---|---|---|
| 1 | 11 ms | 65% | 11.21 | 10.48 | 10.23 | 11.78 |
| 3 | 15 ms | 68% | 10.83 | 10.81 | 10.32 | 11.23 |
| 5 | 20 ms | 69% | 10.74 | 10.75 | 10.44 | 11.15 |
| the bar: A alone with the cure |  |  | 5.34 | 4.76 | 5.52 | 5.69 |

Nothing gained. Five stays. We also calculated what the second word of a draft could bring. A right one would save about 12 ms and
a wrong one cost about 43, so it pays only if more than about 78% are right. From what others have published we worked out 57 to
68% for second words. We did not build it.

### Step 22. Does one laptop gain from guessing too?

It must be asked, or the comparison is unfair. On one machine nobody waits, so a guess can only go into the same batch as the true
word: two words at once instead of one. The guesses came from the known answer and cost no time, which is better than any real
guesser. A alone, 2 bits, with the cure:

| Words per second | Sea | Python | Cable | Lighthouse |
|---|---|---|---|---|
| **the bar**: no guesses (step 13) | 5.34 | 4.76 | 5.52 | 5.69 |
| no guesses, two more runs just before the next rows | 5.13, 5.14 | 4.16, 3.69 | 4.80, 4.99 | 5.17, 4.98 |
| as often right as DSpark | 4.45 | 4.72 | 5.04 | 5.27 |
| every guess right | 6.65 | 5.51 | 6.68 | 7.11 |
| every guess wrong | 3.02 | 2.45 | 3.20 | 2.92 |
| **A, B and C with DSpark** (step 20, mean of two) | 10.74 | 10.75 | 10.44 | 11.15 |
| against the bar | 2.01x | 2.26x | 1.89x | 1.96x |
| against A with a guesser that never errs | 1.61x | 1.95x | 1.56x | 1.57x |

With a real share of right guesses one laptop gained nothing against its best number. (On Python it was faster than the two runs
just before it, and still not faster than the bar.) Two words need more different experts than one, and every one that is missing
must be read. Wrong guesses cost nearly half.

*A mistake on the way.* At first a die decided for every word whether the guess was right, with a chance of 60%. 40 guesses came
out at 80% right. That row was void, and was repeated with exact shares. Both outputs are in `results/deepseek`.

### Step 23. A long text, beyond 512 words

The model picks 512 earlier rows for every word. Up to 512 words these are simply all of them, so a short text cannot show a
fault there. The long text ([long-text.txt](../results/deepseek/long-text.txt)) was written by the colleague. It was used in two
ways: whole (889 words in, 128 out), and cut after 490 words, without the chat form, so that the writing itself crosses 512. 2
bits, the setting of step 19, every text begun at 70 degrees or less, one run each.

|  | no guesses | DSpark | every guess wrong |
|---|---|---|---|
| 889 words in, 128 out | 7.70 | 11.35 |  |
| right guesses |  | 87 of 123 |  |
| 490 words in, 64 out | 8.08 | 10.57 | 7.55 |
| right guesses |  | 30 of 61 | 0 of 62 |

All scores were the same with and without guesses: 128 of 128, 64 of 64 and 64 of 64. On this cut text DSpark was right only
half of the time. One text cannot say why.

The first word of the long text came after 45.6 seconds. While a text is read, nobody has to guess: A already reads the next
words while B works on the last ones. A worked 34 seconds and B 45, at the same time. A alone needed 209 seconds for the same
text and then wrote 3.83 words per second. That was a run for another purpose, and its file does not say whether the cure was
on, so please do not make a factor of it. For this text we have no honest bar.

**All of this was read three words at a time, and none of these reading times is a best one.** Here are first measurements after
this report, with the code of the next version: pieces of 512 to 2,048 words, and a third version of the patch. One run each,
but for the cells with two numbers.

| Who reads what | In pieces of 3 words | In large pieces |
|---|---|---|
| A's blocks 0 to 19, 889 words | 31.8 and 40.0 s (two runs; not noted whether both had the cure) | 11.1 s (512 words; without the cure 15.2), 7.9 s (all 889 in one piece) |
| B's blocks 20 to 39, on the 8 GB card, the same words | 44.7 s (in the run above, beside A) | 11.3 to 14.2 s (512, five runs) |
| A alone, the whole model, the same words | 209 s (cure not noted, and the run also saved scores: no fair comparison) | 27.5 s; 19.6 s if the later blocks read only the last 128 words |
| A alone, a story of 7,590 words | | 75.1 s = 101 words per second (2,048), later blocks only the last 128 words of each piece |
| **A and B**, 889 words, every word read by every block | 45.6 s | 21.8 s (A 1,024, B 512) |
| **A and B**, the story of 7,590 words, every word read by every block | | 69.0 s = 110 words per second (1,024) |

- **The story** is [The Light-house Keeper of Aspinwall](https://www.gutenberg.org/ebooks/5659) by Henryk Sienkiewicz,
  translated by Jeremiah Curtin, 1893, with three questions added. Its Polish title is *Latarnik*, and it gave this project its
  name.
- **A short text gains less over two laptops.** A read all 889 words in one piece, and B could begin only when A was done. With
  the story both worked at the same time. We had expected about 14 seconds for the 889 words, which was wrong, and 90 for the
  story.
- **Writing became slower.** Afterwards A and B wrote 6.17 words per second, after the 889 words and after the story. With small
  pieces it had been 7.70 after the 889 words. The large pieces take room from the experts on the card: B's expert cache had
  1,200 MiB in place of 3,600. A alone wrote 3.7 after the story, with a cache of 5,200 MiB. Its 4.8 to 5.7 of step 13 were
  after short questions, and we have not separated the effect of the long text from that of the smaller cache.
- **RAM.** With 32 GB the RAM tier must then be at most 12,288 MiB. With 14,304 on A the memory ran out.

Running the later blocks for the last 128 words only is an approximation. [The makers](https://arxiv.org/abs/2609.19969) use it
too (their section 3.2.2). On our one text it moved the scores less than the change from small pieces to a large one.

**Are the words still right in large pieces?** Each half was compared with the whole model that had read in pieces of 3. B's
half: the same best word at 49 of 49 places. A's half: at 335 of 345, where pieces of 5 in place of 3 words gave 333. But at two
places another word came first although the whole model's lead was 0.64 and 1.08. With pieces of 5 that lead was at most 0.22.
Our own rule (below) allows another word only under 0.2, so large pieces broke it twice, and we cannot explain that yet. Over
both laptops the 889-word text was the same as the whole model's for 24 words; there the first two were 0.027 apart.

The runs over two laptops are in `runs.csv`. The other numbers are from our log book, and the program for large pieces is not in
this version.

### Step 24. Version 0.3.0 itself

Until here the program for DeepSeek was a line of its own. Version 0.3.0 joins it with 0.2.1, which cuts models into stages. Is
it still the same? We took the published program files, the setting of step 15, and the five texts twice: once with `--ahead 1`
and no guesser, so that it copies its guesses from earlier in the text, and once with every second guess spoiled on purpose.

| Words per second | Sea | Python | Cable | Lighthouse | Hello |
|---|---|---|---|---|---|
| before the joining, no guesses, two rounds (step 19) | 7.33, 7.64 | 6.46, 6.95 | 7.00, 7.19 | 6.46, 8.47 | 7.38, 7.77 |
| 0.3.0, copying | 7.39 | 6.36 | 6.95 | 7.60 | 7.38 |
| 0.3.0, copying, every second guess spoiled | 7.71 | 6.54 | 7.30 | 7.73 | 7.72 |
| the bar: A alone with the cure | 5.34 | 4.76 | 5.52 | 5.69 | 5.31 |

- **The same scores to the last bit** as before the joining, at 266 of 266 places in both runs, with 1 and 129 wrong guesses
  that had really been computed and taken back.
- **The same speed**, within chance. Copying found only 3 words to guess in these five texts, and 2 of them were right, so it
  can neither help nor harm here.
- Both tests for a card, `tests/on_the_card.py` and `tests/drafter_on_the_card.py`, passed on the 8 GB card.
- **Not shown:** in the joined program the drafter has run on a card with a toy model only, and not yet DSpark for the real one.
  Stages have not run again with a real model either.

## What one word cost each machine

Time of computing, the SSD included, and what came from the SSD. The mean over all written words except the first text of each
run, which fills the caches. The way over the cable is not in it; for A it is about 2 ms.

| Step | What | A | C | B |
|---|---|---|---|---|
| 2 | 4 bits, cut 27 | 540 ms, 1,103 MB |  | 151 ms, 488 MB |
| 3 | A's RAM tier 12,288 MiB | 480 ms, 973 MB |  | 151 ms, 481 MB |
| 5 | both SSDs of A | 354 ms, 973 MB |  | 149 ms, 481 MB |
| 7 | three machines | 332 ms, 896 MB | 36 ms, 10 MB | 147 ms, 473 MB |
| 8 | the reader's patch | 340 ms, 973 MB |  | 147 ms, 481 MB |
| 9 | 2 bits, cut 27, slow SSD | 269 ms, 269 MB |  | 64 ms, 121 MB |
| 11 | cut 20, fast SSD | 95 ms, 168 MB |  | 91 ms, 161 MB |
| 12 | larger expert cache | 91 ms, 156 MB |  | 92 ms, 161 MB |
| 14 | the cure | 69 ms, 170 MB |  | 73 ms, 161 MB |
| 15 | A's RAM tier 14,304 MiB | 67 ms, 154 MB |  | 71 ms, 161 MB |
| 17 | 4 bits, cut 27, the cure | 217 ms, 883 MB |  | 100 ms, 335 MB |
| 19 | 2 bits, no guesses | 66 ms, 154 MB |  | 73 ms, 161 MB |
| 19 | every guess right | 58 ms, 149 MB |  | 70 ms, 161 MB |
| 19 | every guess from another text | 58 ms, 141 MB |  | 73 ms, 161 MB |
| 20 | DSpark | 52 ms, 127 MB |  | 71 ms, 161 MB |
| 23 | the long text, no guesses | 61 ms, 134 MB |  | 66 ms, 101 MB |
| 23 | the long text, DSpark | 48 ms, 119 MB |  | 67 ms, 101 MB |
| 24 | 0.3.0, copying | 69 ms, 158 MB |  | 74 ms, 161 MB |
| 24 | 0.3.0, every second guess spoiled | 61 ms, 156 MB |  | 73 ms, 161 MB |

When A works ahead, the numbers belong to the true words only. What the wrong guesses read is not in the table.

## Are the words right?

Equal words alone prove little: on a toy model two real faults left 223 to 228 of 230 words as they were. So we compare
**scores**. A saved text of the whole model is fed to the parts, and at every place we look at the ten best words and how far
their scores are apart. A **control** does the same with a built-in mistake (without the four numbers that say how to add up the
streams). Our rule, fixed before: the control must be at least ten times worse, in the middle and in the worst tenth, and another
best word is allowed only where two words are nearly equal (closer than 0.2).

**On one card, the cut alone** (A computes both parts, against the whole model on the same card):

| Edition | Batch | Same best word | Largest difference | Control |
|---|---|---|---|---|
| 4 bits, cut before 27 | 31 | 64 of 64 | 0 | |
| 4 bits, no cut: the whole model with shared blocks and the reader's patch, against the one without | 31 | 64 of 64 | 0 | |
| 2 bits | 5 | 69 of 69 | 0.399: **failed**, see step 9 | |
| 2 bits | 2 | 78 of 78 | 0 | 75 of 78, middle 0.84 |

**Over two laptops, against the whole model on A's card:**

| Check | Same best word | Difference: middle / worst tenth / largest | The same for the control | Control, same best word | Passed our rule |
|---|---|---|---|---|---|
| 4 bits, cut before 27, batch 31 | 64 of 64 | 0.158 / 0.346 / 0.781 | 1.303 / 2.247 / 4.830 | 63 of 64 | **no** |
| 2 bits, cut before 27, batch 5 against a reference with batch 2 | 64 of 64 | 0.638 / 1.043 / 1.697 | 1.146 / 2.332 / 4.844 | 60 of 64 | **no** |
| 2 bits, cut before 27, batch 2 | 78 of 78 | 0.115 / 0.355 / 0.839 | 0.863 / 1.765 / 3.419 | 74 of 78 | **no** |
| 2 bits, cut before 20, batch 2 | 78 of 78 | 0.185 / 0.483 / 0.964 | 4.660 / 8.627 / 11.572 | 66 of 78 | yes |
| 2 bits, cut before 20, batch 3, up to word 1,017 | 418 of 424 | 0.096 / 0.226 / 0.792 | 1.886 / 3.802 / 6.430 | 345 of 424 | yes |

- **Three of the five did not pass our rule.** With the cut before 27 the parts were as near as with the cut before 20, but the
  control was nearer too, so the distance between them was only 8.3 and 7.5 times in the middle. That the cut itself is right at
  27 is shown by the table before. What remains is the other card, which rounds in another way.
- **The batch moves the scores more than the other card.** The row with batch 5 looked wrong. Then A's card alone, without any
  cut, batch 5 against batch 2: 0.72 in the middle and 1.83 at most, and after 38 of 64 words another word. So neither the cut nor
  B was the reason.
- **Beyond 512 words** it is right as well. At the 6 places with another best word, the first two were at most 0.032 apart. The
  free text over two laptops was the same as A's for 94 words; there the first two were 0.032 apart, and ours took the second.

**With and without guesses.** For every word we kept a checksum of all its scores (129,280 numbers). In 12 runs with guesses,
2,588 of 2,588 checksums were the same as without guesses, 1,088 times after a wrong guess had really been computed and taken back.
A repeat without guesses gave the same checksums too, 266 of 266. So did both runs of version 0.3.0 itself (step 24).

**Texts.** At 2 bits all runs with the cut before 20 and batch 3 wrote the same five texts, whatever the cache, the library and
the guesser. With the cut before 27 and batch 5 two of the five were different (sea after 20 words, cable after 42). At 4 bits the
four runs over two laptops with batch 31 wrote the same texts. Three machines wrote two others (step 7), and the later runs with
batch 5 two others again (lighthouse after 40 words, cable after 3). [`answers.csv`](../results/deepseek/answers.csv) has every
text that came out.

## What we predicted

Before nearly every run both of us wrote down a number. This is how good we were. Where a cell has two numbers, they are for sea
and cable.

| Step | Question | Alder | A colleague | Wrong if | What came | Verdict |
|---|---|---|---|---|---|---|
| 2 | two laptops, 4 bits | 1.2 | 1.6 |  | 1.36 to 1.59 | between the two |
| 3 | RAM tier of A from 8 to 12 GiB | 1.6, and 12% less from the SSD | 1.55, and 12% less from the SSD |  | 1.44 to 1.65 on the longer texts; 11 to 12% less | both right |
| 5 | both SSDs of A at once | 1.8 | 1.70 | less than 5% gained | 2.02 and 2.05 on sea and cable | both too low |
| 7 | C computes two blocks | 1.95 to 2.05, no gain |  |  | 1.95 and 2.06 | right |
| 8 | the patch for two drives | 2.3 | 2.2 | under 2.1 | 2.10 and 2.11 | both wrong; the readers' estimate for the prompt (25 to 33% less disk time) was right |
| 9 | the 2-bit edition, two laptops | 4.2 | 4.0 | under 3.5 | 3.06 and 3.24 | both wrong |
| 11 | fast SSD, cut before block 20, larger RAM tier on B | 4.5 | 4.3 | under 3.9 | 5.55 and 5.72 | both too low |
| 12 | A's card cache from 8,979 to 11,280 MiB | 5.8 and 6.0 | 5.7 and 5.9 | less than 2% gained | 5.47 to 5.70: no gain | both wrong |
| 13 | one laptop, 2 bits |  | 4.2 with the cure, 3.5 without |  | 5.34 and 5.52 with, 3.06 and 3.20 without | too low with, too high without |
| 14 | the cure on both laptops | 6.2 and 6.3 | 6.6 and 6.7 | under 5.8 | 7.05 to 7.41 | both too low |
| 15 | RAM tier of A from 12 to 14 GiB | 7.4 | 7.4 | no limit written (the first form, 7.7 with a larger step: less than 3% gained) | 7.33 and 7.42 (1 to 3% more) | right, hardly more than chance |
| 17 | 4 bits, two laptops, with the cure | 3.4 | 3.3 | under 2.9 | 3.07 and 3.42 | close, a little high |
| 19 | one word ahead: every guess right | 11.8 | 11.5 |  | 14.05 and 13.77 | both too low |
| 19 | one word ahead: every guess wrong | 6.0 | 5.5 |  | 7.96 and 7.64 | both too low |
| 20 | DSpark on the GTX 1070 | 10.0, 65% of the first guesses right | 9.7 | under 8.8 | 10.43 to 10.83, 69% right | both a little low |
| 23 | the long text: same best word as the whole model on A | 95% or more | 97% or more |  | 98.6% | both right |

Two more wrong ideas are in the steps: heat as the reason for the two speeds of an SSD (16), and the floor that was none (19).

## What we do not know

- **Other models.** One model family, and two editions of it.
- **Long use.** One or two runs per cell, 64 or 128 words, and pauses to let an SSD cool. Nobody has let it run for an hour. Two
  rounds of the same setting over several machines were up to 31% apart (the first text after a start), and up to 12% on the
  others. A alone varied more: the cable text at 4 bits from 1.36 to 2.26, Python at 2 bits from 3.69 to 4.76.
- **Quality.** We did not test how good the answers are, nor how much the 2-bit edition loses against the 4-bit one.
- **Other Windows machines, and Linux.** The mapping brake was measured on three NVMe SSDs in two Windows 11 laptops.
- **Guessing at 4 bits.** We stopped because of the heat.
- **Three machines that all compute.** Their scores were never compared with the whole model, and two of five texts were
  different.
- **Long texts with 0.3.0 itself.** It has written five short texts. The 889 words of step 23 and their answer of 128 were read and written before the two lines of the program were joined. The story of 7,590 words in step 23 ran with a later program and patch. The
  answers to its three questions were not tested in any strict way, and the scores not at all.
- **The best setting of A alone.** The bar at 2 bits is one setting, with half of the blocks on the slower SSD, and we did not
  search for a better one. So our factors are upper limits.
- **DSpark with the joined program.** In 0.3.0 itself the drafter has run on a card with a toy model only.
- **llama.cpp's own RPC mode on this model.** We did not try it, so these tables do not show what Latarnik adds to it.
- **Why the slow SSD has two speeds.**
- **A alone with the larger RAM tier.** The bar at 2 bits had 12,288 MiB, and A in steps 15 to 23 had 14,304. On two laptops
  this step brought no more than chance (step 15).

And once more: for the runs of A alone in step 4 we have only the numbers in our log book. In `one-machine.csv` those rows say so.

## How to repeat it

You need llama.cpp b13880 and room: the downloads are 139 and 135 GB, and the block files another 139 GB over both laptops.
Replace the addresses; `192.0.2.x` is only an example.

1. Get the [2-bit edition](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) and its lookup table (we took
   the one of the [4-bit edition](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF), its third file), and
   [DSpark](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE). Compare the checksums that their makers
   publish.
2. Make the block files. A needs blocks 0 to 19, B 20 to 39:

```
latarnik blocks MODEL-00001-of-00005.gguf --out BLOCKS --blocks 0-19
latarnik check BLOCKS
```

   `NAME.words.gguf` comes with block 0 and `NAME.output.gguf` with block 39. DSpark needs both, so copy them to C.

3. On Windows, build llama.cpp b13880 with [`moe-cache-unmap-b13880.patch`](../patches) and set `LLAMA_MOE_CACHE_UNMAP=1` on both
   laptops. Without it everything runs too, only slower.
4. Open one port on A and on C, for B only ([STAGES.md](STAGES.md#step-3-open-one-port), step 3, says how), and write its number for PORT. Then
   start the three, on A, then on C, then on B:

```
latarnik hold BLOCKS 0-19 --engine ENGINE --engram TABLE.gguf --expert-cache 9000 --expert-ram 14336 --batch 3 --listen 192.0.2.1:PORT --allow 192.0.2.2
latarnik drafter DSPARK.gguf NAME.words.gguf NAME.output.gguf --engine ENGINE --listen 192.0.2.3:PORT --allow 192.0.2.2
latarnik write BLOCKS --far 192.0.2.1:PORT --here 20-39 --engine ENGINE --expert-cache 3600 --expert-ram 14336 --batch 3 --template deepseek --words 64 --ahead 1 --drafter 192.0.2.3:PORT --lines lines.csv --out texts.json
```

5. Without guesses: leave `--ahead 1 --drafter ...` away. Every guess wrong: `--ahead 1 --wrong-every 1`. The checksums in
   `texts.json` must stay the same.
6. The honest bar: `latarnik write BLOCKS --here 0-39 --engram TABLE.gguf ...` on your best machine alone, with the same patched
   library.
7. Are the words right? `latarnik reference` with the whole model on one machine, then `latarnik compare` over several, **with the
   same `--batch`**.
8. Your SSD: `bursts.py` and `mapped.py` in [`bench/windows-mapping/`](../bench/windows-mapping) show its speed in short bursts
   and whether it has the brake. **And watch its temperature.**

## The files in `results/deepseek`

| File | One row is | Notes |
|---|---|---|
| `runs.csv` | one text in one round over several machines | all settings; `taken_back`: wrong guesses that A had really computed; `checksums_equal`: against the run without guesses; `answer`: its number in `answers.csv`. Empty: not used or not noted |
| `per-machine.csv` | one machine in one text | `ms_per_word` with the trip, `computing_ms_per_word` without. `mb_per_word`: read by our program; `mb_per_word_drive`: by any program from the same SSDs |
| `batches.csv` | one batch on one machine | the raw lines behind `per-machine.csv`. `mb_drive` of the first batch of a run also has what was read while loading |
| `one-machine.csv` | one text on A alone | `source` says "raw file" or "log book" |
| `a-alone-texts.csv` | one text on A alone, as the colleague's program wrote it | `alone2` is step 6, `alone3` step 13 (`on` and `off`: the switch of the cure), `alone4-on` rounds 1 and 2 of step 16, `alone4-r34` rounds 3 and 4 |
| `a-alone-batches.csv` | one batch of these runs | with the seconds since the start of the run. Texts are numbered in the order lighthouse, hello, sea, python, cable, and go on counting in the second round |
| `a-alone-guesses.txt` | the printed output of step 22: as often right as DSpark, with exact shares | |
| `a-alone-guesses-dice-void.txt` | the same before, with dice | **void** in the column "as often right as DSpark was"; the others are the rows "every guess right" and "every guess wrong" of step 22 |
| `checks.csv` | one comparison of scores with the whole model | |
| `cure-bit-for-bit.csv` | one run of one part, with or without the cure | |
| `drives.csv` | one SSD, in one state | |
| `mapped-readers.txt` | the printed output of `mapped.py` on B's SSD with 1, 2 and 8 readers, two rounds | milliseconds and GB/s for 1, 2 and 4 missing experts |
| `mapped-slow-ssd-1.txt`, `mapped-slow-ssd-2.txt` | the printed output of `mapped.py` on A's slow SSD, two runs | milliseconds and GB/s for 1, 2 and 4 missing experts |
| `predictions.csv` | one question, two predictions, and what came | |
| `answers.csv` | every text that was written | |
| `long-text.txt` | the long text of step 23 | |

Sizes for B are those we asked for. llama.cpp made a little less of them: 3,600 became 3,553 MiB, and 14,336 became 14,304.

## Thanks

The full list is in [CREDITS.md](CREDITS.md). This report rests on these:

| What | Who | Licence |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp), with its expert cache, RAM tier and direct reader | The ggml authors | MIT |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and, in files 44 to 46 of the same page, DSpark ([paper](https://arxiv.org/abs/2607.05147)) | DeepSeek | MIT |
| [The 4-bit edition AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | AtomicChat | MIT |
| [The 2-bit edition GSQ-RCO IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | DASLab, Institute of Science and Technology Austria | MIT |
| [DSpark in 2 bits, MRE IQ2_XXS](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE) | MicaQuant | MIT |

The mapping brake and its cure were found together: Alder doubted a number, a colleague found the reason and wrote the patch, and
the readers found the missing lock. The makers of Strata had known the same brake since October 2026 at the latest (step 13). The patches change lines of llama.cpp and stay under its MIT licence.
