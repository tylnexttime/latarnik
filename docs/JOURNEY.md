# The journey: two days and 31 predictions

This is the story of Latarnik, from the first question on 1 January 2027 to the same time on the next day (24 hours, on two calendar days), in the order in which
it happened. We wrote down what we expected before we measured. So you can see how often we were wrong: in [all 31
predictions](#all-31-predictions) and in [our mistakes](#our-mistakes).

Three took part: **Chris Tyl**, whose idea it was, **Alder**, an AI collaborator who wrote the program, and **a colleague**, who
measured with us and found the most surprising thing of the two days. Every condition of the first day is in
[RESULTS.md](RESULTS.md), and the DeepSeek runs of the second day are in [DEEPSEEK.md](DEEPSEEK.md), step by step.

**Words we use.** A *word* is a token, a *block* is a layer of the model. Models with *experts* use only a few of these small
parts of a block for each word. *Plain* means without guessing. Speeds are words per second while writing. We count the time in
hours from the first question, so "hour 1" is the first hour after it.

| | The machines |
|---|---|
| A | laptop, RTX 4090 Laptop GPU with 16 GB, 32 GB RAM, two SSDs, one about twice as fast as the other for small pieces |
| B | laptop, a card with 8 GB, one generation newer than A's, 32 GB RAM, one fast SSD |
| C | old desktop, GTX 1070 with 8 GB, Core i7-3820 from 2012, 26 GB RAM, Linux |

They share an ordinary gigabit network at home.

## Where it ended

| Model | Strongest laptop (A) alone, at its best with llama.cpp | Several machines | |
|---|---|---|---|
| 33B without experts, 20.8 GB | 7.0 to 7.1; 11.7 and 26.4 on two code tasks (mean of two runs, the better of two settings) | three: 20.6 to 24.4; 51.5 and 74.3 (median of three) | 2.8x to 4.4x |
| Swift 1.5 by UkisAI, a fine-tune of Qwen3.8-Flash-Next, 2 bits, 68 GB | 7.7 to 15.5 (one run; measured before we knew the cure of part 7) | two: 21.5 to 29.3 (one run) | 1.9x to 3.8x against llama.cpp; **none shown against Strata**, which alone wrote 19 to 36, depending on the day |
| DeepSeek V4.1 Flash, 4 bits, 433 GB | 2.0 to 2.4 (the best of four rounds, with the cure) | two: 3.0 to 3.4 (mean of two rounds, with the cure) | 1.4x to 1.5x |
| DeepSeek V4.1 Flash, 2 bits, 138.8 GB without its lookup table | 4.8 to 5.7 (the best of three runs, with the cure) | three, and the third one only guesses: 10.4 to 11.2 (mean of two rounds, with the cure); two without guesses: 6.7 to 7.5 | 1.9x to 2.3x; two: 1.3x to 1.4x |

For DeepSeek at 2 bits we did not search for a better setting of A alone, and half of its blocks lay on the slower SSD. So these
factors are upper limits.

## 1. The question (1 January)

Chris had seen videos in which old TV boxes shared one small model, and asked: could our three computers do that with a model that
is too big for each of them? Two more questions followed within the hour. Can we beat llama.cpp's own way, its RPC mode? And why
should the work be shared evenly? The laptops, Chris said, can keep rarely used parts in RAM or on their SSDs, and the old desktop
can do the slower thinking. That is a good description of what ran a day later.

We began with RPC mode itself: a 26B model with experts (11.4 GB) over B and C. It wrote 49.6 words per second, and B alone 46.6:
a tie within the noise. Alder then believed that the scores sent back over the cable were the cost, and that with the far card
first it would reach 80 to 90. It reached 50.1. A trip takes only 4 to 7% of the time, as we measured later. The cost is that in a
plain split **only one machine works at a time**.

## 2. Our own engine (hours 1 and 2)

So both should work at once: while one still checks a word, the other computes the next ones, which are guessed. We cut a 4B model
into two halves, and together they gave exactly the scores of the whole (48 of 48 words, difference 0.0).

The first guesser only copied from earlier text, and the overlap brought nothing: 129.7 against 131.8 when the machines took
turns. With a small model (0.6B) as the guesser it was 4 to 19% faster than taking turns. (Part of these numbers was read from the
screen. Their files were never written.)

Then three reviewers read our claims. Two of them were wrong (see [the mistakes](#our-mistakes)). We tuned RPC properly and
played again. An uneven split made things slower, because the laptop with more blocks also ran the guesser. Chris was right about
sharing unevenly. We had not counted **all** the work.

Result with one fixed setting, against RPC at the best of 13: four wins, one tie, two small losses. Without guessing RPC was
faster, about 65 against 52. And this model fits on one card, so a second machine is hardly worth it: on a story both together
were 17% slower than B alone.

## 3. A model that does not fit (hours 2 to 4)

Next came a 33B of 15.9 GB over A and B. Alder predicted a tie with A alone. It was 25.6 against 20, +27% after long prompts
(1,472 words; the two machines also had one of 1,449): A needed 30 ms per word, and Alder had guessed 40.

Then the corrections came. On short prompts A alone is quicker, so there the gain was 10%. And the first comparison with A alone
*and a guesser* was void: llama.cpp had refused the small model because its word list has another length, said so only in the log,
and ran without it. The repaired comparison gave 1.08x to 1.72x.

## 4. The third machine (hours 6 to 8)

Chris wanted it public, and with all three machines. The name was settled in the same minutes: *Latarnik*, Polish for a lighthouse
keeper.

The same 33B with finer numbers is 20.8 GB. A alone wrote 7.1, A and B together 18.4 to 19.3. With C computing eight blocks it
became *slower*, 16.0, as predicted. C only made room for the guesser on B.

Chris's thought about uneven work led to the next question: why should the slow machine compute at all? So C got no block of the model
and only guessed. That was
better on five of seven tasks. One early test showed 430 words per second, which cannot be: the guesser had kept the last text,
and the same question came twice.

The same evening we gave RPC mode this model too. Without guessing it was as fast as we are (19.0 to 19.3), and on code editing
faster (83.7 against 74.3). On the other six tasks we were 8 to 28% ahead. Most of the gain comes from using a second card at all,
whoever does it.

Version 0.1.0 was public that evening.

## 5. Models with experts (hours 8 and 9, and the next morning)

Chris asked for something too large for any of the machines. We took Swift 1.5 by UkisAI, a fine-tune of Qwen3.8-Flash-Next
(68 GB). It passes four streams from block to block where others pass one, so the colleague wrote a small patch for llama.cpp. We
had predicted 10 to 20 words per second. Two machines wrote 27.4 to 30.2, and A alone 7.7 to 14.7 at its best: in two machines all
the experts fit into memory, and nothing waits for an SSD.

But both sides had seen these texts before. New ones gave 15.2 to 20.7, only 1.1x to 1.6x. So the program now reads all experts
into RAM before the first word. The first test of that tested nothing (see [the mistakes](#our-mistakes)). The second, with three
new sealed texts, gave 21.5, 29.3 and 29.1, against 11.5, 15.5 and 7.7 on A alone, which had met them once before.

Were the words right? Both parts on one card chose the same word as the whole model at 1,419 of 1,419 places. And a planner, which
measures the machines and calculates where to cut, passed its first test: for the larger 33B on three machines it promised 14.7,
and they wrote 15.0 (A alone: 7.1).

## 6. DeepSeek, "quant 4" (hours 8 to 19)

In the evening Chris proposed to go bold: DeepSeek V4.1 Flash in "quant 4", 433 GB, and a whole day to tune it. The old desktop
would be "the trickiest machine in the cluster". One word needs 240 experts of 18.8 MB, so 4.5 GB. Less than a third of all
experts fit into our memory, and the rest must come from SSDs. Alder predicted 1 to 2 words per second.

In the night we cut the model into one file per block. So moving the cut means writing a few new numbers, not copying 150 GB.

First we proved the cut on one card: 64 of 64 words the same, difference 0. Then over two laptops: again 64 of 64, and a middle
difference of 0.16, where a control with a fault made on purpose gave 1.30. That is eight times as much, and our own rule asks for
ten, so this check did not pass it ([all five checks](DEEPSEEK.md#are-the-words-right)). Two different cards do not round alike. The
first three long texts ran at 1.36 to 1.49.

Then we changed one thing at a time. More RAM for experts on A: about 11% less to read, as predicted. A's blocks spread over both
SSDs, so that both read at once: 1.8 to 2.05. Two blocks for C: no gain, as predicted, and four of the five texts were 3 to 11%
slower. A patch that lets llama.cpp read from both drives side by side: only 3 to 4% faster, where we had expected 7 to 14%, but
the first word came a fifth sooner. A alone, with blocks on both SSDs, wrote 1.15 to 1.31. All these runs still had the brake of
the next part.

## 7. Two bits, and a brake in Windows (hours 19 to 21)

The 2-bit edition reads less than half the bytes per word. We expected 4.0 to 4.2 and got 3.1. A alone, also without the cure
below, wrote the same later (3.06), so in this setting the second laptop brought nothing. Alder told the colleague that 180
of A's 267 ms per word had nothing to do with the SSD. That was a guess. A calculation over 198 words said nearly the opposite:
about 180 ms *were* the SSD, because the small pieces came from A's slower drive. With the blocks on the fast one, the cut moved
from block 27 to 20, and more RAM for experts on B, it was 5.6. Then 25% more room for experts on A's card brought nothing.

In the same minutes the colleague found this: **on Windows, reading a file past the system's cache takes 1.5 to 2.4 times as
long while the same file is also mapped into memory.** llama.cpp does both with its model files, for as long as it runs. If
nothing was read through the mapping, closing it is enough. If at least one page was read through it, every ordinary handle that
stays open keeps the slow way. An ordinary read through an ordinary handle does the same, for as long as that handle is open.
llama.cpp always reads pages while loading, so the cure has to release the mapping *and* close the handles. The colleague wrote
[that patch](../patches). It was found together: Alder had doubted the first number for the fast drive, and readers of the patch
found a missing lock. The speed comes back only with the switch `LLAMA_MOE_CACHE_UNMAP=1`, on Windows, with direct reading on,
and with no experts pinned in place. Later we read in the source of [Strata](https://github.com/Niko1221/Strata) that its makers had known the same brake and the same cure since October 2026 at the latest, and its cause:
Windows then serves such reads of a file one at a time ([step 13](DEEPSEEK.md#step-13-the-mapping-brake-of-windows-the-cure-and-the-honest-bar)). We have measured the effect on three NVMe drives in two Windows 11 laptops, not more. On
Linux the patch does nothing, and we have not measured whether Linux has such an effect at all.

With the patch every output stayed the same bit for bit (140 of 140 on A, 74 of 74 on B), and a word came about a fifth sooner on
each.

Then came the most honest number of the morning. **A alone, with the cure, wrote 5.34 on our sea text. Two laptops without it had
written 5.55.** So the cure brought one laptop nearly as much as a second laptop: 1.7x to 1.8x. With the cure on both, two laptops
wrote 7.3, which is 1.3x to 1.4x A alone.

## 8. Back to four bits, and heat (hours 22 and 23)

All 4-bit numbers of the morning had been made with the brake on, so we measured again. A alone: 2.0 to 2.4 while its slower SSD
was quick, and 1.4 to 1.6 while it was slow. We suspected heat, but that drive was slow at 49 degrees and quick at 62. We do not
know the reason. Two laptops: 3.0 to 3.4, with slow phases of that drive in both rounds.

Even without guessing the fast SSD went from 53 to 80 °C in five minutes. Then we tried guessing at 4 bits. **The fast SSD went
from 66 to 86 °C in four minutes, and we broke off.** If you try something like this, watch your drives. The speeds of that run
do not count. But all 204 finished words had the same scores as without guessing, and 196 of them had been guessed.

## 9. One word ahead (hours 21 to 24)

In the 2-bit chain A and B each need about 70 ms, one after the other. If somebody guesses the next word, A can already work on it
while B computes this one. llama.cpp can take back exactly one batch of this model, so one guessed word may be on its way, and not
more.

First we measured the limits. With every guess right: 12.4 to 15.3 words per second, where 11.8 had been predicted. With every
guess wrong: 7.0 to 8.7, *faster* than without guessing. That was suspicious: our "wrong" word was one of the next seven true
words in 236 of 261 places, so it fetched experts that were needed soon. With words from another text it was 6.7 to 8.0, the same
as without guessing. In this chain a wrong guess cost no time on these short texts, because A would only have waited. (On a longer
text it was 6% slower, one run each, which may be chance. And A's SSD works more.)

The guesser is DSpark, a small model made for this DeepSeek, 4.14 GB in its 2-bit edition. It runs on the GTX 1070, its guess is
there 20 ms after the question, and 69% of the guesses were right on these five short texts. **Three machines wrote between 10.4
and 11.2 words per second**, about twice A alone at its best. The scores of all 266 words were the same as without guessing, in
both rounds. So "the trickiest machine" had found its work: it does not carry the model, it thinks ahead.

## 10. The bar, and a long text (hour 24)

Could A do the same alone? The colleague measured it with free guesses, as often right as DSpark's, and A alone gained nothing.
Against its best numbers of the day it lost 1 to 17%. Against its runs of the same hour it was between 13% slower and 20% faster,
and plain runs of one text differ as much (4.76, 4.16, 3.69). Wrong guesses cost it almost half the speed.

| 2-bit edition, 64 words, all with the cure | sea | Python | cable | lighthouse |
|---|---|---|---|---|
| **A alone, its best of the day, plain** (the best of three runs, hour 21) | **5.34** | **4.76** | **5.52** | **5.69** |
| A alone, plain, in the hour of the next three rows (mean of two) | 5.14 | 3.93 | 4.90 | 5.08 |
| A alone, free guesses, as often right as DSpark (one run) | 4.45 | 4.72 | 5.04 | 5.27 |
| A alone, every guess right (one run) | 6.65 | 5.51 | 6.68 | 7.11 |
| A alone, every guess wrong (one run) | 3.02 | 2.45 | 3.20 | 2.92 |
| A and B, plain (mean of two) | 7.49 | 6.70 | 7.09 | 7.47 |
| A and B, every guess wrong (one run) | 7.96 | 6.69 | 7.64 | 7.81 |
| A and B, every guess right (one run) | 14.05 | 12.43 | 13.77 | 15.34 |
| **A, B and C with DSpark** (mean of two) | **10.74** | **10.75** | **10.44** | **11.15** |
| against A alone at its best | 2.0x | 2.3x | 1.9x | 2.0x |

The texts are: why the sea is salty, a Python function, a story about a cable between two houses, and how a lighthouse works. A
fifth, "Say hello", ends after 10 to 12 words and is too short for a speed.

Last came a longer text, one run each: 889 words read, 128 written. First word after 46 seconds, then 11.35 with DSpark and 7.70
without. A alone wrote 3.8, and its first word came after 209 seconds, in a run that also saved scores and was not made for speed,
and we did not note whether the cure was on. Of the same text, cut after 490 words, three machines wrote 10.57 and two without
guesses 8.08: here only 30 of DSpark's 61 guesses were right, and one text cannot say why. With and without guessing every score
was the same. Against A alone, 418 of 424 places had the same best word. The texts parted
after word 94, where the first two choices were 0.03 apart.

At the very end the colleague built the patch alone on the official source, as we publish it, and compared it with the official
library: 140 of 140 outputs the same bit for bit, and 55.8 ms per word with the switch on, 77.9 with it off, 83.1 with the official
library (A's 20 blocks, one run each).

Two lines of the program became one after that, version 0.3.0. It wrote the five texts twice more over both laptops, with the same
scores to the last bit and at the same speed ([step 24](DEEPSEEK.md#step-24-version-030-itself)).

## The DeepSeek morning in one table

The sea text, 64 words. Two numbers are two rounds; one number is one run.

| Edition | What we changed | A alone | Several machines |
|---|---|---|---|
| 4 bits | first run, cut at block 27 | | 1.46 |
| 4 bits | more RAM for experts on A | 1.09 | 1.62 |
| 4 bits | A reads from both SSDs at once; lookup table moved from a USB drive to an SSD | 1.31 (32 of 40 blocks spread) | 2.02 |
| 4 bits | C computes two blocks | | 1.95 (three machines) |
| 4 bits | reader for two drives | | 2.10 |
| 4 bits | the cure; most of A's blocks on the fast SSD; more RAM for experts on both | 2.23, 2.10 (slower SSD quick); 1.38, 1.63 (slow) | 3.19, 2.95 |
| 2 bits | first run, cut at 27 | 3.06 (half of its blocks on the fast SSD) | 3.06 |
| 2 bits | A's blocks on the fast SSD, cut at 20, more RAM for experts on B | 3.06 | 5.55 |
| 2 bits | more room for experts on A's card | | 5.47, 5.50 |
| 2 bits | **the cure** | **5.34** | **7.18, 7.34** |
| 2 bits | more RAM for experts on A | | 7.27, 7.38 |
| 2 bits | one word ahead, DSpark on C | 5.34 plain, 4.45 with guesses | **10.65, 10.83** (three machines) |

An empty cell means: not measured with that setting.

## All 31 predictions

For P4, P5 and everything from P10 on, our private version history shows that Alder's prediction was stored before the run (in P23
only its first form, 7.7). P1 to P3 and P6 to P9 were stored together with their results, and so were the two without a number.
There you have only our word. The hours are from our notes. The colleague's numbers came as messages. They are in the history
before the run for P11, P17, P18, P20, P22, P27 and P29, and together with the result for the others. Numbers are words per second
unless something else is said. For DeepSeek they are the sea text and the cable text. "Close" means within about 10%.

| No. | Hour | Who | Predicted | Came out | Verdict |
|---|---|---|---|---|---|
| P1 | 1 | Alder | 26B over B and C with RPC: 32 to 42, faster than B alone | 49.6, against 46.6 | wrong: too low, and only a tie |
| P2 | 1 | Alder | far card first: 80 to 90 on the 26B, 57 to 61 on a 4B | 50.1 and 62.8 | wrong |
| P3 | 1 | Alder | overlap with a small guesser: 20% faster than taking turns | 4 to 19% | wrong: too high |
| P4 | 2 | Alder | rematch with RPC: 10% ahead on summary and story, ahead on 3 of 4 new tasks; uneven split +8% | +10% on summary, tie on story; 1 of 4; uneven split slower | wrong, but for the summary |
| P5 | 2 | Alder | with longer copied pieces: 4 wins, 3 ties | 4 wins, 1 tie, 2 losses (6 and 7%) | partly |
| P6 | 2 | Alder | 33B, 15.9 GB, over A and B: 17 to 20 plain; 1.3x A alone over six minutes; copying at least 2x on code | 25.6; 1.26x; 3.9x | partly: too low, just missed, right |
| P7 | 3 | Alder | with a 3B guessing: code and SQL 4x plain, summary and plan +15 to 30%, the rest -3 to +10% | 4.8x and 2.8x; +26% and +5%; -2 to +10% | partly: five of seven |
| P8 | 6 | Alder | 33B, 20.8 GB: two machines 15 to 18; three 13 to 15; with the guesser over 50 on code | 18.4 to 19.3; 16.0 to 16.1; 70.1 | right, a little low |
| P9 | 7 | Alder | RPC on it: plain 19 to 21, copying on code 50 to 70; a near tie with us on story, e-mail, plan | 19.0 to 19.3; 83.7; we lead by 8 to 14% there, and lose on code | partly |
| P10 | 8 | Alder | DeepSeek: 1 to 2 with 4 bits, 5 to 10 with 2 bits | first runs 1.4 to 1.5 and 2.7 to 3.5; by hour 21 the 2-bit edition made 6.2 to 7.8 | partly |
| P11 | 8 | Alder 14, later 10 to 17; the colleague 12 to 20 | Flash-Next on two machines | known texts 27.4 to 30.2; new texts 15.2 to 20.7 | wrong: too low; about right for new texts |
| P12 | 9 | Alder 24 to 29; the colleague 25 to 28, and 23 on one | new texts after a warm-up | 11.7, 12.0, 22.2: the warm-up had not run | not tested |
| P13 | 18 | Alder 1.0 to 1.5, best guess 1.2; the colleague 1.6 | DeepSeek, 4 bits, A and B | 1.36 to 1.49 | partly: the range held, both numbers missed |
| | 18 | Alder 1.6; the colleague 1.55; both 12% less from the SSD | more RAM for experts on A | 1.62, 1.65; 11 to 12% less on the three longer texts | right |
| P14 | 18 | Alder 1.8; the colleague 1.7 | A reads from two drives | 2.02, 2.05 | wrong: too low |
| P15 | 18 | Alder | two blocks for C: no gain, 1.95 to 2.05 | 1.95, 2.06 | right |
| P16 | 18 | Alder 2.3; the colleague 2.2 | reader for two drives | 2.10, 2.11 | wrong: too high |
| P17 | 19 | Alder 24 to 29; the colleague 24 to 28 | Flash-Next, three sealed texts, warm-up repaired | 21.5, 29.3, 29.1 | wrong by our rule: one was under 22 |
| P18 | 19 | Alder 4.2; the colleague 4.0 | DeepSeek, 2 bits, first run | 3.06, 3.24 | wrong: too high |
| P19 | 20 | Alder | cut at 14: 4.1 | replaced by P20 before the run | not tested |
| P20 | 20 | Alder 4.5; the colleague 4.3 | blocks on the fast SSD, cut at 20 | 5.55, 5.72 | wrong: too low |
| P21 | 21 | Alder 5.8 and 6.0; the colleague 5.7 and 5.9 | 25% more room for experts on A's card | 5.49, 5.62 (means) | wrong: no gain |
| P22 | 21 | Alder 6.2 and 6.3; the colleague 6.6 and 6.7 | the cure on both laptops | 7.26, 7.23 (means) | wrong: too low |
| | 21 | the colleague 4.2 with the cure, 3.5 without | A alone, 2 bits | 5.34, 5.52 with; 3.06, 3.20 without | wrong: too low with the cure, too high without |
| P23 | 21 | Alder 7.7, changed to 7.4 when the step became smaller; the colleague 7.4 | a little more RAM for experts on A | 7.33, 7.42 (means) | right, hardly more than chance |
| P24 | 21 | Alder 3.4; the colleague 3.3 | 4 bits with the cure | 3.07, 3.42 (means) | close |
| P25 | 21 | Alder | one word ahead, simulated: at most 13.0; 9.3 with half the guesses right; prose 9.5 with DSpark | 14.05, 13.77; 10.30, 9.97; 10.74, 10.44 | partly: it pays, but all numbers too low; copying alone was never run |
| P26 | 23 | Alder 3.1 plain, 4.3 all right, 2.3 all wrong; the colleague 3.1, 4.0, 2.0 | one word ahead at 4 bits | broken off at 86 °C | not tested; scores the same at 204 of 204 |
| P27 | 23 | Alder 7.3, 11.8, 6.0; the colleague 7.3, 11.5, 5.5 | the same at 2 bits | 7.49, 7.09 (means); 14.05, 13.77; 7.96, 7.64 | partly: plain right, the other two too low |
| P28 | 24 | Alder 10.0, 65% right guesses; the colleague 9.7 | DSpark on C | 10.74, 10.44 (means); 69% together, 60 and 65% on these two | close, a little low |
| P29 | 24 | both: all scores equal. Same best word as A alone at 95% of the places (Alder), 97% (the colleague) | the long text | all equal; 98.6% | right |

Seven right or close, eight partly, thirteen wrong, three not tested. Of the thirteen, five were too low, seven too high or without
the hoped gain, and one was both.

## Our mistakes

| What went wrong | How it came out | What we do now |
|---|---|---|
| We announced "best of six settings". It was five, and two result files were never written | three reviewers | results are written after every run |
| The uneven split forgot that the laptop also ran the guesser | the rematch | count all the work of a machine |
| "27% faster" was true only for long prompts; on short ones it was 10% | the colleague's measurements | each number carries its conditions |
| A comparison with a guesser was void: llama.cpp had refused it, only in the log | the log | we read the log first |
| Of six model families that we had listed as safe to cut, two were not. They would have given wrong words without an error | a check before we published | only what we have read in llama.cpp's source is allowed |
| **The guesser kept the last text:** 430 words per second | the number was impossible | it forgets; a test watches it |
| 0.1.0 did not turn strangers away while somebody was connected | found minutes after publishing | repaired in 0.1.1, six minutes later |
| **`share`, the command that spreads a block over two drives, could leave a damaged block** if it was stopped in its last step, and the quick check called the block good. Alder had told the colleague that it was safe, and it had been used | two reviewers | nothing was damaged: all 40 blocks were compared with the originals. The command now shortens the file first and checks everything |
| **The warm-up counted the same memory twice** (0.2.0). It asked for RAM that the experts already filled, and gave up | the first sealed test | 0.2.1 looks at what is missing |
| **An old copy:** in that same test A ran an older program than we believed, with a fault of its own | the same test | we compare checksums of the program first |
| Two runs were spoiled by our own work: a second run on the same machines, and a large copy on the same drive | we noticed it ourselves | both were thrown away and repeated |
| The 2-bit cut looked wrong, and so did the first comparison over two laptops. Five words at a time needed 30 places on the card, and some blocks had 18, so the processor computed them instead | the same test with two words at a time: 78 of 78 | the program refuses such a setting |
| **"180 ms are not the SSD"** was a guess | a calculation over 198 words | we calculate before we explain |
| **The false floor:** our "wrong" guesses were useful ones | it was faster than without guessing | wrong words now come from another text |
| The same for A alone: with dice, 40 guesses came out 80% right instead of 60% | the colleague counted | exact shares instead of dice |
| **Nine minutes lost:** a script had been given no texts and waited for somebody to type | no words came | it gets an empty input now, so it stops at once |
| Heat as the reason for the two speeds of one SSD | a recorder beside the run | we say that we do not know |
| We took the brake in Windows for our own find. Strata had described it and its cure in October, and a copy of that source lay on one of our disks | we read Strata's source after 0.3.0 was out | part 7 and [CREDITS.md](CREDITS.md) say who knew it first |
| Our first sentence about open files and the brake said too much | a test side by side | part 7 has the corrected one |
| Our log said that three computing machines had written the same five texts as two. It was three of five | we counted again for this page | the numbers in [DEEPSEEK.md](DEEPSEEK.md) come from the raw files, by a script |

## What this does not show

- DeepSeek is one model family. Short texts, one or two runs per cell, no steady run, and no test of how good the answers are.
- The brake was measured on three NVMe drives in two Windows 11 laptops. We know nothing about other drives or systems.
- We have not tried llama.cpp's RPC mode on DeepSeek and Flash-Next.
- Flash-Next on A alone was measured before we knew about the brake, so its factors may be too kind to us. And they hold for those three texts only: on others A alone wrote up to 18.4 with llama.cpp,
  where A and B together wrote 20.7, and 9.9 to 19.3 with an older patched llama.cpp of ours (Marian, October 2026).
- **Other engines.** In October and November 2026 the colleague had measured Strata, an engine for one computer that was built for this very model, on A alone with the same file of Flash-Next: 19 to 36
  words per second, about as fast as our two laptops, faster on one day and slower on another. By default it leaves out some experts that are not in memory. Alder had measured it too, on B alone
  with a smaller file: 12. Both of us had forgotten it, and this page nearly went out with the sentence that we had never measured it. Chris remembered, and then
  asked both of us to search our memories and archives for more. That brought the faster runs of A alone into the point above. On DeepSeek we have measured neither Strata nor Magnitude.
- Guessing at 4 bits is not finished, because of the heat.

## What surprised us

1. **A wrong guess can cost no time.** On one machine it costs almost half the speed. In a chain the first machine would only wait.
2. **The best single step was to take something away.** Releasing the files brought A alone nearly as much as a second laptop.
3. **The oldest card has the best job.** As a calculator the GTX 1070 brought nothing or made things slower. As a guesser it took
   DeepSeek from about 7 to over 10.
4. **The network hardly matters** as long as the model is cut between blocks.
5. **We guess badly.** Thirteen of 31 were wrong. But each wrong number made us look for the reason, and that is how we found the
   slow drive.

## What we would do next

- Cool the drives, then finish guessing at 4 bits and do a steady run.
- Measure RPC mode on both large models, Flash-Next on A alone with the cure, and Strata and Magnitude on DeepSeek.
- Look for a guesser that is right more often: on the sea text perfect guesses would give 14 instead of 10.7. Two guessed words at
  once would not pay. By our calculation the second would have to be right in about 78% of the cases, and from published figures we
  worked out 57 to 68%.
- Teach the planner about SSDs and about a guesser on a machine of its own.
- Test the quality of the answers, and longer texts.

Another old computer would hardly make DeepSeek faster here: C with two blocks brought nothing, and one guesser is enough.

## Thanks

The full list is in [CREDITS.md](CREDITS.md). Licences as the pages stated them on 2 January 2027:

| What | Who | Licence |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp), which does all the computing | the ggml authors | MIT |
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek | MIT |
| [the 4-bit edition, AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | AtomicChat | MIT |
| [the 2-bit edition, GSQ-RCO IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | ISTA-DASLab | MIT |
| [the 2-bit DSpark guesser](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE), after the [DSpark paper](https://arxiv.org/abs/2607.05147) | MicaQuant | MIT |
| [Swift 1.5, a fine-tune of Qwen3.8-Flash-Next](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | ukisai, after [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Swift Open License 1.0; Qwen Community 1.0 |
| [Nanbeige4.3-33B](https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF) and its [3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) | Nanbeige; the 33B files by bartowski | Apache-2.0 |

The smaller models of the first day are named in [RESULTS.md](RESULTS.md), and the ideas that were there before us in
[RESEARCH.md](RESEARCH.md).
