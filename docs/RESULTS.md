# Results, with every condition

This page is about models that are cut into stages (`slice`, `stage`, `run`). The runs with DeepSeek-V4.1-Flash, which lies in files of one
block, have their own report: [DEEPSEEK.md](DEEPSEEK.md).

All of this was measured on 1 January 2027, except the first table of section 5 (2 January, with the commands of 0.2.1). Section 1 comes from the code in this repository (`latarnik bench`). Sections 2, 3
and 4 were measured earlier that day with the prototype: the same cutting, the same wire and the same guessing rules, before
the code was rewritten. The rest of section 5 used this repository's code of that evening, before the warm-up was built, through a small script of
our own that also switched on one setting of llama.cpp which the commands for stages do not offer.

The raw numbers behind the tables are in [`results/`](../results), the single card's included. (The folder `results/deepseek` belongs to the other report.) Not in the files, and given here
from our notes: the search for the best number of layers on A, the 19.95 and 20.1 of A alone, the speed through the relay, the
time of one guess and the search for `--ahead` and `--sure`; in section 5 the cache sizes, the check of the words, and A's
times for the warm-up and for each sealed text; and in section 6 the first sealed texts, the share of the trip and the 430 tokens per second. "Tokens per second" counts writing only, without reading the
prompt: (tokens - 1) / time from the first token to the last. llama.cpp's own figure is counted in the same way. llama.cpp
counts the output as one more layer, so it speaks of 53 where we say 52 blocks and the output.

## The machines

| | Graphics card | Processor and memory | System |
|---|---|---|---|
| A | RTX 4090 Laptop, 16 GB | i7-13700HX, 32 GB DDR5-4800 | Windows 11 |
| B, the coordinator | a laptop card, 8 GB, one generation newer than A's | 32 GB | Windows 11 |
| C | GTX 1070, 8 GB, from 2016 | i7-3820, 26 GB | Ubuntu 26.04 |

One ordinary 1 Gbps switch. Official llama.cpp release b12994 on all of them, unchanged. Only section 5 used b13880, and there B had a
library with the patch from [`patches/`](../patches).

Between B and C a small message and its answer took 0.41 ms by UDP and 0.46 to 0.49 ms by TCP (medians), 10 to 40 KB took
0.94 to 0.96 ms, and bulk data moved at 896 to 912 Mbps (`results/network-b-c.csv`).

## 1. A 33B of 20.8 GB on one, two and three machines

Nanbeige4.3-33B, Q4_K_M, dense, 52 blocks, context 2,048, greedy, llama.cpp b12994.

- **A alone:** 42 of the 53 layers on the card, which was the best of 38 to 44 (with 43 it fell from 7.1 to 2.5), 16 threads, KV
  cache in 8 bits, llama.cpp's own server. Plain, and copying with `ngram-simple`, n 3, m 64. Two runs per task. The 3B guesser
  was not tried: there was no room for it on the card.
- **Two machines:** blocks 0 to 36 on A, 37 to 51 and the output on B. KV cache in 16 bits. No room for the guesser.
- **Three machines, C computes:** 0 to 36 on A, 37 to 44 on C, 45 to 51 and the output on B, and Nanbeige4.3-3B (Q4_K_M) as the guesser on B.
  `--ahead 3 --sure 1 --copy 24 --copy-match 4`, the defaults.

Seven tasks, 128 tokens out, medians of three runs (lowest to highest):

| Task | A alone, plain | A alone, copying | Two, plain | Two, copying | Three, plain | Three, copying | Three, guessing |
|---|---|---|---|---|---|---|---|
| code-edit | 7.3 | 26.4 | 19.3 (18.9 to 19.5) | 64.7 (64.2 to 65.8) | 16.0 (15.9 to 16.1) | 50.8 (49.3 to 50.9) | 70.1 (66.2 to 71.5) |
| sql-edit | 7.1 | 11.7 | 18.4 (18.4 to 18.5) | 46.2 (45.1 to 47.9) | 16.0 (15.9 to 16.1) | 36.0 (35.6 to 36.5) | 42.5 (42.1 to 42.9) |
| summary | 7.1 | 6.7 | 18.6 (18.5 to 18.8) | 18.7 (18.7 to 19.3) | 16.0 (15.9 to 16.0) | 16.0 (15.9 to 16.1) | 25.0 (24.4 to 25.0) |
| explain | 7.1 | 6.9 | 18.5 (18.5 to 18.6) | 18.6 (18.5 to 18.9) | 16.1 (16.1 to 16.1) | 16.1 (16.0 to 16.1) | 22.8 (19.8 to 22.9) |
| plan | 7.0 | 6.8 | 19.2 (18.6 to 19.3) | 19.4 (19.0 to 19.8) | 16.0 (16.0 to 16.2) | 16.5 (16.4 to 16.5) | 20.9 (20.4 to 21.0) |
| email | 7.1 | 6.7 | 18.9 (18.8 to 19.1) | 18.9 (18.6 to 19.2) | 16.1 (15.8 to 16.2) | 15.8 (15.8 to 16.0) | 19.5 (17.9 to 19.7) |
| story | 7.1 | 7.0 | 19.2 (19.0 to 19.4) | 18.7 (18.5 to 19.2) | 16.0 (16.0 to 16.2) | 16.2 (16.1 to 16.2) | 19.5 (18.9 to 20.6) |

Long prompts, 64 tokens out, medians of three runs. A alone wrote 7.3 tokens per second, plain, after a prompt of 1,472
tokens (another text of the same length, three runs, 7.2 to 7.4; that number was given to us, the runs are not in the files).

| Machines | Prompt | Tokens in | Plain | Copying | Guessing | First token |
|---|---|---|---|---|---|---|
| Two | long-text | 1281 | 18.3 (18.2 to 19.7) | 19.0 (19.0 to 19.6) | no room | 1.2 s |
| Two | long-code | 1472 | 18.4 (18.2 to 19.0) | 18.2 (18.1 to 18.4) | no room | 1.3 s |
| Three | long-text | 1281 | 15.7 (15.6 to 15.7) | 16.1 (16.1 to 16.1) | 21.1 (20.7 to 21.3) | 2.5 s |
| Three | long-code | 1472 | 14.7 (14.7 to 14.8) | 14.6 (14.5 to 14.8) | 20.6 (20.2 to 20.7) | 2.8 s |

**The texts:** on the same machines, plain writing was the same in all three runs of every task. Between two and three machines
it was not: story and plan came out differently without any guessing, probably because another card rounds differently. (The
fingerprints are in the file.) With the guesser, 10 of 21 texts took another turn
than plain writing at some point. The token at which they parted, run by run: story 39, 91, 91; explain 98, same, same; email
105, 93, 93; plan 53, 53, 53. Copying parted from plain writing in 7 of 42 texts. We have not checked whether all of these
were near-ties between two words.

**Where the two sides differ:** the KV cache (8 bits against 16, which is a disadvantage for the machines together), and one
token of the prompt (`user` with or without a leading space; the lengths are the same).

### The GTX 1070 as a guesser

Blocks 0 to 36 on A, 37 to 51 and the output on B, as with two machines. C holds no blocks, only the 3B
(`latarnik guesser`, `--far-guesser`, otherwise the defaults). Medians of three runs (`results/33b-q4-far-guesser.csv`):

| Task | Plain | Copying | C guesses | For comparison: C computes, 3B on B |
|---|---|---|---|---|
| code-edit | 18.5 (18.5 to 18.9) | 65.5 (65.0 to 65.7) | 74.3 (73.6 to 74.6) | 70.1 |
| sql-edit | 18.5 (18.5 to 19.2) | 46.1 (45.2 to 47.0) | 51.5 (49.6 to 52.0) | 42.5 |
| summary | 18.6 (18.4 to 18.7) | 18.6 (18.6 to 18.9) | 24.4 (23.7 to 24.7) | 25.0 |
| explain | 18.5 (18.5 to 18.7) | 18.8 (18.6 to 19.0) | 22.4 (22.4 to 23.0) | 22.8 |
| plan | 18.6 (18.5 to 19.4) | 19.5 (18.9 to 20.1) | 21.8 (21.4 to 21.9) | 20.9 |
| email | 18.6 (18.6 to 19.0) | 18.5 (18.4 to 18.6) | 20.6 (20.5 to 21.2) | 19.5 |
| story | 18.6 (18.5 to 18.6) | 18.7 (18.5 to 19.1) | 21.2 (21.2 to 21.3) | 19.5 |

After long prompts (1,281 and 1,472 tokens, 64 out) it wrote 21.1 and 18.9 tokens per second, against 21.1 and 20.6 when B guessed:
the old card needs longer to read the prompt, and comes late to a short text. 7 of 21 texts took another turn than plain writing
(explain at token 98 three times, plan at 53, 107 and 53, summary once at 72).

One guess of the 3B takes about 28 ms on C and about 20 on B. (Its architecture runs its blocks twice per token, so it is slow for its
size.) We tried three other pairs of `--ahead` and `--sure` (2 and 1, 4 and 0.5, 6 and 2), two runs each. None was more than 1% better on
average. (These runs are not in the files: the same question came several times in a row, so their speeds are too high.)

### llama.cpp's RPC mode on the same model

`llama-server` and `ggml-rpc-server`, release b12994, the far one on A with its cache, context 2,048, KV cache in 16 bits, flash
attention. The prompts went in as the same token numbers that Latarnik used, except in the rows 41/12 and 37/16 plain and in one of the
four runs of 39/14 plain: there the prompt went in as text and had one token more. "39/14" are the shares of the 53 layers on A and B.
For the three-machine rows, and for the row with the 3B on C, a second RPC server ran on C behind `bench/relay.c`. Medians
(`results/33b-q4-rpc.csv`):

| Setting | code-edit | sql-edit | summary | explain | plan | email | story | Runs |
|---|---|---|---|---|---|---|---|---|
| two machines, split 39/14, plain | 19.1 | 19.0 | 19.0 | 19.0 | 19.0 | 19.0 | 19.3 | 4 |
| two machines, split 41/12, plain | 16.4 | 16.5 | 16.4 | 16.6 | 16.5 | 16.5 | 16.5 | 1 |
| two machines, split 37/16, plain | 18.6 | 18.9 | 18.3 | 19.2 | 19.0 | 18.8 | 18.2 | 1 |
| three machines, 37/8/8, copying n 4 m 32, 3B on B, 3 ahead | 46.8 | 30.8 | 16.8 | 13.6 | 11.2 | 10.7 | 11.2 | 3 |
| two machines, 37/16, copying n 4 m 32, 3B on C, 3 ahead | 35.7 | 24.6 | 10.8 | 9.5 | 8.0 | 7.5 | 7.1 | 3 |
| two machines, split 39/14, copying n 3 m 64 | 83.7 | 44.3 | 18.0 | 19.0 | 18.9 | 18.8 | 18.5 | 3 |
| three machines, 37/8/8, copying n 4 m 32, 3B on B, 3 ahead, p-min 0.75 | 43.3 | 31.0 | 14.2 | 12.4 | 12.6 | 11.5 | 11.2 | 2 |
| three machines, 37/8/8, copying n 8 m 32, 3B on B, 6 ahead, p-min 0.65 | 39.1 | 31.6 | 16.4 | 12.9 | 12.3 | 10.5 | 11.3 | 2 |

llama.cpp refuses this 3B as a guesser, because its word list is shorter by 768 empty entries, and says so only in the log. We gave
it a copy with the empty entries added, which writes the same words. Latarnik in the tables above had the unchanged file.

An earlier series of the setting that copies 64 had one token more in its prompt. It wrote 62.6 to 64.9 on code-edit, with the same text
as plain writing. We repeated it with Latarnik's own token numbers, and only the repeat is in the table; there its text on code-edit is
another one than in plain writing.

We did not try `--backend-sampling` here. On the 4B it made plain RPC 2 to 4% faster (0.3 to 0.7 ms per token). On this model that would
be about 1%.

### The three sides in one table

Tokens per second, seven tasks, 128 tokens out. "RPC" is its best setting for each task, and always one of those on two machines without
the 3B. "Latarnik" is one setting for everything, with the GTX 1070 as the guesser.

| Task | A alone, its best | RPC, best of eight settings | Latarnik | Against A alone | Against RPC |
|---|---|---|---|---|---|
| code-edit | 26.4 | **83.7** | 74.3 | 2.8x | -11% |
| sql-edit | 11.7 | 44.3 | **51.5** | 4.4x | +16% |
| summary | 7.1 | 19.0 | **24.4** | 3.4x | +28% |
| explain | 7.1 | 19.2 | **22.4** | 3.1x | +17% |
| plan | 7.0 | 19.0 | **21.8** | 3.1x | +14% |
| email | 7.1 | 19.0 | **20.6** | 2.9x | +8% |
| story | 7.1 | 19.3 | **21.2** | 3.0x | +10% |

- **With the 3B as a guesser RPC became slower** (7 to 11 on a story), because there every machine waits for every guess.
- **On code-edit RPC was faster than we are.** It copies up to 64 tokens at a time and we copy 24, which may be one reason; we have not tried
  64. In those runs it also wrote another text than in its plain runs.
- **Without any guessing** Latarnik writes 18.5 to 18.6 tokens per second here, and RPC 19.0 to 19.3.

What this means: splitting the model over two cards brings most of the gain, whoever does it. Taking turns with a guesser on other
machines costs more than it brings. Overlapping the work is what makes the guesser pay, and it is the part that Latarnik adds.

## 2. The same model at 15.9 GB, on A and B

Nanbeige4.3-33B, Q3_K_M, 15.9 GB, dense, 52 blocks. Blocks 0 to 48 on A, 49 to 51 and the output on B. Context 2,048,
greedy.

### Without guessing

| | A alone, its best setting | A and B |
|---|---|---|
| 1,472 tokens in, 64 out | 19.95 | 25.6 (six runs, 25.4 to 26.0; two prompts of 1,472 and 1,449 tokens, not published: any text of that length will do) |
| steady, without a break | 20.1 (318 seconds of writing, at a power limit of 150 W) | 25.4 (six minutes, 37 texts, 9,132 tokens, 25.0 to 26.4) |
| seven short prompts (35 to 291 tokens), 128 out | 23.0 to 23.5 | 25.5 to 25.8 |

A alone writes best with 51 of its 53 layers on the card and the KV cache in 8 bits. A and B used 16 bits, which is a
disadvantage for the two machines.

### With guessing on both sides

128 tokens out. One card: two series, three runs per task in the first and two in the second, and the best median counts; two
machines: median of three. For A alone, a colleague tried plain writing;
copying in three settings (`ngram-simple` with n/m of 8/32, 4/48 and 3/64); the small model on the card, with 42 layers of
the big one left there, in three draft settings; and the small model on the processor, once. The best for each task counts.
`ngram-mod` was left out because it remembers between requests. For A and B there is **one** setting for all tasks, fixed beforehand on three of the seven: Nanbeige4.3-3B (Q4_K_M) on B, `--ahead 3
--sure 1 --copy 24`.

| Task | A alone, best | Which setting | A and B, plain | A and B, guessing (lowest to highest) | Guessing, against A alone |
|---|---|---|---|---|---|
| sql-edit | 42.2 | copying | 25.5 | **72.6** (72.3 to 72.8) | 1.72x |
| summary | 23.4 | plain | 25.6 | **32.3** (32.3 to 32.3) | 1.38x |
| code-edit | 96.5 | copying | 25.5 | **122.5** (122.3 to 126.1) | 1.27x |
| explain | 23.1 | plain | 25.8 | **28.4** (28.2 to 28.5) | 1.23x |
| plan | 23.1 | plain | 25.7 | **27.1** (26.7 to 27.2) | 1.17x |
| email | 23.1 | plain | **25.7** | 25.2 (25.2 to 25.7) | 1.09x |
| story | 23.3 | plain | **25.7** | 25.1 (24.8 to 25.3) | 1.08x |

**The texts:** 7 of the 21 guessing runs took another turn than plain writing at some point: story (3 of 3, at token 14),
plan (2), email (1) and explain (1). On story, explain, plan and email the same setting did not always give the same text. We have
not checked whether all of these were near-ties.

On e-mail and story our own plain mode is a little faster than guessing. On A alone the small model on the card
made things slower: 22 to 29 on code-edit, 3.6 to 8.4 on story, because it pushed nine more layers of the big model to the
processor.

**Where the two sides differ:** the KV cache (8 bits against 16), and one token of the prompt (`user` with or without a
leading space; the lengths are the same). The one-card runs used llama.cpp's own server. Nothing in Latarnik's guessers
is kept from one run to the next, and the first rounds are as fast as the later ones.

## 3. A 4B on B and C, against llama.cpp's RPC mode

[Privoid-Redact-4B](https://huggingface.co/Privoid-ai/Privoid-Redact-4B-GGUF), a fine-tune of Qwen3-4B-Instruct-2507, Q4_K_M, 2.5 GB (the original has the same size and shape). It fits on either card, so this is a test of engines and not a
reason to use two machines. Latarnik: 18 blocks each. RPC: the same two cards, the far one first, split 14 to 23. Both used Qwen3-0.6B (Q8_0) on B as the guesser.

Thirteen settings of llama.cpp were tried on three tasks (`results/4b-rpc-tuning.csv`). The best three were then run on all
seven, each in turns with Latarnik in one fixed setting (`--ahead 4 --sure 0 --copy 24`), five rounds, 160 tokens out,
context 4,096. RPC was reached through `bench/relay.c`, which left the round trips unchanged and lowered the speed towards
the far machine from 896 to 741 Mbps.

| Task | RPC, best of the three | Latarnik (median of 15) | |
|---|---|---|---|
| sql-edit | 131.4 | **154.5** | +18% |
| code-edit | 142.5 | **165.1** | +16% |
| summary | 63.9 | **71.3** | +12% |
| plan | 65.2 | **70.7** | +8% |
| story | 65.2 | 66.4 | +2%, a tie |
| email | **65.4** | 61.6 | -6% |
| explain | **65.3** | 60.9 | -7% |

Without guessing RPC is faster than we are (about 65 against 52). That is the price of the probe block and of our simple
loop, and it shows wherever guessing does not help. B alone, at the best of only three settings (two runs each, and without the
copy setting that turned out best over RPC), wrote 139, 73 and 80 tokens per second on code-edit, summary and story
(`results/4b-one-card-and-plain.csv`). So two machines were 19% faster, 3% slower and 17% slower than the better card.

### The thirteen settings

All with `--rpc FAR -dev RPC0,CUDA0 -ngl 99 -c 4096 -np 1 --cache-ram 0 -fit off`, and the guesser with `-md ... -ngld 99 -devd CUDA0`.

| Name | Settings |
|---|---|
| `u_plain` | `-ts 14/23` |
| `u_plain_bs` | `-ts 14/23 --backend-sampling` |
| `e_d3_bs` | `-ts 18/19 --spec-draft-n-max 3 --spec-type draft-simple --backend-sampling` |
| `u_d3` | `-ts 14/23 --spec-draft-n-max 3 --spec-type draft-simple` |
| `u_d2` | `-ts 14/23 --spec-draft-n-max 2 --spec-type draft-simple` |
| `u_d4` | `-ts 14/23 --spec-draft-n-max 4 --spec-type draft-simple` |
| `u_d6_p5` | `-ts 14/23 --spec-draft-n-max 6 --spec-draft-p-min 0.5 --spec-type draft-simple` |
| `u_d8_p65` | `-ts 14/23 --spec-draft-n-max 8 --spec-draft-p-min 0.65 --spec-type draft-simple` |
| `u_d8_p8` | `-ts 14/23 --spec-draft-n-max 8 --spec-draft-p-min 0.8 --spec-type draft-simple` |
| `u_d3_n4m16` | `-ts 14/23 --spec-draft-n-max 3 --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16 --spec-type ngram-simple,draft-simple` |
| `u_d3_n4m32` | `-ts 14/23 --spec-draft-n-max 3 --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 32 --spec-type ngram-simple,draft-simple` |
| `u_d6_p5_n4m16` | `-ts 14/23 --spec-draft-n-max 6 --spec-draft-p-min 0.5 --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16 --spec-type ngram-simple,draft-simple` |
| `u_d6_p65_n8m32` | `-ts 14/23 --spec-draft-n-max 6 --spec-draft-p-min 0.65 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 32 --spec-type ngram-simple,draft-simple` |

## 4. A 26B with experts, on B and C: no gain

Gemma 4 26B A4B, IQ3_XXS, 11.4 GB, too big for either of the two cards. B alone, with the experts of 12 blocks in RAM, wrote
46.6 tokens per second (`llama-bench`, 64 tokens). llama.cpp's RPC mode over both cards wrote 49.6 and 50.1. Our prototype wrote
42.0 to 45.2 without guessing. With copying it reached 84 to 85 on code-edit when the machines took turns, and 74 to 76 with the
overlap that Latarnik uses; we did not measure copying on B alone. On summary and story copying fell to 35 to 40 either way. The
small guesser was not tried. All runs are in `results/26b-with-experts.csv`. The same file shows the cliff: with the experts of
10 blocks in RAM instead of 12, B alone fell from 47 to 9.

## 5. A 68 GB model with experts, on A and B

Swift 1.5 by UkisAI, a fine-tune of Qwen3.8-Flash-Next, IQ2_XS
([source](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)): 48 blocks, 33 GiB of experts and a table of
about 27 GiB that is read from the disk a few rows at a time. llama.cpp b13880 (on B with our [patch](../patches)), context
2,048, greedy, 128 tokens out, one run per text and round.

- **A alone:** llama.cpp's own server with `--moe-cache-fit`. It chose an expert cache of 9,519 MiB on the card, 12,474 MiB of RAM for
  more experts, and 16 threads. One other way, set by hand, was slower on five of the seven tasks in the first round (not on summary and
  sql-edit) and on all seven in the second.
- **A and B:** blocks 0 to 31 on A (the experts of the first 15 in RAM, 17 blocks whole on the card, 16 threads), 32 to 47 on B
  (all experts in RAM behind an expert cache of 4,500 MiB). B also used llama.cpp's own RAM store for experts (9,000 MiB), which the
  commands for stages do not offer; without it both laptops together were 6 to 9% slower in a short test on two texts (64 tokens,
  second round). Plain writing: this model cannot take words back, so Latarnik does not guess.

**New texts with the published program, 0.2.1**, on 2 January 2027 ([bench/tasks-sealed.json](../bench/tasks-sealed.json)). One of us
wrote three texts and gave the other one only the checksum of the file before the run. `latarnik stage` on A, `latarnik run` on B with
`--experts-in-ram 16 --expert-cache 4500`, both with the warm-up, without llama.cpp's RAM store. On A it read the experts in 3 seconds; on B
it had nothing to do, because llama.cpp had read them while loading. Each text once, in this order, after a fresh start, A alone too:

| Text | A alone | A and B | | First word, A and B |
|---|---|---|---|---|
| clock | 11.5 | 21.5 | 1.9x | 4.0 s |
| shelf | 15.5 | 29.3 | 1.9x | 1.4 s |
| prime | 7.7 | 29.1 | 3.8x | 1.2 s |

A alone had met the three texts once before, in a run that does not count, because a copy was writing to the same drive. Both of us had
written down about 24 to 29 for all three. Clock stayed under it. By A's own log it worked 7.2 seconds on clock and 3.3 on each of the others. `results/flash-next-sealed.csv` has the numbers.

**New texts without the warm-up**, the evening before ([bench/tasks-new.json](../bench/tasks-new.json)), one run each. On both sides other
texts had run just before:

| Text | A alone | A and B | |
|---|---|---|---|
| bread | 13.5 | 19.7 | 1.5x |
| tides | 18.4 | 20.7 | 1.1x |
| queue | 9.7 | 15.2 | 1.6x |

**The seven tasks, second round,** so that most experts were already where they belong. For A alone this is its best run of each task: on code-edit, sql-edit and summary that
was a third series, just before bread, tides and queue.

| Text | A alone | A and B | |
|---|---|---|---|
| code-edit | 7.8 | 29.3 | 3.8x |
| sql-edit | 7.7 | 29.2 | 3.8x |
| summary | 9.7 | 29.9 | 3.1x |
| explain | 10.0 | 30.2 | 3.0x |
| plan | 12.9 | 28.0 | 2.2x |
| story | 13.6 | 27.4 | 2.0x |
| email | 14.7 | 29.2 | 2.0x |

The table of the evening before is what somebody meets on the first try without the warm-up. The last one shows what is possible once all experts are in memory, which A
alone can never reach, because they do not fit there. `results/flash-next.csv` has all runs.

In the second round itself A alone wrote 6.6 on code-edit, 7.4 on sql-edit and 9.5 on summary. On the other four tasks the third series was slower than the second round.

We have not tried llama.cpp's own RPC mode on this model, so these tables do not show what Latarnik itself adds.

**These factors may be too kind to us.** On the morning of 2 January, after these runs, we found that Windows slows the reading of experts from an SSD while the same file is
mapped ([DEEPSEEK.md](DEEPSEEK.md), step 13). With DeepSeek at 2 bits the cure made A alone 1.7 to 1.8 times as fast, one run each. Here A alone also had to read
experts from its SSD, and we have not measured it again with the cure.

**And they hold for these texts only.** The 7.7 to 15.5 of A alone on the three sealed texts is not the best it ever wrote: with llama.cpp it reached 18.4 on tides, where both laptops wrote 20.7.
An older patched llama.cpp of ours (Marian, October 2026), which keeps experts in RAM and reads the others past the system's cache, wrote 9.9 to 19.3 on A alone with the same file, on eight
short prompts (medians of 14 to 15). It never ran on the texts of these tables.

**Against another engine we have shown no gain here.** The colleague measured [Strata](https://github.com/Niko1221/Strata), then an engine built for this very model, on A alone with the same file, on two
days. Words per second:

| Day | Version | Short answers, median | Single series | Its longer test: short prompt, 4,000, 16,000 words | Reading 4,000 and 16,000 words |
|---|---|---|---|---|---|
| October 2026 | 0.2.2 | 35.5 and 33.3 | two series; single runs of the first 16.5 to 53.7 | 29.2, 22.6, 21.2 | 155, 193 |
| November 2026 | 0.2.2 | 19.1 | four series, 15.1 to 22.1 | | 65, 106 |
| November 2026 | 0.2.14 | 24.5 | three series, 22.9 to 28.1 | 17.5, 15.3, 14.5 | 106, 168 |

The same version was almost twice as fast in October. In November 19 to 21 GB of memory were free at the start; for October we have no number for that, so free memory is a likely reason
and not a proven one. Our two laptops wrote 21.5 to 29.3: faster than Strata on one day, slower on another. By default Strata leaves out some experts that are not in memory (6,661 in the first
run of October), so its text is not exactly the model's. Its prompts were three short chat questions of its own bench and not ours, and it ran with its defaults: its own search found nothing better.

On B alone, the laptop with the 8 GB card, Alder had measured an earlier version in October with another and smaller file of Qwen3.8-Flash-Next (Gyro-S, 58.5 GB): 12.1 words per second after a
short prompt (median of three, 9.5 to 12.5), 9.9 after 16,000 words, and about 100 words per second while reading. It too left out missing experts by default, and many more, because far fewer fit
into that machine. Another machine, file and set of questions: this number does not compare with those of A.

**Are the words right?** Both parts on one card, against the whole model, in the same batches: the same best word at 1,419 of 1,419
places, and on six of seven texts every score identical (largest difference on the seventh: 0.54). With only the mean of the four
streams, 777 of 1,419. Over the two different cards, three of the seven texts were the same to the last letter as those of the whole
model on A. The other four parted once, each time at a place where the whole model's first two words were 0.04 to 0.12 apart.

Two of us had written down before what two machines would do: 12 to 20, 14, and later 10 to 17 tokens per second.
For the seven tasks in the second round all of that was too low. For bread, tides and queue the first guess was about right.

## 6. What we got wrong

- **We expected a faster protocol to help.** It would not help much: the trip is 4 to 7% of the time.
- **Overlapping the machines did nothing at first.** With copying as the only guesser it was no faster than taking turns:
  where copying worked, taking turns was already fast, and elsewhere there was nothing to overlap with.
- **We once announced "best of six settings" when it was five.** One run had been cut off. Three reviewers found that, and
  that two result files had never been written. Results are now written after every run.
- **Giving the faster machine more blocks made things slower,** because it also ran the guesser.
- **We said "27% faster" before we knew** that the single card is quicker on short prompts. There the gain is about 10%.
- **llama.cpp can ignore a guesser without telling you.** When the two word lists have different lengths it says so only
  in the log and then runs without any guessing. Our first one-card comparison was void for this reason.
- **The first list of architectures that are safe to cut had six names, and two were wrong.** They would have given wrong
  words without an error.

- **The warm-up of 0.2.0 counted the same memory twice.** With an expert cache, llama.cpp has read and pinned the experts by the time the
  model is loaded. We then asked for the same gigabytes of free RAM again, and gave up. On B that did no harm, because everything was in
  RAM already. But our tests had used files of a few KB, and nobody had tried it in the situation it was made for. 0.2.1 looks at what is
  missing.
- **Our first try with sealed texts tested nothing.** Those were three other texts than the ones in section 5. A ran an older copy than we
  thought, one that was never published, and it gave up for another reason: it still counted the mapped file as used RAM. They ran at
  11.7, 12.0 and 22.2 tokens per second, against 10.6, 4.7 and 9.2 on A alone. Now we compare checksums first.
- **We said that we did not know what RPC mode would do with the 33B.** When we measured it, it was as fast as we are without
  guessing, and faster on code.
- **A search for better settings once showed 430 tokens per second.** The guesser on the other machine had kept the last text, and
  the same question came twice. It forgets now, and a test watches over it.
- **The last three readers of the first version of this page found more than twenty things,** among them a headline that promised too much, a table that
  broke its own rule, and no word about the 26B above. All but one were right.

## 7. What we have not shown

- That three machines write exactly what the whole model writes. Three stages were compared with the whole model on one
  machine, with a 4B.
- Whether the places where guessing and plain writing part on the 33B are ties between words, as they were on the 4B.
- Any quality measure beyond "the same words as the whole model". That was tested on the 4B over 48 tokens and on the 68 GB model at 1,419
  places, and not on the 33B.
- How llama.cpp's own RPC mode does on the 68 GB model, and how fast A alone would be there with the cure for the Windows effect.
- A second network, other systems, other cards.
