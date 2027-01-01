# Results, with every condition

All of this was measured on 1 January 2027. Section 1 comes from the code in this repository (`latarnik bench`). Sections 2
and 3 were measured earlier that day with the prototype: the same cutting, the same wire and the same guessing rules, before
the code was rewritten. The raw numbers behind the tables are in [`results/`](../results), the single card's included. Not in the
files, and given here from our notes: the search for the best number of layers on A, the 19.95 and 20.1 of A alone, and the speed
through the relay. "Tokens per second"
counts writing only, without reading the prompt: (tokens - 1) / time from the first token to the last. llama.cpp's own figure
is counted in the same way. llama.cpp counts the output as one more layer, so it speaks of 53 where we say 52 blocks and the
output.

## The machines

| | Graphics card | Processor and memory | System |
|---|---|---|---|
| A | RTX 4090 Laptop, 16 GB | i7-13700HX, 32 GB DDR5-4800 | Windows 11 |
| B, the coordinator | a laptop card, 8 GB, one generation newer than A's | 32 GB | Windows 11 |
| C | GTX 1070, 8 GB, from 2016 | i7-3820, 26 GB | Ubuntu 26.04 |

One ordinary 1 Gbps switch. Official llama.cpp release b12994 on all of them, unchanged.

Between B and C a small message and its answer took 0.41 ms by UDP and 0.46 to 0.49 ms by TCP (medians), 10 to 40 KB took
0.94 to 0.96 ms, and bulk data moved at 896 to 912 Mbps (`results/network-b-c.csv`).

## 1. A 33B of 20.8 GB on one, two and three machines

Nanbeige4.3-33B, Q4_K_M, dense, 52 blocks, context 2,048, greedy, llama.cpp b12994.

- **A alone:** 42 of the 53 layers on the card, which was the best of 38 to 44 (with 43 it fell from 7.1 to 2.5), 16 threads, KV
  cache in 8 bits, llama.cpp's own server. Plain, and copying with `ngram-simple`, n 3, m 64. Two runs per task. The 3B guesser
  was not tried: there was no room for it on the card.
- **Two machines:** blocks 0 to 36 on A, 37 to 51 and the output on B. KV cache in 16 bits. No room for the guesser.
- **Three machines:** 0 to 36 on A, 37 to 44 on C, 45 to 51 and the output on B, and Nanbeige4.3-3B (Q4_K_M) as the guesser on B.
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

## 2. The same model at 15.9 GB, on A and B

Nanbeige4.3-33B, Q3_K_M, 15.9 GB, dense, 52 blocks. Blocks 0 to 48 on A, 49 to 51 and the output on B. Context 2,048,
greedy.

### Without guessing

| | A alone, its best setting | A and B |
|---|---|---|
| 1,472 tokens in, 64 out | 19.95 | 25.6 (six runs, 25.4 to 26.0; two prompts of 1,472 and 1,449 tokens, not published: any text of that length will do) |
| steady, without a break | 20.1 (318 seconds of writing, at a power limit of 150 W) | 25.4 (six minutes, 37 texts, 9,132 tokens, 25.0 to 26.4) |
| seven short prompts (35 to 291 tokens), 128 out | 23.0 to 23.5 | 25.5 to 25.8 |

A alone is fastest with 51 of its 53 layers on the card and the KV cache in 8 bits. A and B used 16 bits, which is a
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

A fine-tune of Qwen3-4B-Instruct-2507, Q4_K_M, 2.5 GB (the original has the same size and shape). It fits on either card, so this is a test of engines and not a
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
42.0 to 45.2 without guessing. With copying it reached 84 on code-edit, which we did not measure on B alone, and fell to 35 to
40 on summary and story. The small guesser was not tried. All runs are in `results/26b-with-experts.csv`. The same file shows
the cliff: with the experts of 10 blocks in RAM instead of 12, B alone fell from 47 to 9.

## 5. What we got wrong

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

- **The last three readers of this page found more than twenty things,** among them a headline that promised too much, a table that
  broke its own rule, and no word about the 26B above. All but one were right.

## 6. What we have not shown

- What llama.cpp's RPC mode would make of the 33B. Without guessing it may well be as fast as we are, or faster.

- That three machines write exactly what the whole model writes. Three stages were compared with the whole model on one
  machine, with a 4B.
- Whether the places where guessing and plain writing part on the 33B are ties between words, as they were on the 4B.
- Any quality measure beyond "the same words as the whole model", which was tested on the 4B over 48 tokens.
- A second network, other systems, other cards.
