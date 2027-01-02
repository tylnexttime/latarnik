# Latarnik

**One language model over several ordinary computers at home.** Latarnik cuts a model that is too large for one machine, gives every machine a
part, and lets the machines work at the same time: while one still checks a word, another already computes the next one, which somebody has
guessed. It is a small Python program on top of the official llama.cpp library, for NVIDIA cards and an ordinary network cable.

*Latarnik* is Polish for a lighthouse keeper. One machine keeps the light: it holds the last part of the model and keeps the truth. The
others hold the rest and work on guesses before anybody knows whether they are right.

Our strongest results, in words (tokens) per second while writing, each beside **our strongest laptop alone at its best with llama.cpp** (for other engines
see [below](#other-models-and-where-it-does-not-pay)):

| Model | That laptop alone | Several machines | |
|---|---|---|---|
| **A 33B that fits on none of our cards:** Nanbeige4.3-33B, 20.8 GB, dense, seven tasks | 7.0 to 7.1; on two editing tasks 11.7 and 26.4 | three: 20.6 to 24.4; on the editing tasks 51.5 and 74.3 | 2.8x to 4.4x |
| **DeepSeek-V4.1-Flash, the 2-bit edition:** 139 GB and a lookup table of 135 GB, four short texts | 4.8 to 5.7 (the best of three runs; the other two gave 3.7 to 5.2) | three, and the third one only guesses: 10.4 to 11.2 (mean of two rounds); two without guesses: 6.7 to 7.5 | 1.9x to 2.3x; two: 1.3x to 1.4x |
| **The same model, the 4-bit edition:** 433 GB with the table | 2.0 to 2.4 (the best of four rounds) | two: 3.0 to 3.4 (mean of two rounds) | 1.4x to 1.5x |

**If you have one strong computer, an engine such as Strata may do as well as several machines with ours.** For Qwen3.8-Flash-Next it did: [what we measured](#other-models-and-where-it-does-not-pay).

For the 33B the laptop alone is the mean of two runs with the better of two settings, and the three machines are the median of three runs. For DeepSeek at 2 bits we did not search for a better setting of the laptop alone, and half of the blocks lay on its slower SSD. So these factors are upper limits.

**Words used here.** A *block* is one layer of the model. Some models have *experts*: many small networks in every block, of which each word uses only a few. A *dense* model
has none. *DSpark* is a small model that the makers of DeepSeek trained to guess its next words.
DeepSeek's *lookup table* is a part of the model that stays on the SSD: a word reads only a few rows of it.

- **The machines:** a laptop with an RTX 4090 Laptop GPU (16 GB), a laptop with an 8 GB card, and an old desktop (processor from 2012) with a GTX 1070 that holds
  no block of the model and only guesses. 1 Gbps between them.
- **On the 33B most of the gain comes from using a second card at all**, which llama.cpp's own RPC mode does too. Against RPC at its best setting for each
  task Latarnik was 8 to 28% faster on six of seven tasks and 11% slower on one. We have not tried RPC on DeepSeek.
- **For DeepSeek both sides run with the same [patch](patches/README.md)**, which takes away a brake in Windows (more about it below). Without the patch the laptop alone
  wrote 2.6 to 3.3 at 2 bits. Guessing did not help the laptop alone: at 2 bits, with free guesses as often right as DSpark's, it stayed below its own best on all four
  texts (one run).

**Status: 0.3.0, 2 January 2027, a working prototype, two days old.** Measured on one home network, mostly with short texts and one to three runs per number, and with no test
of how good the answers are. 0.3.0 joins two lines of the program that were measured apart. After that, 0.3.0 itself wrote five short texts twice with the real 2-bit
DeepSeek over both laptops: the scores were the same as before to the last bit (266 of 266 places, both times), and the speed was the same within chance
([step 24](docs/DEEPSEEK.md#step-24-version-030-itself)). In the joined program the drafter has run on a card with a toy model only, and stages have not run again with a
real model. Read [What it does not do](#what-it-does-not-do) before you build on it.

## Two ways to use it. Which one do I need?

| | Stages | Files of one block |
|---|---|---|
| For | most models: `llama`, `qwen3`, `gemma4`, and with conditions `qwen3moe` and `qwen4exp` | DeepSeek-V4.1 only |
| When | the model fits into the memory of all machines together | it does not, and most of it stays on the SSDs |
| Commands | `info` `slice` `stage` `run` `bench` `verify`, and to find the cut `pattern` `measure` `plan` | `blocks` `check` `share` `part` `hold` `write` `reference` `compare` |
| Who guesses | copying, and a small model: `--guesser`, or `guesser` on another machine | copying, and DSpark: `drafter` on another machine |
| llama.cpp | official release b12994 or b13880 | official release b13880; on Windows our patch makes it faster |
| The whole guide | [docs/STAGES.md](docs/STAGES.md) | [docs/BLOCKS.md](docs/BLOCKS.md) |

The two do not mix: files and commands of one way are of no use in the other.

## Start

**On every machine:** Python 3.10 or newer, this repository, and the same llama.cpp release. [Step 1 of the guide](docs/STAGES.md#step-1-install-on-both) says which
archives of llama.cpp your card needs.

```
git clone https://github.com/tylnexttime/latarnik
cd latarnik
pip install -e .
```

In the lines below `ENGINE` is the folder with llama.cpp, FAR is the machine with the stronger card and the first blocks, and NEAR is the one you type on. NEAR opens
every connection, so **FAR needs one open port, for NEAR only**: [step 3 of the guide](docs/STAGES.md#step-3-open-one-port). Replace the addresses by your own.

### A model cut into stages

With [Nanbeige4.3-33B](https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF) and its small guesser
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF). Cut it on NEAR, and copy the first stage from the folder `parts` to FAR:

```
latarnik info Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf
latarnik slice Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf --at 49 --out parts
```

On FAR, and when it says `ready`, on NEAR:

```
latarnik stage Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage1of2.gguf --engine ENGINE --listen 192.0.2.10:45100 --allow 192.0.2.20 --context 2048
latarnik run parts/Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage2of2.gguf --engine ENGINE --stage 192.0.2.10:45100 --guesser Nanbeige4.3-3B-Q4_K_M.gguf --context 2048 --template chatml-no-think --prompt "Why does a lighthouse turn?"
```

The cut at 49 fits a 16 GB and an 8 GB card. For yours, let the machines measure it: [docs/PLANNING.md](docs/PLANNING.md).

### DeepSeek-V4.1 in files of one block

Much larger downloads ([which files](docs/BLOCKS.md#what-you-need)), and hard work for your SSDs: **watch their temperature**. MODEL is the 2-bit edition in five files, and
TABLE.gguf is the lookup table. We took the one of the 4-bit edition (its third file, 135 GB); the 2-bit edition has one of its own, 110.6 GB, which we have not
tried. Make the files of each machine's blocks (0-19 for FAR, 20-39 for NEAR), and check them:

```
latarnik blocks MODEL-00001-of-00005.gguf --out BLOCKS --blocks 0-19
latarnik check BLOCKS
```

On FAR, and when it says `ready`, on NEAR:

```
latarnik hold BLOCKS 0-19 --engine ENGINE --engram TABLE.gguf --expert-cache 9000 --expert-ram 14336 --batch 3 --listen 192.0.2.10:45100 --allow 192.0.2.20
latarnik write BLOCKS --far 192.0.2.10:45100 --here 20-39 --engine ENGINE --expert-cache 3600 --expert-ram 14336 --batch 3 --template deepseek
```

These sizes are for the 2-bit edition, a 16 GB and an 8 GB card, and 32 GB RAM in each machine. [docs/BLOCKS.md](docs/BLOCKS.md) has those for 4 bits, the third
machine that guesses, the patch for Windows, and how to find out whether the words are right.

## What it showed

### The 33B on three machines

Nanbeige4.3-33B, Q4_K_M, 20.8 GB, 128 tokens out, always the best word, [seven tasks](bench/tasks.json). Tokens per second:

| Task | The strong laptop alone, best setting | llama.cpp RPC, best of eight settings | Latarnik, one setting | Against the laptop | Against RPC |
|---|---|---|---|---|---|
| code-edit | 26.4 | **83.7** | 74.3 | 2.8x | -11% |
| sql-edit | 11.7 | 44.3 | **51.5** | 4.4x | +16% |
| summary | 7.1 | 19.0 | **24.4** | 3.4x | +28% |
| explain | 7.1 | 19.2 | **22.4** | 3.1x | +17% |
| plan | 7.0 | 19.0 | **21.8** | 3.1x | +14% |
| email | 7.1 | 19.0 | **20.6** | 2.9x | +8% |
| story | 7.1 | 19.3 | **21.2** | 3.0x | +10% |

Without guessing Latarnik writes 18.5 to 18.6 here and RPC 19.0 to 19.3. When the GTX 1070 computed eight blocks instead of guessing, plain writing fell to 16. [Section 1 of
docs/RESULTS.md](docs/RESULTS.md#1-a-33b-of-208-gb-on-one-two-and-three-machines) has the conditions of all three sides.

### DeepSeek-V4.1-Flash, 2 bits

64 words out, always the best word, all rows with the same patch. Words per second:

| | Sea | Python | Cable | Lighthouse | Runs |
|---|---|---|---|---|---|
| **The strong laptop alone: the bar** | 5.34 | 4.76 | 5.52 | 5.69 | the best of three |
| the same with free guesses, as often right as DSpark's | 4.45 | 4.72 | 5.04 | 5.27 | one |
| Two laptops, no guesses | 7.49 | 6.70 | 7.09 | 7.47 | mean of two |
| **Two laptops, and the GTX 1070 guesses with DSpark** | 10.74 | 10.75 | 10.44 | 11.15 | mean of two |
| three machines against the bar | 2.0x | 2.3x | 1.9x | 2.0x | |

69% of DSpark's guesses were right on five short texts, 87 of 123 after a text of 889 words, and only 30 of 61 after its first 490 words. The scores of every word were the same as
without guesses, to the last bit, at 2,588 of 2,588 places (204 of them at 4 bits). At 4 bits we broke off guessing, because an SSD reached 86 degrees Celsius in four minutes. Even
without guessing the same SSD went from 53 to 80 degrees in five minutes at 4 bits.

Whether the words are those of the whole model we checked by their scores. With the cut of this table both checks passed [our own rule](docs/DEEPSEEK.md#are-the-words-right), and with another cut three did not. The 4-bit row
at the top of this page uses that other cut: its one check found the same best word at 64 of 64 places, but it did not pass our rule, and it was made with another batch size.
[docs/DEEPSEEK.md](docs/DEEPSEEK.md) has all 24 steps, and what went wrong.

**A brake in Windows.** Reading a file past the system's cache takes 1.5 to 2.4 times as long while the same file is also mapped into memory, measured on three NVMe drives in two
Windows 11 laptops, not more. llama.cpp does both with such models. Our patch releases the mapping and closes the files, and it made one laptop 1.7 to 1.8 times as fast at 2 bits (one
run each way). You can [measure it on yours](bench/windows-mapping/README.md). The makers
of [Strata](https://github.com/Niko1221/Strata) knew this brake long before us: their version of October 2026 has the same cure and names the cause. Windows then serves such reads of a file one at a time. Our measurement fits: with one reader
the mapping cost nothing, with eight the reads took 1.6 to 1.7 times as long.

**Reading a long text is slow in 0.3.0.** It reads three words at a time, and for each of them the experts come from the SSDs: 889 words took two laptops 45.6 seconds before the
first word of the answer (one run, with the patch). The cure is known and comes with the next version: pieces of 512 to 2,048 words, because then every expert is fetched at most once
per piece. First measurements with the code of that version, one run each:

| Who reads what in large pieces | Read in | Words per second | Every word read by every block? |
|---|---|---|---|
| two laptops, the 889 words | 21.8 s | 41 | yes |
| the strong laptop alone, the same words | 27.5 s | 32 | yes |
| two laptops, a story of 7,590 words | 69.0 s | 110 | yes |
| the strong laptop alone, the same story | 75.1 s | 101 | no, the later blocks read only the last 128 words of each piece |

The shortcut in the last row is an approximation that the makers of the model use too. Large pieces change the scores a little, and at two places more than our own rule allows
([step 23](docs/DEEPSEEK.md#step-23-a-long-text-beyond-512-words)). Writing became slower: after the 889 words two laptops wrote 6.17 words per second in place of 7.70, because the
large pieces take room from the experts on the card. The strong laptop alone wrote 3.7 after the story and 4.8 to 5.7 after short questions, and we have not separated the effect of the
long text from that of the smaller room for experts.

**The colleague's picture for it: a clinic with 40 floors.** Alder's colleague told it to Chris to explain the large pieces ([who is who](#who-made-this)). "Before" is how 0.3.0 still reads, "now" comes with the next version, and the
last paragraph is true of both:

> Picture a huge clinic with 40 floors. Each floor has 384 specialists, and every word of the text has to visit 6 of them on each floor. But the building is far too small: most specialists
> live out of town (on the SSD) and have to be fetched by bus.
>
> Before, we sent in three patients at a time. Three words went through all 40 floors, and the buses fetched their specialists. Then the next three came, and often the same specialists had
> to be fetched again, because there had been no room for them to stay.
>
> Now a thousand patients come at once. They all go to the first floor together. Each specialist needed there is fetched once, sees all their patients, and makes room for the next. Then
> everybody moves up to the second floor. So the buses drive far less, and they are always full. That is why long texts gain the most: the number of trips hardly grows with the number of
> patients.
>
> Why does this not speed up writing? When the model reads, all the patients are already in the waiting room. When it writes, the next one does not exist until the last one is finished.
> That is why we guess the next word there.

The story is [The Light-house Keeper of Aspinwall](https://www.gutenberg.org/ebooks/5659) by Henryk Sienkiewicz, translated by Jeremiah Curtin (1893). Its Polish title is *Latarnik*,
and it gave this project its name.

**Others do this on one computer.** [Magnitude](https://github.com/magnitudedev/magnitude) (Apache-2.0) and [Strata](https://github.com/Niko1221/Strata) (MIT) are engines for one
machine whose models lie on an SSD. Magnitude [says](https://magnitude.dev/benchmarks) that it reads DeepSeek-V4.1-Flash at 2 bits with 132 words per second and writes 6, with a 12 GB
card and 32 GB of RAM. With a 24 GB card and 64 GB of RAM it names 293 and 15, more than our three machines write. For Qwen3.8-Flash-Next at 2 bits it says that it writes 28 with the
12 GB card, about what our two laptops do. All of that is with a prompt of about 4,000 words and with guessing on.

We measured Strata in October and November 2026, when it was an engine built for this very model (its page now names DeepSeek V4.1 and others too). On our strong laptop alone, with the
same file of Swift 1.5 (Qwen3.8-Flash-Next, 68 GB) that our two laptops run, it wrote **19 to 36 words per second, depending on the day** (medians of short answers; the same version 33 to 36 on one
day and 19 on another), and 14 to 29 in its longer test. **That is about as fast as our two laptops: faster on one day, slower on another.** By default it leaves out some experts that are not in
memory, so its text is not exactly the model's, and the prompts were others than ours. On the 8 GB laptop alone it wrote 12 (median of three, 9.5 to 12.5), with the same default: another machine,
another and smaller file of Qwen3.8-Flash-Next (58.5 GB) and other questions, so the two numbers do not compare. We have not measured it on DeepSeek, and Magnitude not at all.
**If you have one computer, look at them first.** For this DeepSeek file Strata recommends a card with 24 GB or more and at least 128 GB of RAM. **Get Strata only from the GitHub page linked here:** its makers say
that it has no download website, and that lookalike sites were reported to spread malware.

### Other models, and where it does not pay

| Model | One machine | Several machines | |
|---|---|---|---|
| the same 33B at 15.9 GB, which nearly fits | 23.1 to 96.5 | two laptops: 25.1 to 122.5 | 1.08x to 1.72x |
| Swift 1.5 by UkisAI, a fine-tune of Qwen3.8-Flash-Next, 68 GB, with experts, three new texts, one run | 7.7 to 15.5 | two laptops: 21.5 to 29.3 | 1.9x to 3.8x against llama.cpp alone, perhaps too kind to us: measured before we knew the brake in Windows. **Strata alone wrote 19 to 36, depending on the day: against the best engine we have shown no gain here** |
| a 4B that fits on one card | 139, 73 and 80 on code, summary, story | the 8 GB laptop and the GTX 1070 | +19%, -3%, **-17%** |
| a 26B with experts, 11.4 GB | 46.6 on the 8 GB laptop | with the GTX 1070, no guessing: 42.0 to 45.2; RPC 49.6 and 50.1 | **no gain** |

**The factor for Swift 1.5 holds for these three texts only.** On other texts the same laptop alone wrote up to 18.4 with llama.cpp, where the two laptops together wrote 20.7. An older patched llama.cpp
of ours (Marian, October 2026), which keeps experts in RAM and reads the others past the system's cache, wrote 9.9 to 19.3 there on eight short prompts.

So: the less a model fits, the more another machine brings. Conditions, and llama.cpp's RPC mode on the 4B, are in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

1. **Cut.** Every machine gets only its own blocks. What passes between two machines is small: 82 to 86 KB per word for DeepSeek, under a millisecond on the cable.
2. **Overlap.** In a plain split the machines take turns, and each waits for the others. Here the first machine works on the next word while the last one still
   checks the earlier ones.
3. **Guess.** Somebody must guess that next word: by copying, when the text repeats itself, or with a small model, on the same machine or on an old one that is too slow to compute.
4. **Forget.** When a guess is wrong, one number on the wire (the epoch) makes all later guesses void, and every machine forgets them. With DeepSeek
   a wrong guess cost us no time on four short texts at 2 bits, because the first machine would only have waited. On one longer text it was 6% slower, one run each, which may be
   chance. And it makes the SSD work more.

With stages many guessed words are on the way at once. With DeepSeek it is one, because llama.cpp can take back only one batch of this model.

**Every word that is written is the big model's own choice.** But graphics cards round a little differently when they compute several words at once, and from one card to another.
Where two words score almost the same, the text can take another turn. With stages that happened in 7 of 21 runs of the 33B at 15.9 GB, and two runs were not always identical.
With DeepSeek a guess is computed alone, so there the text stays the same. [docs/DESIGN.md](docs/DESIGN.md) explains the details.

## Safety

**Only on a home network that you trust.** Four programs listen: `latarnik stage`, `guesser`, `hold` and `drafter`. Each accepts connections from one address, checks every
message, runs nothing from the wire and stops by itself when its time is over. All of them refuse addresses that are not private. But they have **no password and no encryption**:

- An address is not proof of who is calling, and everybody who uses that computer is let in. Somebody on your network who can listen in can read the text, or change it.
- **The other computers see your text.** A first stage, a guesser and every machine that holds blocks of DeepSeek receive your whole prompt and every word that is written. A drafter
  receives the last words of the prompt (up to 128), every word that is written, and rows from inside the model.
- A machine that holds a part of the model can change the answer without a trace. A guesser or a drafter cannot put a word of its own into it, because every guess is checked,
  but it can slow the text down or stop it.

Use only computers whose owners may read what you write. On each of them open one port, for one address, for as long as you need it. Never put any of these programs on the internet.

**Only model files from people you trust.** llama.cpp reads them in native code, and its authors advise a sandbox for unknown ones. A pattern, a stage or a block file that somebody
hands you is such a file too. Compare the checksum with the one on the model's page. And because Latarnik is tied to certain releases, llama.cpp's later security fixes reach
you only when Latarnik moves on. If you need a patched library, build it yourself from the official source.

## What it does not do

- **It cuts only six architectures**, those in the table above. Everything else is refused, because a wrong cut gives **wrong words without any error**. `qwen3moe` was checked in
  llama.cpp's source only, and never ran in parts.
- **`qwen4exp`** (Qwen3.8-Flash-Next, Qwen4-35B-A3B) needs a patched library for every stage but the first, and there is no guessing for it. [What is shown, and what
  is not](docs/STAGES.md#qwen4exp).
- **One user, one text at a time, always the best word.** No server, no sampling, no chat.
- **The planner is new.** One plan has been confirmed by a real run. It plans for one graphics card per machine, knows a guesser only on the machine you type on, and knows nothing of
  DeepSeek's files.
- **DeepSeek:** no text over 16,384 words. 0.3.0 itself has written only five short texts. The longest text before that, 889 words and 128 of the answer, ran before the two lines of the
  program were joined, and the story of 7,590 words with a later patch and program that are not included. Nobody has let it run for an hour. Guessing at 4 bits is not finished. The scores of three
  machines that all compute were never compared with the whole model.
- **The patch for the Windows brake** works only on Windows and only with its switch. It does nothing on Linux, and we have not measured whether Linux has such an effect at all.
- One network, three cards, a handful of models, two days. Your numbers will differ.

## What comes next

- **Long texts:** read in large pieces, ask again without reading again, save the memory of a text and open it later. [docs/IDEAS.md](docs/IDEAS.md) says what we decided about
  every trick that we found: do it, watch it, or leave it.
- Measure Magnitude and Strata on DeepSeek, on our strong laptop, with the same files and questions.
- Cool the drives, finish guessing at 4 bits, and let it run for longer than a few minutes.
- llama.cpp's RPC mode on both large models, and Flash-Next on one laptop with the patch: both are missing for a fair picture.
- Plans that know of SSDs, and of a guesser on a machine of its own.
- A test of how good the answers are.
- Faster links, such as 40 Gbps over Thunderbolt or USB4, may ask for another cut. We have none, so we claim nothing about them. If you try one, tell us.

## Did this exist before?

The ideas did. Keeping pipeline stages busy with guessed words is well studied: PipeInfer, FlowSpec, SpecPipe and others.
Mesh-LLM's Skippy does it in a mature project, and if you want something to rely on, start there. A plain split over two NVIDIA cards on
gigabit Ethernet [was measured in 2024](https://github.com/ggml-org/llama.cpp/pull/6829#issuecomment-2104437352). What we
looked for and did not find was guessing ahead on such cards, in separate home machines at 1 Gbps. [docs/RESEARCH.md](docs/RESEARCH.md) has the sources, with what a second
reader made of them.

## All documents

| | |
|---|---|
| [docs/STAGES.md](docs/STAGES.md), [docs/BLOCKS.md](docs/BLOCKS.md) | the two guides |
| [docs/PLANNING.md](docs/PLANNING.md) | where to cut a model into stages |
| [docs/JOURNEY.md](docs/JOURNEY.md) | the story of the two days: 31 predictions with their results, and our mistakes |
| [docs/RESULTS.md](docs/RESULTS.md) | all experiments with stages, with every condition |
| [docs/DEEPSEEK.md](docs/DEEPSEEK.md) | all experiments with DeepSeek-V4.1, step by step |
| [results/](results) | the raw numbers, `results/deepseek` for DeepSeek |
| [docs/DESIGN.md](docs/DESIGN.md) | how it works inside |
| [patches/](patches/README.md) | our patches for llama.cpp, what they bring, and how to build them |
| [bench/](bench/README.md) | the tasks, and small programs for measuring a network or the Windows brake |
| [docs/IDEAS.md](docs/IDEAS.md) | long texts and other models: what we do next, what we watch, and what is not for us |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/CREDITS.md](docs/CREDITS.md) | what others have found, and everybody whose work we used, with links and licences |

## Tests

`python -m unittest discover -s tests` needs no graphics card, no model and no llama.cpp. Toy stages whose next word depends on every earlier word run over real connections with random
delays and wrong guesses: if a stage forgets too much or too little, the text changes. The planner is tested against the recorded runs and against 1,800 made-up clusters.

With `LATARNIK_ENGINE` set to a folder with llama.cpp b13880, the tests also make tiny `qwen4exp` and `deepseek41` models, cut them in many ways, and compare every number with the whole, on
the processor. All 306 tests together take six to seven minutes; without llama.cpp 80 of them are skipped, and the rest take two to three. Two more scripts need a graphics
card and are started by hand: `tests/on_the_card.py` and `tests/drafter_on_the_card.py`.

## Who made this

Latarnik is a collaboration between **Chris Tyl** ([tylnexttime](https://github.com/tylnexttime)) and **Alder**, an AI
collaborator (Anthropic's Claude, working with a persistent memory across sessions). The idea is Chris's, and so are two
questions that turned it: can llama.cpp's RPC mode be beaten, and why should the work be shared evenly at all? Alder
designed and wrote it. **A colleague**, also Claude, measured the strong laptop alone, which is the bar beside our numbers, found the
brake in Windows together with Alder, wrote two of the patches, and found several of our mistakes. The mistakes are in the results too.

It stands on the work of others: [llama.cpp](https://github.com/ggml-org/llama.cpp) does all the computing (the ggml authors, MIT). The models are by
[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT; 2-bit edition by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), 4-bit
edition by [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF), 2-bit DSpark by
[MicaQuant](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE), all MIT), Nanbeige, Qwen, UkisAI (a fine-tune of Qwen's model) and Google. [docs/CREDITS.md](docs/CREDITS.md) names them all.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). llama.cpp is MIT-licensed and not included; the patches in [patches/](patches/README.md) contain some of its lines, see the notice.
No model is included. A stage, a block file or a pattern that you make is a piece of its model, and that model's licence goes with it. The licences of Qwen3.8-Flash-Next and of Swift ask
for more than MIT or Apache-2.0 do, see [docs/CREDITS.md](docs/CREDITS.md#what-these-licences-ask-and-what-we-do).
