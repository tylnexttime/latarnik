# Very large models in files of one block: the whole guide

This is the second of two ways to use Latarnik. It is for a model that is larger than the memory of all your machines together, so that
most of it stays on the SSDs. So far it knows **one** model family, DeepSeek-V4.1 (`deepseek41`). The commands are `blocks`, `check`, `share`,
`part`, `hold`, `write`, `reference`, `compare`, with a `drafter` if you like.

**For every other model take the first way**, [STAGES.md](STAGES.md). The two do not mix: `slice` refuses a DeepSeek file and names `blocks`, and
`blocks` refuses every other model.

What it brought us, with every condition and the bar of one laptop alone beside it, is in [DEEPSEEK.md](DEEPSEEK.md). How it works is in
[DESIGN.md](DESIGN.md#the-side-door-deepseek-v41).

> **Watch the temperature of your SSDs.** In our runs every word read about 120 to 900 MB from the SSD of each laptop, without a pause. With the 4-bit
> edition and guessing ahead, one SSD went from 66 to 86 degrees Celsius in four minutes. Its own warning begins at 85, and we broke off. Even without
> guessing it went from 53 to 80 degrees in five minutes at 4 bits.

## How it differs from stages

- The model becomes **one file per block**, and a machine's share, a **part**, is a list of such files. When you move a cut, only the first
  16 KB of some files are written again. Nothing is copied.
- It needs llama.cpp **b13880**, and the official library is enough. (On Windows a small [patch](#windows-the-cure) makes it faster.)
- The busiest experts are on the graphics card (`--expert-cache`), others in RAM (`--expert-ram`), and the rest comes from the SSD when a word needs it.

## What you need

| | |
|---|---|
| Two computers, or one | We used a 16 GB and an 8 GB card, both with 32 GB RAM and a fast SSD. One strong laptop alone runs it too: see the bar in [DEEPSEEK.md](DEEPSEEK.md) |
| Downloads | the [2-bit edition](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) `IQ2_XXS`, five files with 138.8 GB, or the [4-bit edition](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) `AD-MXFP4`, ten files with 433 GB |
| The lookup table | the third file of the 4-bit edition (135.2 GB). We used it for both editions. The 2-bit edition has one of its own, 110.6 GB, which we have not tried |
| A guesser, if you like | [DSpark in 2 bits](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE), 4.1 GB, for a third machine with an 8 GB card |
| Room | the block files need as much again as the edition without its lookup table, shared over the machines |

Install Latarnik and llama.cpp b13880 on every machine as in [step 1 of the other guide](STAGES.md#step-1-install-on-both). In the lines below
`ENGINE` is the folder with llama.cpp, FAR is the machine with the first blocks, and NEAR is the one you type on. Write their addresses for
FAR_ADDRESS and NEAR_ADDRESS.

## Step 1: does it work on this card?

In the repository folder, on every machine. It makes a toy model and takes about a minute:

```
python tests/on_the_card.py --engine ENGINE
```

## Step 2: make the block files

```
latarnik blocks MODEL-00001-of-00005.gguf --out BLOCKS --blocks 0-19
latarnik check BLOCKS
```

Without `--blocks` it makes all 40. Each machine needs only the files of its own blocks. `check` reads every file again and compares length,
samples and checksum: do it after every copy. `NAME.words.gguf` belongs to block 0 and `NAME.output.gguf` to block 39.

**Were the files read rightly?** `latarnik blocks MODEL-00001-of-00005.gguf --sums sums.json` writes no blocks, only the checksums that they would
have, and `latarnik check BLOCKS --against sums.json` compares on another machine. No test of the words finds a damaged file if both sides use
it. For the lookup table, which nobody copies, compare the published SHA256.

## Step 3: where to cut?

Possible before blocks 1, 2, 8, 14, and before every block from 20 to 39. Other places are refused. There is no planner for this way. These are
the settings of our last runs without a guesser:

| | 4 bits | 2 bits |
|---|---|---|
| FAR, 16 GB card, 32 GB RAM | blocks 0 to 26, `--expert-cache 9000 --expert-ram 14336` | blocks 0 to 19, the same |
| NEAR, 8 GB card, 32 GB RAM | blocks 27 to 39, `--expert-cache 3700 --expert-ram 14336` | blocks 20 to 39, `--expert-cache 3600 --expert-ram 14336` |
| both | `--batch 5` | `--batch 3` |
| time for one word, FAR and NEAR | 217 and 100 ms | 66 and 73 ms |

An `--expert-cache` that does not fit on the card is refused, with the size that fits. So is a `--batch` that is too large for the cache. The 2-bit
edition has blocks of several kinds, and each gets its own share of the cache, so its batches must be smaller. Windows lets a card pin about
half of the RAM: with 16,087 MiB llama.cpp stopped on a machine with 32 GB.

## Step 4: start FAR, then write on NEAR

Open one port on FAR first, for NEAR only: [step 3 of the other guide](STAGES.md#step-3-open-one-port). Then on FAR:

```
latarnik hold BLOCKS 0-19 --engine ENGINE --engram TABLE.gguf --expert-cache 9000 --expert-ram 14336 --batch 3 --listen FAR_ADDRESS:45100 --allow NEAR_ADDRESS
```

and when it says `ready`, on NEAR:

```
latarnik write BLOCKS --far FAR_ADDRESS:45100 --here 20-39 --engine ENGINE --expert-cache 3600 --expert-ram 14336 --batch 3 --template deepseek --lines lines.csv
```

- `write` asks for texts one after the other. The busy experts stay on the card between them, so do not start it again for each text.
- `--engram` names the file with the lookup table. Only the machine with blocks 1 and 14 needs it.
- One machine can hold several parts: `--here 0-26 27-39`, with one size for each in `--expert-cache` and `--expert-ram`. A machine alone: `--here 0-39`,
  without `--far`.
- `--lines` writes for every batch and machine the milliseconds, the bytes from the disk and the free memory. If a batch had to wait at the first
  machine, because that was still busy with the one before, its time begins when that one is done. `--log` saves llama.cpp's own messages.
- All machines must run the same llama.cpp and the same version of Latarnik; `write` and `compare` say so if not. A call from NEAR ends an older
  one that has gone silent.
- One text at a time, always the best word, no text over 16,384 words. Long texts are read slowly in this version, three words at a time at 2 bits: 889 words
  took our two laptops 45.6 seconds ([step 23](DEEPSEEK.md#step-23-a-long-text-beyond-512-words)).

## A third machine guesses

While NEAR computes, FAR waits for the next word. If somebody guesses that word, FAR can begin at once. DSpark does that, the draft model that
the makers trained for DeepSeek-V4.1. It needs 4.5 GB of the card in its 2-bit edition, and borrows two tables of the big model. So copy
`NAME.words.gguf` and `NAME.output.gguf` to that machine as well. First try its card, then open a port there for NEAR only, and start it:

```
python tests/drafter_on_the_card.py --engine ENGINE
latarnik drafter DSPARK.gguf NAME.words.gguf NAME.output.gguf --engine ENGINE --listen ITS_ADDRESS:45100 --allow NEAR_ADDRESS
```

and add to the line on NEAR `--ahead 1 --drafter ITS_ADDRESS:45100`. Give all machines the same `--context`.

- **The words and their scores stay the same**, to the last bit. We compared 2,588 checksums over our machines, and all were the same.
- Without a drafter, `--ahead 1` copies its guess from earlier in the text. That helps when a text repeats itself, as edited code does, and
  hardly with a story. In our five short texts it found only 3 words to guess. We have not tried it on a long text that repeats itself.
- It pays over several machines, because there the first one would only wait. On one machine alone, at 2 bits and in one run, guesses as often
  right as DSpark's gained nothing.
- In version 0.3.0 itself the drafter has run on a card with a toy model only. Our runs with the real DSpark were made on the same day, just before this
  version was put together.

## Windows: the cure

On Windows, reading a file past the system's cache takes 1.5 to 2.4 times as long while the same file is also mapped into memory (measured on three
NVMe drives in two Windows 11 laptops), and llama.cpp does both. A small patch lets go of the files after loading. At 2 bits it made our strong laptop
alone 1.7 to 1.8 times as fast, and two laptops 1.2 to 1.3 times. **All our best numbers, and the bar beside them, were made with it.** You have to
build one file of llama.cpp yourself: [patches/README.md](../patches/README.md) says how. Then set the switch in the window where you start Latarnik:

| Command prompt | PowerShell |
|---|---|
| `set LLAMA_MOE_CACHE_UNMAP=1` | `$env:LLAMA_MOE_CACHE_UNMAP=1` |

The speed comes back only with this switch, on Windows, when llama.cpp says `direct I/O on`, and with no experts pinned in place (give
`--expert-ram`). On Linux the patch does nothing, and we have not measured whether Linux has such an effect at all. Whether your drive shows the
effect, you can [measure without any model](../bench/windows-mapping/README.md).

## Two drives in one machine

Every block has three expert matrices. `latarnik share BLOCKS 0-26 --also OTHER_FOLDER` lays one of them on the other drive, so that both can read at
the same time. Give `--also OTHER_FOLDER` to `hold`, `write` and `check` too. At 4 bits that helped us, with two SSDs of different speed
([step 5](DEEPSEEK.md#step-5-both-ssds-of-a-at-the-same-time)), and [another patch](../patches/README.md#1-two-drives-side-by-side) lets llama.cpp's reader use both a little
better. At 2 bits we laid all blocks of FAR on its fast drive and did not try sharing.

## Are the words right?

Equal words alone prove little, so compare **scores**. Let one machine write with the whole model, and save what it found. That machine needs all 40
block files in one folder:

```
latarnik reference BLOCKS --engine ENGINE --engram TABLE.gguf --expert-cache 6500 --expert-ram 12288 --batch 2 --template deepseek --prompt "Why is the sea salty?" --out ref.json
latarnik compare BLOCKS --reference ref.json --far FAR_ADDRESS:45100 --here 20-39 --engine ENGINE --expert-cache 3600 --expert-ram 14336 --batch 2
```

- `compare` feeds the parts with the same text and compares the scores. It also runs a control with a mistake built in, and that one must be at
  least ten times worse.
- **Use the same `--batch` everywhere**, also for `hold`. Another batch size moved the scores of the 2-bit edition more than another card did.
- First on the machine that made the reference, in two parts. Take the sizes and the `--engram` of the `reference` line, and
  `--exact --one-by-one --here 0-19 20-39` without `--far`. There the difference must be 0. `--one-by-one` keeps only one part in memory at a time.
- Once with a prompt of more than 600 words (`--prompt-file bench/long.txt`). The model picks 512 earlier words, and with a shorter text wrong
  picks cannot be seen.
- Over two different cards the scores differ a little, and then the control is not always ten times worse. Three of our five checks failed the rule
  for that reason ([the table](DEEPSEEK.md#are-the-words-right)).
- `latarnik reference BLOCKS --server http://127.0.0.1:8080 --prompt "..." --out ref.json` asks llama.cpp's own server instead.
  `latarnik part BLOCKS 0-39 --engram TABLE.gguf` prints how to start it; `--ctx-checkpoints 0` matters.

## What we do not know

One model family, short texts, one or two runs per cell, no steady run, and no test of how good the answers are. Nobody has compared the scores of three
parts that all compute. Guessing at 4 bits is not finished, because of the heat. [DEEPSEEK.md](DEEPSEEK.md#what-we-do-not-know) has the full list.
