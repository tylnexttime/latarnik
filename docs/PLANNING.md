# Where to cut?

This page is for models that are cut into stages ([STAGES.md](STAGES.md)). There are no plans yet for DeepSeek-V4.1 in files of one block:
[BLOCKS.md](BLOCKS.md) says which cuts we tried.

`latarnik plan` proposes where to cut a model, how many blocks each machine gets, which experts stay in RAM, and whether a
machine should be left out. It does not know your machines. They are measured first, and in the end a short real run says
whether the plan was right.

**What is proven, and what is not.** The arithmetic has been checked against our runs of 1 January 2027. Two of them, a 33B of 20.8
GB on two and on three machines, came after the lines had been drawn from other models: it said 17.5 and 14.9 tokens per second,
and the machines wrote 18.8 and 16.0. Single stages missed by up to 16%, because another quantisation reads its bytes at another
speed. That is why every machine is measured with the model itself. It also chose what we had found by hand: two machines without
a guesser, and three with one, because only then there is room for it. For this we had to assume how much memory was free. The
whole way from the pattern to the confirmed plan runs in a test with toy machines. On a real card, a stage from a pattern was as fast
as the same stage with its real weights, 2% apart ([the one bet](#the-one-bet)). 

**One plan has been confirmed on real graphics cards so far.** On the evening of the same day all three machines measured themselves with
a pattern of 21 MB, in one to three minutes each. The plan for the 33B of 20.8 GB was saved before anybody compared it with anything:

| | Planned | Measured |
|---|---|---|
| A, RTX 4090 Laptop, blocks 0 to 36 | 28.0 ms | 27.7 ms |
| C, GTX 1070, blocks 37 to 50 | 29.2 ms | 30.0 ms |
| B, the 8 GB laptop card, block 51, output and guesser | 7.5 ms | 6.3 ms |
| network and rest | 3.1 ms | 2.8 ms |
| plain writing | 14.7 tokens per second (13.3 to 16.6) | 15.0 |

The times per machine come from that run's own output and are not in the files; the tokens per second are in
`results/33b-q4-planned-cut.csv`.

With the guesser this cut was about as good as the one we had found by hand in an evening (one run per task against medians of
three): 1 and 11% faster on the two editing tasks, 1 to 5% slower on the other five. For two machines it proposed a cut at 38
and 18.6 tokens per second; by hand we had cut at 37 and measured 18.4 to 19.3. One model, one day: go on believing the
confirming run and not the plan.

## Four steps

In this example A is a far machine and B is the one you type on. B has the model. Use the same llama.cpp release and the same
`--context` everywhere, and close other programs that use the graphics card.

**1. On B: write the pattern, and copy it to A.** The pattern has the shape of the model and almost none of its weights. For
models of 2 to 17 GB it had 14 to 50 MB.

```
latarnik pattern big.gguf
```

**2. On every machine, at the same time if you like: measure.**

```
latarnik measure big.pattern.gguf --engine FOLDER --context 2048 --out A.json
latarnik measure big.gguf --last --guesser small.gguf --engine FOLDER --context 2048 --out B.json
```

The first line is for A, the second for B. The name of the file is the name of the machine in the plan. Each machine writes a
few trial stages in their full size into a work folder (`--work`), times each for 20 seconds, and deletes them. The largest one
can be as large as the model, so look at your disk first. Use a folder on the machine's own disk and not a shared one: another machine
that measures there would take this trial stage for a leftover and delete it. We expect two or three minutes per machine.

**3. Bring A.json to B, and plan.**

```
latarnik plan big.gguf A.json B.json --address A=192.0.2.10 --address B=192.0.2.20
```

**4. Do what the plan prints.** It prints complete lines to slice, to start the far stages, and to run `latarnik bench` with
`--plan plan.json`. That last one is the confirming run: two texts, in about a minute. Start it in the repository folder, where
`bench/confirm.json` is. It compares every machine and the network
with the plan, and ends with a `latarnik run` line, or with a better cut.

## How to read a plan

This one was computed from our records of a 33B model. A's free memory and its fixed cost are assumed.

```
PROPOSAL, not confirmed.   big, 52 blocks, context 2048
  A  blocks 0 to 48              27.6 ms  between measured sizes     13,943 of 15,000 MiB
  B  blocks 49 to 51, guesser     8.3 ms  measured                     5,151 of 7,900 MiB
  network and rest                1.4 ms  ASSUMED: a 1 Gbps cable
Without guessing: 26.8 tokens per second (24.3 to 29.9).
With guessing: I do not predict it. The run will tell. (The guesser takes 19.3 ms per guess, and 2,900 MiB on B.)
Without a guesser one machine less may be enough, or another cut may be faster. To compare, measure B once more without --guesser, into B.plain.json, and give both files to `plan`.
One machine alone: does not fit on a card that was measured with --last. I did not compare one card with blocks on the processor; Marian can.
How steady: if a card is 15% faster or slower than measured, or has 300 MiB less, the cut moves between 46 and 51.
```

| Words | Meaning | How sure |
|---|---|---|
| `measured` | this machine has run exactly these blocks | 5% |
| `between measured sizes` | it has run a smaller and a larger stage, and this one lies on the line between them | 10%, and 15% with experts in RAM |
| `ASSUMED` | nobody has measured it here: one cable, measured once. `--network-ms` changes it | half of it, up or down |
| `corrected by 0.95 after a run` | measured, and then multiplied by what a real run has shown | as above |
| `UNSTEADY` | the quarters of one measurement differ by more than 15% | measure again |

Below the table there may be lines of advice: another number of machines, one machine less that misses only a few hundred MiB, or a
far machine that may hold the whole model alone. Their speeds are estimates and may lie outside the measured sizes, so they are
never planned. They tell you what is worth measuring.

If the points of a machine lie further from their line than these percentages, the larger number counts. The range behind the
tokens per second assumes that all machines miss in the same direction.

*How steady* is often the most useful line. If the cut hardly moves, take the plan. If it moves a lot, several cuts are about
equally good, and a more exact measurement would not help you.

[Marian](https://github.com/tylnexttime/marian) finds the best settings of llama.cpp for one machine. If one card with a few
blocks on the processor may be enough for you, ask it first.

## What it takes into account

- **Graphics memory.** Blocks, the memory for the context, the probe or the output table, working buffers, the guesser, and
  500 MiB that stay free. Buffers and guesser are measured, because no file shows them. That includes the room for scores, which
  only the last machine needs (326 MiB for the 33B). `measure` loads its stages in the same way as `stage` and `run` do. A card that is a little too full does not
  fail, it gets about five times slower. So the trial measures the largest stage too, and if that one is much slower than the
  small ones promised, the card is believed only for what it has really held.
- **Time.** Per machine, one line through its points: a fixed time, a time per GB on the card, and a time per GB in RAM. With
  experts, only the part of them counts that one word uses.
- **No stretching.** No machine gets more graphics memory than it has really held, more bytes per word than it has really read, or
  fewer blocks than it has really run. Bytes count, and not the number of blocks: a machine in the middle may get more blocks than it
  ran, if they are lighter than the first ones, with which it was measured.
- **Turns or overlap.** Without guesses the machines take turns, so the sum of their times counts. With good guesses they overlap,
  and the slowest one counts; for the last machine, its guesser is added. Real texts lie in between. With a guesser, plans are
  put in order by the geometric mean of both, or by the plain speed if that is better, because nobody has to guess. That is an
  order, and no speed, so it is not printed.
- **Few machines.** It takes the fewest machines within 10% of the best plan, because one and the same card differs that much from
  run to run. If one machine wins, it says so: then you do not need Latarnik for this model.
- **Near ties** go to the plan with more free memory on its tightest card.

## Special cases

- **Three to five machines.** Give the card files of the far machines in the order in which they will work. The planner leaves
  out any that do not help, and any where only the smallest stage ran well. `--machines 3` forces a number. The plan stands there
  after a few seconds. *How steady* repeats the search three times per machine, and comes later: with five machines, 80 blocks, and
  every machine measured in both roles, it took 29 seconds here.
- **Where to type?** Any machine can be measured in both roles. The name ends at the first dot, so `B.json` and `B.last.json`
  are the same machine. With two such files per machine the plan also decides where the guesser runs.
- **With or without a guesser?** The guesser takes graphics memory, and sometimes that is the room of a whole machine. Measure the last
  machine twice, with `--guesser` into `B.json` and without it into `B.plain.json`, and give both files to `plan`. It plans with the
  guesser and prints the best plan without one below. For the 33B of 20.8 GB, measured on our machines, it said 14.7 tokens per
  second on three machines with the guesser on B, before any guess, and 18.6 on two machines without.
- **Experts.** If the model does not fit, two more sizes are measured, with experts in RAM. At least 4 GiB of RAM stay free. If that
  is what limits this machine, `measure` says how much RAM would be enough. The
  plan keeps as few experts in RAM as possible. It does not plan llama.cpp's expert cache, but reminds you to try it.
- **A guesser on a machine of its own** (`--far-guesser`). `measure` and `plan` know only a guesser on the last machine. So
  measure B without `--guesser`, and take the plan for plain writing. Start the guesser on a machine that is not in the plan
  (open its port first, as in step 3 of [STAGES.md](STAGES.md#step-3-open-one-port)), and add `--far-guesser ADDRESS:PORT` to the `bench --plan` line. That run
  compares writing *without* guesses with the plan, and tells you whether the guesser helps. If it does, you get no advice about
  another cut: with good guesses the slowest machine sets the pace, so a more even cut may be better than the planned one, and
  nobody has measured that. Try one by hand. If the guesser must run on a machine of the plan, start it there before you
  measure. Then its memory does not count as free; its computing time is in no plan.
- **gemma4.** Every stage needs a block with full attention, and the plan obeys that.
- **qwen4exp.** These models pass four rows per word from stage to stage, and have no probe. The plan counts that, keeps both kinds of
  blocks in every stage, and leaves the block with the word table on the first machine. Every machine but the first needs the
  patched library ([DESIGN.md](DESIGN.md)). `measure --last` stops and says so if it is missing. A far machine is measured with the
  first blocks, which the official library can run, so for one in the middle you hear it only from `latarnik stage`. All
  trial stages of a far machine contain the word table (11.5 GB in the 35B), so look at your disk. Nothing can guess for these
  models. All of this was tried with toy models only.
- **A model in several files.** Give `pattern`, `measure`, `plan` and `slice` the first one. The pattern is one file.
- **A machine with several cards.** Version 1 plans for one. Show one of them: `CUDA_VISIBLE_DEVICES=0`.
- **The model is on no machine that runs.** Use the pattern for `plan` too. Only `slice` needs the model.

## After the confirming run

| It says | Meaning |
|---|---|
| `CONFIRMED` | writing without guesses reached at least 90% of the plan |
| `Slower than planned` | less than that. It names the largest miss |
| `Over the graphics memory on A` | A took more than 1.6 times its planned time. Something may have taken memory there since you measured |

`plan.json` keeps the result. The run also compares plain writing, copying and guessing on the two texts, takes the best if it is
more than 2% better than plain, and names any text that loses more than 5%. Two texts and one minute are little: heat and other texts
may change the result. `latarnik bench` without `--plan` measures seven.

If what the run has taught makes another cut more than 5% better than what the run has just measured, that cut is printed with its
lines and written as a new proposal (`plan.2.json`), and needs a confirming run of its own. If guessing helped, "better" means better
with guessing, and the text says what that cut would cost without. If guessing did not help, only the plain speed counts, and you hear
how to get a plan without the guesser. If the guesser was on a machine of its own, see [Special cases](#special-cases).

`bench --plan` refuses a run that is not the planned one: another model, context, number of threads, guesser, cut, other experts in
RAM on this machine, or another version of Latarnik than the one that was measured, on any machine. It cannot see `--experts-in-ram`
of the far machines.

A far stage reports its own computing time. That number comes over the network, so it is only believed if our own clock allows it. If
a stage reports nothing, more than a stage can report (655 ms per word), or more time than the whole word took, there is no verdict
and nothing is written to the plan. A wrong number that fits into the time of a word cannot be seen.

## What the files say about you

`A.json`, `B.json` and `plan.json` hold the name that you gave, the model of the graphics card, sizes of memory, the version of
llama.cpp, a fingerprint of the model, and times. No address, no computer name, no folder. Addresses from `--address` are only
printed.

The planner treats a card file as data: it checks every number, drops what it does not know, and uses names only as labels. No
file name, folder or command in the printed lines comes from a card file. Names of your own files are printed in double quotes, and
only if they mean nothing else to the command prompt, PowerShell and sh. For any other name, such as one with `%`, `$` or a quote, you
see `SIMPLE_NAME`, and have to rename the file first. Measuring is started by a person on each machine, and
never over the network.

## When something goes wrong

| Message | What to do |
|---|---|
| `only the smallest stage ran well` | Something else uses the card. Close it and measure again. `plan` goes on without a far machine like this |
| `RAM is the limit here` | More blocks would fit if more RAM were free. Close programs there, or take the plan as it is |
| `This card holds less than it says` | Nothing. The plan uses what the card has really held |
| `Readings differ by 23%` | Something else uses the card, or it gets slower as it gets warm. Measure again when it is quiet |
| `The trial stage needs 15.9 GB` | Use another disk: `--work FOLDER` |
| `from an earlier measurement` | A measurement was killed and left its trial stage behind. The next one in that folder deletes it, unless its program still runs on this computer |
| `A.json: it is incomplete` | The measurement was stopped. Measure A again |
| `measured with other code` | Two machines have different versions of Latarnik or llama.cpp. Update, and measure again |
| `Nothing fits` | It says how much graphics memory or RAM is missing, and what a smaller context or no guesser would save |
| `No cut fits. The closest one` | There is room, but not where a block needs it. It names the machine, and how much it misses |
| `I cannot compare this run with the plan` | A far stage reported a time that cannot be. Start it again. If it stays, do not trust that machine |
| `it is not the patched one` | This machine was asked to run a later stage of a `qwen4exp` model with the official library. Measure it as a far machine, and let it be the first |
| `No plan knows of a guesser on a machine of its own` | Nothing. Only writing without guesses is compared with the plan |
| `the far guesser went away` | `bench` has stopped, because its numbers for guessing would be wrong. Look at the window of the guesser, start it again, and repeat the run |
| `the shape of the model but not its weights` | You gave a pattern to a command that needs the real file |

## The one bet

All of this rests on one assumption: a stage that was cut from a pattern is as fast as a real one. Its tensors have the same
sizes, types and shapes, and real numbers in them, but the same rows again and again. `bench/gate.py` tests it on a machine that has
the model: the same blocks, in the order real, pattern, pattern, real.

```
python bench/gate.py big.gguf --blocks 49 52 --engine FOLDER --context 2048
```

It has passed once, on an 8 GB laptop card, with blocks 45 to 51 of the 33B (Q4_K_M, 20.8 GB): 14.06 ms per word with the real
weights, and 14.35 ms from the pattern (+2.0%; up to 5% is a pass; the four runs are in `results/pattern-gate.csv`). That is one card, one dense model and its last blocks. Models with
experts, where a word chooses which weights it reads, have not been through it. If it fails for yours, the pattern can hold one
whole tensor of every kind instead (`PIECE` in `latarnik/gguf.py`). It is then a few gigabytes large, and everything else stays as
it is.

## What else can be wrong

- **Everything else between a measurement and a real run.** The pattern was compared with real weights on one card, and only one
  plan with a real run.
- **The order of plans with a guesser** rests on two cuts of one model. It shows a difference of 3% where 7 to 13% were measured
  (from our notes).
- **A fast card at work and at rest.** The trial keeps a card busy. In the chain it waits between two words, and may run at a lower
  clock. The confirming run shows that, and the plan does not.
- **Free memory on Windows** is read from two sources, and the smaller one counts. Neither has been tested widely.
- **A machine in the middle** receives rows instead of words. It is measured with words, and the difference is taken as zero.
- **One plan** has been confirmed, for three machines and one dense model. No plan for a model with experts has been tried for real.
- It says nothing about reading speed, several texts at once, or a card after an hour of work.
