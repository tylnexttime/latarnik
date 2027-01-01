# Latarnik

**One language model over several machines on an ordinary home network. A dense 33B that fits on none of our graphics
cards ran 2.8 to 4.4 times as fast as on the strongest card alone. Most of that comes from using a second card at all, which
llama.cpp's own RPC mode does too. Against RPC at its best setting for each task, Latarnik, with an old third machine that only
guesses, was 8 to 28% faster on six of seven tasks and 11% slower on one.**

*Latarnik* is Polish for a lighthouse keeper. One machine keeps the light: it holds the last part of the model, guesses
the next words and keeps the truth. The others hold the rest and work on the guesses before anybody knows whether they
are right.

**Status: 0.2.1, 2 January 2027, a working prototype, two days old.** Measured on one home network with a handful of
models. Read [What it does not do](#what-it-does-not-do) before you build on it.

## What it showed

A 33B model of 20.8 GB (Nanbeige4.3-33B, Q4_K_M, dense) fits on none of our three graphics cards. On the strongest one alone,
an RTX 4090 Laptop with 16 GB, eleven of its layers have to run on the processor, and the card waits for them. We gave that
part, and five layers more, to a second laptop with an 8 GB card over an ordinary 1 Gbps cable. A third machine, a desktop with
a GTX 1070 from 2016, holds nothing of the model. It runs a small one (3B) that guesses the next words, all the time and without
being asked.

Tokens per second, 128 tokens out, greedy, seven tasks ([bench/tasks.json](bench/tasks.json)):

| Task | Best single card | llama.cpp RPC, best of eight settings | Latarnik, one setting | Against the card | Against RPC |
|---|---|---|---|---|---|
| code-edit | 26.4 | **83.7** | 74.3 | 2.8x | -11% |
| sql-edit | 11.7 | 44.3 | **51.5** | 4.4x | +16% |
| summary | 7.1 | 19.0 | **24.4** | 3.4x | +28% |
| explain | 7.1 | 19.2 | **22.4** | 3.1x | +17% |
| plan | 7.0 | 19.0 | **21.8** | 3.1x | +14% |
| email | 7.1 | 19.0 | **20.6** | 2.9x | +8% |
| story | 7.1 | 19.3 | **21.2** | 3.0x | +10% |

- **The single card** was measured by a colleague on their own machine: first a search for the best number of layers on the card,
  then plain writing and one copying setting, two runs per task; the better one counts. The small model was not tried there, because
  the card had no room for it.
- **RPC**, eight settings. Four ran on the same two laptops without the small model. Four had it: in three of them it sat on the second
  laptop, and the GTX 1070 had to take 8 layers of the big model to make room; in one it sat on the GTX 1070. Per task its best setting
  counts. That was always one on two machines without the small model: with it RPC became slower (7 to 11 on a story), because there
  every machine waits for every guess. On code-edit it was faster than we are. It copies up to 64 tokens at a time and we copy 24, which
  may be one reason; we have not tried 64. In those runs it also wrote another text than in its plain runs.
- **Latarnik:** medians of three runs, one setting for everything. Without any guessing it writes 18.5 to 18.6 tokens per second
  here, and RPC 19.0 to 19.3.
- **An old card as a calculator:** when the GTX 1070 held eight blocks instead, and the small model moved to the second laptop,
  plain writing fell to 16, and five of the seven tasks were slower than in the table.

**The smaller version of the same model** (Q3_K_M, 15.9 GB) nearly fits on the strong card. There two machines were 1.08 to
1.72 times as fast as that card alone.

**A 4B model that fits on one card** ran on another pair, the 8 GB laptop and the GTX 1070. That pair was 19% faster than the
8 GB laptop alone on code, about equal on a summary, and 17% *slower* on a story. (The laptop alone was tried with only three
settings.) So, for the dense models we tried: the less the model fits, the more another machine brings.

**A 68 GB model with experts on two laptops.** Qwen3.8-Flash-Next (the Swift 1.5 edition, IQ2_XS) fits neither into the memory of
the RTX 4090 laptop nor into that of the second one. Cut after 32 of its 48 blocks, all its experts have room in the memory of both
together. Only its large word table is still read from the disk, a few rows at a time. Plain writing, no guessing, tokens per
second, one run each:

| New text | The strong laptop alone, llama.cpp | Both laptops, Latarnik | |
|---|---|---|---|
| clock | 11.5 | 21.5 | 1.9x |
| shelf | 15.5 | 29.3 | 1.9x |
| prime | 7.7 | 29.1 | 3.8x |

One of us wrote [these texts](bench/tasks-sealed.json) and gave the other one only their checksum before the run. The two laptops
together ran each of them exactly once. The strong laptop alone ran each of them twice, and the second run counts: we threw the first one
away, because a copy was writing to the same drive. That may flatter it a little.

Before the first word, Latarnik makes sure that the experts are in RAM. The strong laptop read them in 3 seconds; on the second one
llama.cpp had read them already while loading. We think that this makes the difference: the evening before, without it, three other new
texts ran at 15 to 21 tokens per second, 1.1 to 1.6 times the strong laptop alone. But those were other texts, one run each, with a slightly
different setting. The first text after the start was still slower than the other two. That was clock, whose first word also took 4
seconds instead of 1.3. The extra time was spent on the strong laptop, and we do not know yet on what.

On our seven tasks, when each text came for the second time, both laptops wrote 27 to 30 tokens per second, and the strong one alone 6.6
to 14.7 (2.0 to 4.4 times in the same round, 2.0 to 3.8 against its best run). These runs, and those of the evening before, used a setting
of llama.cpp on the second laptop that our commands do not offer, its RAM store for experts. We have not tried llama.cpp's own RPC mode on
this model, so these numbers do not show what Latarnik itself adds. Cutting this kind of model needs one small [patch](patches) to
llama.cpp b13880, for every machine but the first: see [docs/DESIGN.md](docs/DESIGN.md).

**It does not always pay.** A 26B model with experts (11.4 GB) is too big for either 8 GB card. The 8 GB laptop alone, with
the experts of 12 blocks in RAM, wrote about 47 tokens per second. Together with the GTX 1070 it wrote 42 to 45 with our
prototype, without guessing, and about 50 with llama.cpp's own RPC mode.

**On that pair and the 4B model** Latarnik was 8 to 18% faster than RPC on four tasks, equal on one, and 6 to 7% slower on two.
Without any guessing RPC was faster there, about 65 against 52 tokens per second.

[docs/RESULTS.md](docs/RESULTS.md) has every condition, the places where the two sides differ, and what we got wrong.

In this project a **word** means a token, and a **block** is what llama.cpp calls a layer.

## How it works

1. **Cut.** `latarnik slice` writes a GGUF file into stages. Every machine gets only its own part.
2. **Overlap.** In a plain split the machines take turns, and each waits for the others. Here the last stage sends guessed
   words ahead, so the first stage works on the next words while the last one still checks the earlier ones.
3. **Guess.** Two guessers: one copies when the text repeats itself, the other is an optional small model with the same
   vocabulary, on the same machine or on one of its own. It stops as soon as it is not sure.
4. **Nobody waits for a full tray.** A word is sent as soon as it is known or guessed. Every stage takes whatever has
   arrived as one batch.
5. **Forget.** When a guess is wrong, one number on the wire (the epoch) makes all later guesses void, and every stage
   forgets them.

The big model checks every guess, so every word that is written is its own choice. But graphics cards round a little
differently when they compute several words at once, and probably also from one card to another. Where two words score almost
the same, the text can take another turn. In the table above that happened in 7 of 21 texts, and two runs of the same task were
not always identical.
llama.cpp's own speculation does this too. [docs/DESIGN.md](docs/DESIGN.md) explains the details.

## Try it

Two computers on one cable network, both with an NVIDIA card. We call them

- **FAR**: the one with the stronger card. It holds the first and larger part of the model and waits.
- **NEAR**: the one you type on. It holds the last part and the guesser, and opens every connection.

**1. Install on both.** Python 3.9 or newer, then:

```
git clone https://github.com/tylnexttime/latarnik
cd latarnik
pip install -e .
```

On Linux make a virtual environment first, because Debian and Ubuntu do not let pip install into the system's Python:
`python3 -m venv .venv && . .venv/bin/activate` (on Ubuntu you may need `sudo apt install python3-venv`). Activate it again in
every new terminal.

You also need the official llama.cpp release [b12994](https://github.com/ggml-org/llama.cpp/releases/tag/b12994) or
[b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880), the same one on both. No other release: the order of
llama.cpp's settings changes, and Latarnik stops when it does not know it. Two archives are needed each time. Their files
must end up in **one** folder (on Linux they unpack into two: move the `libcu*` files next to `libggml-cuda.so`).

| Card | Windows | Linux |
|---|---|---|
| GTX 10 series | `llama-b12994-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` | `llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz` and `cudart-llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz` |
| RTX 20 to 40 | either | either |
| RTX 50 | the same names with `13.5` | the same, or with `13.5` |

The Linux archives are built on Ubuntu 24.04, so you need that or something newer.

If a command says that `latarnik` is not known, write `python -m latarnik` instead.

**2. Get a model and cut it** (on either computer). Ours are
[Nanbeige4.3-33B](https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF) (`Q3_K_M` is 15.9 GB, `Q4_K_M` 20.8 GB; the
names there begin with `Nanbeige_`) and its small guesser
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (`Q4_K_M`, 2.8 GB, for NEAR only).

*Where to cut?* We recommend that you let the machines measure it. In this example NEAR has the model. On NEAR, type every line in the
repository folder, with both model files in it: the last line that the planner prints also needs `bench/confirm.json` from there. Begin
with the model's pattern, a small file with its shape and almost none of its weights, and copy that to FAR:

```
latarnik pattern Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf
```

Let each computer try a few stages on its own card, the first line on FAR and the second on NEAR:

```
latarnik measure Nanbeige_Nanbeige4.3-33B-Q3_K_M.pattern.gguf --engine C:\llama-b12994 --context 2048 --out FAR.json
latarnik measure Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf --last --guesser Nanbeige4.3-3B-Q4_K_M.gguf --engine C:\llama-b12994 --context 2048 --out NEAR.json
```

Bring `FAR.json` to NEAR, and plan there:

```
latarnik plan Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf FAR.json NEAR.json --address FAR=192.0.2.10 --address NEAR=192.0.2.20
```

This proposes a cut and prints every line to type from here on: `slice`, `stage`, and a short run that compares the plan with what
really happens and ends with a line like the one in step 5. You still have to open the port first (step 3).
[docs/PLANNING.md](docs/PLANNING.md) shows how to read a plan. **The planner is new.** For two of our recorded runs it said 7% too
little. One plan has been confirmed by a real run so far: it promised 14.7 tokens per second on three machines, and they wrote 15.0. So believe the run, and not the
plan.

*Or cut by hand.* `info` shows the size of every block. Here FAR gets blocks 0 to 48:

```
latarnik info Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf
latarnik slice Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf --at 49 --out parts
```

Then copy `parts/...stage1of2.gguf` to FAR and `parts/...stage2of2.gguf` to NEAR, each into the folder where you will type the
next command. FAR needs room on its card for its blocks, about a quarter of one more block (the "probe", see
[docs/DESIGN.md](docs/DESIGN.md)), the context memory and about 0.5 GB to spare. NEAR needs its blocks, the output table
(`info` shows it), the context memory, the guesser, and the same 0.5 GB. Fill the stronger card first, but leave room: a
card that is a little too full does not fail, it gets three to five times slower.

**3. Open one port on FAR for NEAR only.** In these examples FAR is 192.0.2.10 and NEAR is 192.0.2.20; use your own
addresses. Do this before you start the stage. On Windows, in a PowerShell window opened as administrator:

```
New-NetFirewallRule -DisplayName latarnik -Direction Inbound -Protocol TCP -LocalPort 50100 -RemoteAddress 192.0.2.20 -Action Allow
```

and when you are done, `Remove-NetFirewallRule -DisplayName latarnik`.

If Windows asks whether Python may be reached, neither answer is good. *Yes* opens every port for Python. *No* writes two rules
that **block** Python, and a block wins over the rule above, so NEAR cannot connect. Say no, and if NEAR then cannot connect,
look for those rules as administrator, and remove the ones for the Python you use by adding `| Remove-NetFirewallRule`:

```
Get-NetFirewallRule -DisplayName 'python*' | Where-Object { $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' }
```

Do not switch the firewall off.

On Linux with ufw: `sudo ufw allow from 192.0.2.20 to any port 50100 proto tcp`, and when you are done
`sudo ufw delete allow from 192.0.2.20 to any port 50100 proto tcp`. If `sudo ufw status` says inactive, the rule does nothing,
and only the stage's own check of the address is left.

**4. Start the stage on FAR** (one line; it prints `ready`):

```
latarnik stage Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage1of2.gguf --engine C:\llama-b12994 --listen 192.0.2.10:50100 --allow 192.0.2.20 --hours 2 --context 2048
```

**5. Write on NEAR** (one line):

```
latarnik run Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage2of2.gguf --engine C:\llama-b12994 --context 2048 --stage 192.0.2.10:50100 --guesser Nanbeige4.3-3B-Q4_K_M.gguf --template chatml-no-think --prompt "Why does a lighthouse turn?"
```

`--template` wraps your text the way the model was trained: `chatml` (Qwen and many others), `chatml-no-think`, `gemma4`, or
`none`, which sends the text exactly as it is. For any other model, write the whole wrapped prompt into a file, with its start
token, and use `--prompt-file`.

**More:**

- `latarnik same-words BIG.gguf SMALL.gguf` tells you whether a small model can guess for a big one.
- `latarnik verify WHOLE.gguf PART1.gguf PART2.gguf --engine FOLDER` compares the parts with the whole model on one
  computer. `--prompt-file` takes a long text.
- `latarnik bench PART.gguf --engine FOLDER --stage FAR:50100 --context 2048 --words 128 --template chatml-no-think --guesser SMALL.gguf --out result.json`
  measures plain writing, copying and guessing on the seven tasks in `bench/`, in turns. Start it in the repository folder.
- **A guesser on a machine of its own.** An old card that is too slow to compute can still guess. That computer listens like a
  stage: first open its port for your address only, as in step 3, and close it again when you are done. There: `latarnik guesser
  SMALL.gguf --engine FOLDER --listen ITS_ADDRESS:50100 --allow YOUR_ADDRESS --context 2048`, and in `run` or `bench` write
  `--far-guesser ITS_ADDRESS:50100` instead of `--guesser`. Nobody asks it anything: it is told the truth as soon as the truth
  is known, and sends guesses all the time. If it goes away, `run` goes on without it, only slower, and says so at the end;
  `bench` stops. The planner does not know of such a guesser ([docs/PLANNING.md](docs/PLANNING.md) says what to do).
- More computers: give `slice` more places to cut, and `run` one `--stage` for each far computer, in order. Our three used
  `--at 37 45` with the `Q4_K_M` file.
- A model that is stored in several files (`...-00001-of-00002.gguf`): give every command the first one, and keep all of them in
  one folder. Every stage becomes one file, and so does the pattern.
- Models with experts: `--experts-in-ram N` keeps the experts of a stage's first N blocks in that computer's RAM, and
  `--expert-cache MIB` gives the busiest of them some graphics memory. Both are llama.cpp's own mechanisms. Before a stage
  says `ready`, and before `run` or `bench` writes, Latarnik looks how much of those experts is not in RAM yet. If something is missing,
  it reads them all once, or as much of what is missing as there is room for (`--no-warm-up` leaves it out): otherwise every new kind of
  text waits for the disk. A big copy on the same computer can push them out of RAM again, and nobody tells you: start the stage afresh
  after it.

## Safety

**Only on a home network that you trust.** Two programs listen: `latarnik stage` and `latarnik guesser`. Each accepts
connections from one address, checks every message, runs nothing from the wire and stops by itself when its time is over. But
they have **no password and no encryption**. An address is not proof of who is calling, everybody who uses that computer is let
in, and somebody on your network who can listen in can read the text, or change it. The far computers themselves see the text
too: the first stage, and a guesser on a machine of its own, receive your whole prompt and every word that is written. And each
stage can change the answer without a trace. A guesser cannot put a word of its own into it, because every guess is checked, but
it can stop the text. Use only computers whose owners may read what you write. On each of them open one port, for one address,
for as long as you need it. Never put a stage or a guesser on the internet; both refuse addresses that are not private.

**Only model files from people you trust.** llama.cpp reads them in native code, and its authors advise a sandbox for unknown
ones. A pattern or a stage that somebody hands you is such a file too. Compare the checksum with the one on the model's page.
And because Latarnik is tied to certain releases, llama.cpp's later security fixes reach you only when Latarnik moves on.

## What it does not do

- **It cuts only five architectures:** `llama`, `qwen3`, `qwen3moe`, `gemma4` (without per-layer word tables and
  shared memory) and, with the conditions below, `qwen4exp`. We have run four of them in parts; `qwen3moe` is checked in
  llama.cpp's source only. Everything else is refused, because a wrong cut gives **wrong words without any error**. Examples
  of what goes wrong: models that pass several streams from block to block, that alternate kinds of blocks by number, or that
  run their blocks twice.
- **`qwen4exp`** (Qwen3.8-Flash-Next, Qwen4-35B-A3B) does two of these things, and Latarnik knows how to cut it. But only the
  **first stage runs on the official library**. Every later stage needs llama.cpp b13880 built with the small patch in
  [patches/](patches); without it Latarnik refuses. Build that library yourself from the official source, and do not take a ready-made
  one from anybody. Shown so far: a toy model with random weights and six blocks of the 35B on a processor, and one whole real model,
  the 68 GB Qwen3.8-Flash-Next, cut once over two graphics cards. Not shown: the whole 35B in parts, or a real model of this kind on
  three machines. The first stage must hold the block with the word table (11.5 GB in the 35B, and 28.8 GB in the one file of the
  larger model that we have seen), and there is no guessing and no copying. See [docs/DESIGN.md](docs/DESIGN.md).
- No guessing on models with recurrent layers, which cannot take words back freely. `run` and `bench` write them plainly.
- One user, one text at a time, greedy choice only. No server, no sampling, no chat.
- **Only one plan of `latarnik plan` has been confirmed by a real run.** It plans for one graphics card per machine, and for a guesser
  only on the machine you type on.
- One network, three cards, four models, two days. Your numbers will differ.

## What comes next

- Plans that know of a guesser on a machine of its own, and more confirmed ones.
- Models whose experts do not fit into the memory of all machines together.
- Faster links, such as 40 Gbps over Thunderbolt or USB4, may ask for another cut and another way to talk. We have none, so
  we claim nothing about them. If you try one, tell us.

## Did this exist before?

The ideas did. Keeping pipeline stages busy with guessed words is well studied: PipeInfer, FlowSpec, SpecPipe and others.
Mesh-LLM's Skippy does it in a mature project, and if you want something to rely on, start there. A plain split over two NVIDIA cards on
gigabit Ethernet [was measured in 2024](https://github.com/ggml-org/llama.cpp/pull/6829#issuecomment-2104437352). What we
looked for and did not find was guessing ahead on such cards, in separate home machines at 1 Gbps.
[docs/RESEARCH.md](docs/RESEARCH.md) has the sources, with what a second reader made of them.

## Tests

`python -m unittest discover -s tests` needs no graphics card. Toy stages whose next word depends on every earlier word
run over real connections with random delays and wrong guesses: if a stage forgets too much or too little, the text changes.
The planner is tested against the recorded runs, against 1,800 made-up clusters whose cards may hold less than they say, and from
the first command to the last with toy machines.

With `LATARNIK_ENGINE` set to a folder with llama.cpp b13880, `tests/test_streams.py` also makes a tiny `qwen4exp` model, cuts it
in many ways and compares every number with the whole. It runs on the processor in a few seconds. All tests together take about
two minutes.

## Who made this

Latarnik is a collaboration between **Chris Tyl** ([tylnexttime](https://github.com/tylnexttime)) and **Alder**, an AI
collaborator (Anthropic's Claude, working with a persistent memory across sessions). The idea is Chris's, and so are two
questions that turned it: can llama.cpp's RPC mode be beaten, and why should the work be shared evenly at all? Alder
designed and wrote it. Two colleagues, also Claude, measured the single card, lent a graphics card and found several of
our mistakes. The mistakes are in the results too.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). llama.cpp is MIT-licensed and not included; the patch in
[patches/](patches) contains some of its lines, see the notice.
