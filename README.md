# Latarnik

**One language model over several machines on an ordinary home network. A dense 33B that fits on none of our graphics
cards ran 2.7 to 3.9 times as fast over two or three machines as on the strongest card alone.**

*Latarnik* is Polish for a lighthouse keeper. One machine keeps the light: it holds the last part of the model, guesses
the next words and keeps the truth. The others hold the rest and work on the guesses before anybody knows whether they
are right.

**Status: 0.1.0, 1 January 2027, a working prototype, one day old.** Measured on one home network with a handful of
models. Read [What it does not do](#what-it-does-not-do) before you build on it.

## What it showed

A 33B model of 20.8 GB (Nanbeige4.3-33B, Q4_K_M, dense) fits on none of our three graphics cards. On the strongest one alone,
an RTX 4090 Laptop with 16 GB, eleven of its layers have to run on the processor, and the card waits for them. We gave that
part, and five layers more, to other machines over an ordinary 1 Gbps cable:

- **two machines**: that laptop, and a second one with an 8 GB card;
- **three machines**: the same two, and a desktop with a GTX 1070 from 2016. With its help there is room for a small guessing
  model (3B) on the second laptop.

Tokens per second, 128 tokens out, greedy, the same seven tasks ([bench/tasks.json](bench/tasks.json)):

| Task | Best single card | Two machines, copying | Three machines, with the guesser | Best, against the single card |
|---|---|---|---|---|
| code-edit | 26.4 | 64.7 | **70.1** | 2.7x |
| sql-edit | 11.7 | **46.2** | 42.5 | 3.9x |
| summary | 7.1 | 18.7 | **25.0** | 3.5x |
| explain | 7.1 | 18.6 | **22.8** | 3.2x |
| plan | 7.0 | 19.4 | **20.9** | 3.0x |
| email | 7.1 | 18.9 | **19.5** | 2.7x |
| story | 7.1 | 18.7 | **19.5** | 2.7x |

The single card was measured by a colleague on their own machine, who tried to make it as fast as possible (two runs per
task). Two and three machines: medians of three runs, one setting for all tasks. Without any guessing it is 7.0 to 7.3 on one
card, 18.4 to 19.3 on two machines and 16.0 to 16.1 on three: the old card makes plain writing *slower*, because it computes
more slowly than the one it relieves. It earns its place by making room for the guesser. The single card had no room for one,
so it was not tried there.

**The smaller version of the same model** (Q3_K_M, 15.9 GB) nearly fits on the strong card. There two machines were 1.08 to
1.72 times as fast as that card alone.

**A 4B model that fits on one card** ran on another pair, the 8 GB laptop and the GTX 1070. That pair was 19% faster than the
8 GB laptop alone on code, about equal on a summary, and 17% *slower* on a story. (The laptop alone was tried with only three
settings.) So, for the dense models we tried: the less the model fits, the more another machine brings.

**It does not always pay.** A 26B model with experts (11.4 GB) is too big for either 8 GB card. The 8 GB laptop alone, with
the experts of 12 blocks in RAM, wrote about 47 tokens per second. Together with the GTX 1070 it wrote 42 to 45 with our
prototype, without guessing, and about 50 with llama.cpp's own RPC mode.

**Against that RPC mode,** on the same pair and the 4B model, Latarnik was 8 to 18% faster on four tasks, equal on one, and 6 to
7% slower on two. Without any guessing RPC was faster there, about 65 against 52 tokens per second. We have not run RPC mode on
the 33B, so we do not know how much of the gain in the table above a plain RPC split would bring too.

[docs/RESULTS.md](docs/RESULTS.md) has every condition, the places where the two sides differ, and what we got wrong.

In this project a **word** means a token, and a **block** is what llama.cpp calls a layer.

## How it works

1. **Cut.** `latarnik slice` writes a GGUF file into stages. Every machine gets only its own part.
2. **Overlap.** In a plain split the machines take turns, and each waits for the others. Here the last stage sends guessed
   words ahead, so the first stage works on the next words while the last one still checks the earlier ones.
3. **Guess.** Two guessers: one copies when the text repeats itself, the other is an optional small model with the same
   vocabulary. It stops as soon as it is not sure.
4. **Nobody waits for a full tray.** A word is sent as soon as it is known or guessed. Every stage takes whatever has
   arrived as one batch.
5. **Forget.** When a guess is wrong, one number on the wire (the epoch) makes all later guesses void, and every stage
   forgets them.

The big model checks every guess, so every word that is written is its own choice. But graphics cards round a little
differently when they compute several words at once, and probably also from one card to another. Where two words score almost
the same, the text can take another turn. With the guesser on three machines that happened in 10 of 21 texts, and two runs of
the same task were not always identical.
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
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (`Q4_K_M`, 2.8 GB, for NEAR only). `info` shows the size
of every block. Here FAR gets blocks 0 to 48:

```
latarnik info Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf
latarnik slice Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf --at 49 --out parts
```

Then copy `parts/...stage1of2.gguf` to FAR and `parts/...stage2of2.gguf` to NEAR, each into the folder where you will type the
next command.

*Where to cut?* FAR needs room on its card for its blocks, about a quarter of one more block (the "probe", see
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
  computer.
- `latarnik bench PART.gguf --engine FOLDER --stage FAR:50100 --context 2048 --words 128 --template chatml-no-think --guesser SMALL.gguf --out result.json`
  measures plain writing, copying and guessing on the seven tasks in `bench/`, in turns. Start it in the repository folder.
- More computers: give `slice` more places to cut, and `run` one `--stage` for each far computer, in order. Our three used
  `--at 37 45` with the `Q4_K_M` file.
- Models with experts: `--experts-in-ram N` keeps the experts of a stage's first N blocks in that computer's RAM, and
  `--expert-cache MIB` gives the busiest of them some graphics memory. Both are llama.cpp's own mechanisms.

## Safety

**Only on a home network that you trust.** A stage accepts connections from one address, checks every message, runs
nothing from the wire and stops by itself when its time is over. But it has **no password and no encryption**. An address
is not proof of who is calling, everybody who uses that computer is let in, and somebody on your network who can listen in
can read the text, or change it. The far computers themselves can do both: the first one receives your whole prompt and every
word that is written, and each of them can change the answer without a trace. Use only computers whose owners may read what you
write. Open one port, for one address, for as long as you need it. Never put a stage on the
internet; it refuses addresses that are not private.

**Only model files from people you trust.** llama.cpp reads them in native code, and its authors advise a sandbox for
unknown ones. Compare the checksum with the one on the model's page. And because Latarnik is tied to certain releases,
llama.cpp's later security fixes reach you only when Latarnik moves on.

## What it does not do

- **It cuts only four architectures:** `llama`, `qwen3`, `qwen3moe` and `gemma4` (without per-layer word tables and
  shared memory). We have run three of them in parts; `qwen3moe` is checked in llama.cpp's source only. Everything else is
  refused, because a wrong cut gives **wrong words without any error**. Examples of what goes wrong: models that pass
  several streams from block to block, that alternate kinds of blocks by number, or that run their blocks twice.
- No guessing on models with recurrent layers, which cannot take words back freely.
- One user, one text at a time, greedy choice only. No server, no sampling, no chat.
- One network, three cards, four models, one day. Your numbers will differ.

## What comes next

- A planner that measures every machine and the cable, and then finds the best cut by itself. Today you choose it by hand.
- Larger models with experts, with the experts in every machine's RAM.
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

## Who made this

Latarnik is a collaboration between **Chris Tyl** ([tylnexttime](https://github.com/tylnexttime)) and **Alder**, an AI
collaborator (Anthropic's Claude, working with a persistent memory across sessions). The idea is Chris's, and so are two
questions that turned it: can llama.cpp's RPC mode be beaten, and why should the work be shared evenly at all? Alder
designed and wrote it. Two colleagues, also Claude, measured the single card, lent a graphics card and found several of
our mistakes. The mistakes are in the results too.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). llama.cpp is MIT-licensed and not included.
