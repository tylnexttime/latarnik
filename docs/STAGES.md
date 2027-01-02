# Models cut into stages: the whole guide

This is the first of two ways to use Latarnik, and the right one for most models. Every machine gets one file with its blocks, a
**stage**. The commands are `info`, `slice`, `verify`, `stage`, `run`, `bench`, with `guesser` if you like; `pattern`, `measure` and `plan`
say where to cut.

**For DeepSeek-V4.1 take the other way**, [BLOCKS.md](BLOCKS.md). The two do not mix: `run` cannot use block files, and `write` cannot use
stages. A program that gets a file of the other kind refuses it.

A **word** here means a token, and a **block** is what llama.cpp calls a layer.

## Which models?

| Architecture | For example | What to know |
|---|---|---|
| `llama`, `qwen3` | Nanbeige4.3, Qwen3 | run in parts on real cards |
| `gemma4` | Gemma 4 26B | without per-layer word tables and shared memory; run in parts on real cards |
| `qwen3moe` | Qwen3 with experts | checked in llama.cpp's source only, never run in parts |
| `qwen4exp` | Qwen3.8-Flash-Next, Qwen4-35B-A3B | every stage but the first needs a patched library, and there is no guessing: see [below](#qwen4exp) |

Everything else is refused, because a wrong cut gives **wrong words without any error**. `latarnik info MODEL.gguf` tells you what it thinks of
your file.

## The example

Two computers on one cable network, both with an NVIDIA card. We call them

- **FAR**: the one with the stronger card. It holds the first and larger part of the model and waits.
- **NEAR**: the one you type on. It holds the last part and the guesser, and opens every connection.

FAR is 192.0.2.10 and NEAR is 192.0.2.20 here. Use your own addresses.

## Step 1: install on both

Python 3.10 or newer, then:

```
git clone https://github.com/tylnexttime/latarnik
cd latarnik
pip install -e .
```

On Linux make a virtual environment first, because Debian and Ubuntu do not let pip install into the system's Python:
`python3 -m venv .venv && . .venv/bin/activate` (on Ubuntu you may need `sudo apt install python3-venv`). Activate it again in
every new terminal. If a command says that `latarnik` is not known, write `python -m latarnik` instead.

You also need the official llama.cpp release [b12994](https://github.com/ggml-org/llama.cpp/releases/tag/b12994) or
[b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880), the same one on both. No other release: the order of
llama.cpp's settings changes, and Latarnik stops when it does not know it. Two archives are needed each time. Their files
must end up in **one** folder (on Linux they unpack into two: move the `libcu*` files next to `libggml-cuda.so`).

| Card | Windows | Linux |
|---|---|---|
| GTX 10 series | `llama-b12994-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` | `llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz` and `cudart-llama-b12994-bin-ubuntu-cuda-12.8-x64.tar.gz` |
| RTX 20 to 40 | either | either |
| RTX 50 | the same names with `13.5` | the same, or with `13.5` |

For b13880 the names are the same with the other number. The Linux archives are built on Ubuntu 24.04, so you need that or something
newer.

## Step 2: get a model and cut it

On either computer. Ours are [Nanbeige4.3-33B](https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF) (`Q3_K_M` is 15.9 GB,
`Q4_K_M` 20.8 GB; the names there begin with `Nanbeige_`) and its small guesser
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (`Q4_K_M`, 2.8 GB, for NEAR only).

### Let the machines measure where to cut

We recommend this. In this example NEAR has the model. On NEAR, type every line in the repository folder, with both model files in it: the
last line that the planner prints also needs `bench/confirm.json` from there. Begin with the model's pattern, a small file with its
shape and almost none of its weights, and copy that to FAR:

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
[PLANNING.md](PLANNING.md) shows how to read a plan. **The planner is new.** For two of our recorded runs it said 7% too little. One plan has been
confirmed by a real run so far: it promised 14.7 tokens per second on three machines, and they wrote 15.0. So believe the run, and not
the plan.

### Or cut by hand

`info` shows the size of every block. Here FAR gets blocks 0 to 48:

```
latarnik info Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf
latarnik slice Nanbeige_Nanbeige4.3-33B-Q3_K_M.gguf --at 49 --out parts
```

Then copy `parts/...stage1of2.gguf` to FAR and `parts/...stage2of2.gguf` to NEAR, each into the folder where you will type the
next command. FAR needs room on its card for its blocks, about a quarter of one more block (the "probe", see
[DESIGN.md](DESIGN.md)), the context memory and about 0.5 GB to spare. NEAR needs its blocks, the output table
(`info` shows it), the context memory, the guesser, and the same 0.5 GB. Fill the stronger card first, but leave room: a
card that is a little too full does not fail, it gets three to five times slower.

## Step 3: open one port

Open it on FAR, for NEAR only, before you start the stage. On Windows, in a PowerShell window opened as administrator:

```
New-NetFirewallRule -DisplayName latarnik -Direction Inbound -Protocol TCP -LocalPort 45100 -RemoteAddress 192.0.2.20 -Action Allow
```

and when you are done, `Remove-NetFirewallRule -DisplayName latarnik`.

If Windows asks whether Python may be reached, neither answer is good. *Yes* opens every port for Python. *No* writes two rules
that **block** Python, and a block wins over the rule above, so NEAR cannot connect. Say no, and if NEAR then cannot connect,
look for those rules as administrator, and remove the ones for the Python you use by adding `| Remove-NetFirewallRule`:

```
Get-NetFirewallRule -DisplayName 'python*' | Where-Object { $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' }
```

Do not switch the firewall off.

On Linux with ufw: `sudo ufw allow from 192.0.2.20 to any port 45100 proto tcp`, and when you are done
`sudo ufw delete allow from 192.0.2.20 to any port 45100 proto tcp`. If `sudo ufw status` says inactive, the rule does nothing,
and only the program's own check of the address is left.

The same step is needed for every program of Latarnik that waits for another machine: `stage`, `guesser`, `hold` and `drafter`.

## Step 4: start the stage on FAR

One line; it prints `ready`:

```
latarnik stage Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage1of2.gguf --engine C:\llama-b12994 --listen 192.0.2.10:45100 --allow 192.0.2.20 --hours 2 --context 2048
```

## Step 5: write on NEAR

One line:

```
latarnik run Nanbeige_Nanbeige4.3-33B-Q3_K_M.stage2of2.gguf --engine C:\llama-b12994 --context 2048 --stage 192.0.2.10:45100 --guesser Nanbeige4.3-3B-Q4_K_M.gguf --template chatml-no-think --prompt "Why does a lighthouse turn?"
```

`--template` wraps your text the way the model was trained: `chatml` (Qwen and many others), `chatml-no-think`, `gemma4`, or
`none`, which sends the text exactly as it is. (`deepseek` is for the other way.) For any other model, write the whole wrapped prompt into a file, with
its start token, and use `--prompt-file`.

## More

- `latarnik same-words BIG.gguf SMALL.gguf` tells you whether a small model can guess for a big one.
- `latarnik verify WHOLE.gguf PART1.gguf PART2.gguf --engine FOLDER` compares the parts with the whole model on one
  computer. `--prompt-file` takes a long text.
- `latarnik bench PART.gguf --engine FOLDER --stage FAR:45100 --context 2048 --words 128 --template chatml-no-think --guesser SMALL.gguf --out result.json`
  measures plain writing, copying and guessing on the seven tasks in `bench/`, in turns. Start it in the repository folder.
- **More computers:** give `slice` more places to cut, and `run` one `--stage` for each far computer, in order. Our three used
  `--at 37 45` with the `Q4_K_M` file.
- **A model in several files** (`...-00001-of-00002.gguf`): give every command the first one, and keep all of them in
  one folder. Every stage becomes one file, and so does the pattern.

### A guesser on a machine of its own

An old card that is too slow to compute can still guess. That computer listens like a stage: first open its port for your address only, as
in step 3, and close it again when you are done. There:

```
latarnik guesser SMALL.gguf --engine FOLDER --listen ITS_ADDRESS:45100 --allow YOUR_ADDRESS --context 2048
```

and in `run` or `bench` write `--far-guesser ITS_ADDRESS:45100` instead of `--guesser`. Nobody asks it anything: it is told the truth as soon
as the truth is known, and sends guesses all the time. If it goes away, `run` goes on without it, only slower, and says so at the end;
`bench` stops. The planner does not know of such a guesser ([PLANNING.md](PLANNING.md) says what to do).

### Models with experts

`--experts-in-ram N` keeps the experts of a stage's first N blocks in that computer's RAM, and `--expert-cache MIB` gives the busiest of them
some graphics memory. Both are llama.cpp's own mechanisms.

Before a stage says `ready`, and before `run` or `bench` writes, Latarnik looks how much of those experts is not in RAM yet. If something is
missing, it reads them all once, or as much of what is missing as there is room for (`--no-warm-up` leaves it out): otherwise every new kind
of text waits for the disk. A big copy on the same computer can push them out of RAM again, and nobody tells you: start the stage afresh
after it.

### qwen4exp

These models (Qwen3.8-Flash-Next, Qwen4-35B-A3B) pass four streams from block to block, and two kinds of blocks take turns. Latarnik knows
how to cut them, with these conditions:

- Only the **first stage runs on the official library**. Every later stage needs llama.cpp b13880 built with the small patch in
  [patches/](../patches/README.md); without it Latarnik refuses. Build that library yourself from the official source, and do not take a ready-made
  one from anybody.
- The first stage must hold the block with the word table: 11.5 GB in the 35B, and 28.8 GB in the one file of the larger model that we have seen.
- No guessing and no copying, because these models cannot take words back freely. `run` and `bench` write them plainly.
- **Shown so far:** a toy model with random weights and six blocks of the 35B on a processor, and one whole real model, the 68 GB
  Qwen3.8-Flash-Next, cut once over two graphics cards. **Not shown:** the whole 35B in parts, or a real model of this kind on three machines.

[DESIGN.md](DESIGN.md#several-streams-qwen4exp) has the details, and [RESULTS.md](RESULTS.md), section 5, the speeds.
