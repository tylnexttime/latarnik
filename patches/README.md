# Patches for llama.cpp

All of them are for llama.cpp release **b13880 only** (commit 2836c22f3). They are not part of llama.cpp, and Latarnik runs without
them, with one exception that the table names. None of them touches ggml or the CUDA code, so only `llama.dll` (on Linux
`libllama.so`) has to be built again.

| file | what it does | who needs it |
|---|---|---|
| `qwen4exp-stage-input-b13880.patch` | lets a later stage of a `qwen4exp` model take all four streams of the stage before it | everybody who cuts such a model; only the first stage runs on the official library |
| `moe-cache-two-drives-b13880.patch` | (1) reads the experts from two drives side by side | very large models whose blocks are shared between two drives (`latarnik share`) |
| `moe-cache-unmap-b13880.patch` | (2) lets go of the mapped model files after loading, because on Windows they slow the reading | very large models on **Windows**, if experts come from the SSD |
| `moe-cache-two-drives-and-unmap-b13880.patch` | (1) and (2) in one file | the one to take for very large models |

(1) and (2) can also be applied one after the other, in any order. The result is the same as with the one file.

The machines below: **A** is a laptop with an RTX 4090 Laptop GPU (16 GB), 32 GB RAM and two SSDs, one about twice as fast as the
other for small pieces. **B** is a laptop with an 8 GB card, 32 GB RAM and one fast SSD. Both run Windows 11, with a gigabit network
between them. The model is DeepSeek-V4.1-Flash, in an edition with 2 bits (139 GB) or with 4 bits (433 GB).

## (2) Let go of the mapped files

**Why.** llama.cpp maps its model files into memory. Its expert cache then reads missing experts from the same files *past* the system's
cache. On Windows these reads take 1.5 to 2.4 times as long while the file is also mapped, even if nobody uses the mapping any more. We
measured this on three NVMe drives in two Windows 11 laptops, and nowhere else. If nothing was read through the mapping, closing it is
enough. An ordinary read through an ordinary handle has the same effect as a mapping that was read, for as long as that handle is open. You
can see all this on your own computer, without a model: [bench/windows-mapping](../bench/windows-mapping/README.md).

**What it does.** If `LLAMA_MOE_CACHE_UNMAP=1` is set, the library closes the mapping of every file from which only the expert cache
still reads, and its own ordinary handles on these files. Both steps are needed, because llama.cpp has read pages through the mapping while
loading. The addresses stay reserved, so an access by mistake ends the program and cannot return wrong numbers. Without the switch nothing
changes.

**What it brought.** The 2-bit edition, words (tokens) per second while writing:

| text (64 words each) | A alone, without | A alone, **with** | A and B, without | A and B, **with** |
|---|---|---|---|---|
| why is the sea salty | 3.06 | 5.34 | 5.55 | 7.26 |
| a Python function | 2.62 | 4.76 | 4.92 | 6.37 |
| a story about a cable | 3.20 | 5.52 | 5.72 | 7.23 |
| two lighthouses | 3.34 | 5.69 | 6.13 | 7.41 |

- "With" over two laptops is the mean of two rounds. All other numbers are **one run** each. The library
  of these runs had patch (1) in it as well. It had nothing to do there, because no block of this edition was shared between two drives.
- The words were the same with and without the patch.
- A alone: blocks 0 to 19 on the fast SSD and 20 to 39 on the slower one, expert cache 8,500 MiB, RAM for experts 12,288 MiB, batch 3.
- A and B: blocks 0 to 19 on A, 20 to 39 on B, expert cache 8,979 and 3,600 MiB, RAM for experts 12,259 and 14,336 MiB, batch 3.
- So the patch is worth 1.7 to 1.8 times on one laptop, where more experts come from the drives, and 1.2 to 1.3 times on two.
- **The honest bar is the second column**: one laptop with the patch is nearly as fast as two without it. With the patch on both sides,
  two laptops were 1.3 to 1.4 times as fast as one. A alone does not gain from guessing ahead, even with a guesser that is right as often
  as ours (2 bits, one run). Later the same day A alone was slower: 3.7 to 5.2. The table has its best numbers. But we did not search for
  a better setting of A alone, and half of its blocks lay on the slower SSD, so 1.3 to 1.4 is an upper limit.
- At 4 bits we changed other settings between the runs as well, so we give no factor for the patch there.

**Does it change the words?** One part of the 2-bit model ran alone over the same text (30 words read, 64 written), with and without the
switch, and every number that came out was compared bit for bit ([prove.py](../bench/windows-mapping/prove.py)). The control, another batch
size, must differ.

| | outputs the same | control: outputs that differ | ms per word without | with |
|---|---|---|---|---|
| A, blocks 0 to 19 | 140 of 140 (1.9 million numbers) | 128 of 128 | 77.0 (the library before the patch), 76.4, 77.2 | 64.9, 56.4 |
| B, blocks 20 to 39 | 74 of 74 (9.6 million numbers) | 69 of 69 | 71.9 (official library), 71.0 | 57.8, 59.5, 58.7 |
| A, blocks 0 to 19, **patch (2) alone on the official source** | 140 of 140 (1.9 million numbers) | 128 of 128 | 83.1 (official library), 77.9 | 55.8 |

One run for each time. The file here is the second version of the patch: two readers had found that the first one left the model files
unprotected after closing the mapping. The first row was made with the first version, and the 58.7 ms on B with the second; both of these
libraries had patch (1) in them as well. The last row is the test of the patch as it stands here, against the library of the official
release; 20 of 23 files were released.

**How to see that it works.** Set the variable before you start the program (`set LLAMA_MOE_CACHE_UNMAP=1`, in PowerShell
`$env:LLAMA_MOE_CACHE_UNMAP=1`). Latarnik then shows a line such as
`unmap_experts: 20 of 22 files unmapped, 64.47 GiB`. If it says that none of the files could be unmapped, nothing was gained.

**The speed comes back only if all of this is true:** `LLAMA_MOE_CACHE_UNMAP=1` is set, the system is Windows, the library says
`direct I/O on` (it does so when the experts are larger than 1.2 times the free RAM), and no experts are pinned in place. On Windows llama.cpp pins
some in place when it has no RAM tier, so give `--expert-ram`.

**What it does not do, and what to know before:**

- The makers of [Strata](https://github.com/Niko1221/Strata) knew the same brake and the same cure long before us, in October 2026 at the latest. We wrote our patch without using theirs.
- On Linux the patch does nothing, and we have not measured whether Linux has such an effect at all. The same is true for macOS.
- It helps only while experts come from a drive.
- It can let go of a file only if nothing but experts is used from it in RAM. That is so for the files of one block that `latarnik blocks`
  writes. A model in one single file also holds the table of words, which llama.cpp keeps in RAM, so that file stays mapped. (We read this
  in the source. We have not tried it.)
- As long as the program runs, Windows lets nobody change, rename or delete the released files. Others can read them.
- There is no second way any more: if a read fails, the program ends with a message. A batch that does not fit into the expert cache is
  refused with an error. Without the patch both would go on through the mapping, slowly.
- **Your drives work harder. Watch their temperature.** With the patch and 4 bits, A's fast SSD went from 53 to 80 degrees Celsius in five
  minutes. With guessing ahead as well it reached 86 in four minutes, and we stopped that run. Its warning limit is 85.

## (1) Two drives side by side

**Why.** An expert has three matrices. `latarnik share` lays one of them on a second drive, so that both drives can read at the same time.
But llama.cpp asks for the pieces file by file. When many experts are missing, its eight threads are first all busy with one drive and
then all with the other.

**What it does.** It puts the pieces of all files in a mixed order, in proportion to their number. 31 added lines in one file. If all
pieces come from one file, nothing changes.

**What it brought.** The 4-bit edition over A (blocks 0 to 26, shared between its two SSDs) and B (27 to 39), one run each. Expert cache
about 9,000 and 3,700 MiB, RAM for experts 12,288 and 8,192 MiB. Patch (2) did not exist yet.

| text | words per second, without | with | A reads the question, seconds, without | with |
|---|---|---|---|---|
| why is the sea salty | 2.02 | 2.10 | 5.5 | 4.2 |
| a Python function | 1.83 | 1.90 | 8.2 | 6.1 |
| a story about a cable | 2.05 | 2.11 | 8.6 | 6.3 |
| two lighthouses | 2.04 | 2.09 | 14.1 | 10.7 |
| say hello (12 words) | 2.23 | 2.29 | 4.9 | 3.6 |

- Reading a question: 23 to 27% less time on A, for the same bytes. Writing: only 3 to 4% more words per second.
- We had predicted 2.3 words per second and were **wrong**. While writing, only one or two experts of a block are missing, and then the
  first eight pieces already lie on both drives.
- **The honest bar**: A alone with patch (2) later wrote 2.0 to 2.4 words per second at 4 bits while its slower SSD was quick, and 1.4 to
  1.6 while it was slow. So this patch on two laptops without (2) is no better than one laptop with (2).

**Tested:** the whole 4-bit model on A, with shared blocks and this patch, against the official library: 64 of 64 words the same, and no
difference in the scores that we save. All five texts of the table came out word for word the same. If your files lie on one drive, you do
not need this patch.

## What all these numbers do not show

One model family, short texts, one or two runs for each number, no long steady run, and no test of how good the answers are. Two laptops,
both with Windows 11, and three NVMe drives in them.

## For qwen4exp: all streams into a later stage

`qwen4exp-stage-input-b13880.patch`: 27 added lines in three files. Files without the key `qwen4exp.hyper_connection.stage_input` behave as
before. What it was tested on, by the colleague who wrote it, on one RTX 4090 Laptop:

- **Qwen4-35B, cut at blocks 10 and 26,** against the whole model on the official library: 297 places, every score identical bit for
  bit. With only the mean of the four streams, 44 of 297 best words were the same, so the test does see a wrong cut.
- **Qwen3.8-Flash-Next (68 GB), cut at block 32,** the same seven texts that we measured: the same best word at 1,419 of 1,419 places.

It changes other files than (1) and (2), so it can be added to them. We have not run them together.

## Build only llama.dll

You need git and Visual Studio 2022 with "Desktop development with C++" (the free Build Tools are enough; CMake and Ninja come with them).
You do **not** need the CUDA toolkit. Open the "x64 Native Tools Command Prompt for VS 2022":

```
git clone --depth 1 --branch b13880 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply LATARNIK\patches\moe-cache-two-drives-and-unmap-b13880.patch
cmake -S . -B build -G "Ninja Multi-Config" -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF
cmake --build build --config Release --target llama
```

Then copy the folder with the official release b13880 and replace only `llama.dll` in the copy, with `build\bin\Release\llama.dll`. Give this
folder to `--engine`. All other files stay the official ones.

The switches are those of llama.cpp's own Windows release for CUDA; only the target is another. Our library was built with the Microsoft
compiler of Visual Studio 2022 (14.44) and ran beside the official files. We have not repeated these exact lines on a fresh computer, so tell
us if a step is missing.

## Who made them, and the licence

Patch (2) and the one for qwen4exp were written by a colleague. The effect of the mapping was found together: Alder doubted the first number
for the fast drive, the colleague found the reason, and readers of the first version found the missing lock. Patch (1) was made for Latarnik
as well.

The patches contain and change lines of [llama.cpp](https://github.com/ggml-org/llama.cpp), Copyright (c) 2023-2026 The ggml authors. Those
lines stay under llama.cpp's [MIT licence](https://github.com/ggml-org/llama.cpp/blob/b13880/LICENSE), and the author of patch (2) offers the
lines that it adds under the same licence. The text is in [NOTICE](../NOTICE).

What the day's work with these patches brought, step by step: [docs/DEEPSEEK.md](../docs/DEEPSEEK.md), steps 8 and 13 to 17.
