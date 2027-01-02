# Mapped files slow down reading on Windows

A program can read a file *past* the system's cache, straight from the drive. On Windows this becomes slow as soon as the same file is also
mapped into memory, even if nobody uses the mapping. llama.cpp does both at the same time when a model with experts is larger than the RAM:
it maps the model files, and its expert cache reads missing experts past the system's cache.

These small programs show the effect on any Windows computer. They need Python 3.9 or newer and nothing else (only `prove.py` needs more). They
only read your files. `make_files.py` is the one that writes, and only into a new folder of its own.

| program | what it does | time |
|---|---|---|
| `make_files.py FOLDER` | makes three files of random bytes, 3.2 GB, if you have no large model at hand | seconds |
| `bursts.py FOLDER` | how fast a drive delivers the experts of one block: small bursts with pauses between them, as llama.cpp does it | 15 s |
| `mapped.py FOLDER` | the proof, step by step: the same measurement while the files are open, mapped, read, and closed again | 30 s |
| `prove.py` | does a changed library change a single number? Runs one part of a real model and compares bit for bit | minutes |

```
python make_files.py D:\test-files
python mapped.py D:\test-files
```

Then delete the folder. If you have a model on the drive, use its folder or a pattern such as `"D:\my-model\*.gguf"`, and close every program
that has the files open. `--help` shows the other sizes that you can choose: of the matrices, the pieces, the threads, the files.

## What we measured

`mapped.py` on B (a laptop with one fast NVMe drive, Windows 11, NTFS), three files of 1 GiB from `make_files.py`, one run. The numbers are
GB/s when 1, 2 or 4 experts of a block are missing. An expert here has three matrices of 2.75 MiB, as in the 2-bit edition of
DeepSeek-V4.1-Flash.

| step | 1 | 2 | 4 | against the first line |
|---|---|---|---|---|
| held by nobody else | 5.19 | 6.28 | 6.70 | 100% |
| each file opened once more, the ordinary way, nothing read | 5.47 | 6.27 | 6.68 | 100% |
| + a section (the mapping itself), no view of it | 3.42 | 3.61 | 3.89 | **60%** |
| + a view of each whole file, no page touched | 3.50 | 3.79 | 3.82 | **61%** |
| views and sections closed, files still open, nothing was read through them | 5.42 | 6.28 | 6.72 | 101% |
| + a view again, and one page in 16 MiB read through it | 3.43 | 3.70 | 3.91 | **61%** |
| views and sections closed, files still open, pages were read | 3.57 | 3.87 | 3.80 | **61%** |
| all closed | 5.36 | 6.26 | 6.71 | 100% |
| 4 KiB read the ordinary way, files still open | 3.54 | 3.80 | 3.75 | **61%** |
| all closed | 5.28 | 6.27 | 6.72 | 100% |
| only a second handle left open, nothing was read through the mapping | 5.49 | 6.29 | 6.73 | 100% |
| only a second handle left open, one page was read through the mapping | 3.67 | 4.10 | 4.30 | **66%** |
| all closed | 5.31 | 6.24 | 6.67 | 100% |

The last column is made from the median times of the bursts. The GB/s are made from the mean times.
We ran it three times like this, and the colleague's version once. The slow lines lay between 54 and 67% of the first one, the quick ones
between 98 and 102%.

Measured before, with the real files of the 2-bit edition and a first version of the program, one run each:

| | 1 | 2 | 4 |
|---|---|---|---|
| A, fast SSD, held by nobody else | 5.6 GB/s | 6.3 | 6.7 |
| A, fast SSD, with a section | 3.2 GB/s | 3.5 | 3.8 |
| B, held by nobody else | 1.6 ms | 2.8 | 5.2 |
| B, with a section or a view | 2.5 to 2.9 ms | 4.3 | 8.1 |
| B, after closing | 1.6 ms | 2.8 | 5.1 |

A is the other laptop, also with Windows 11. Its second, slower SSD had its turn later: `mapped.py` with the real files, two runs, and nobody else had
them open. Milliseconds for 1, 2 and 4 missing experts:

| A, slow SSD | run 1 | run 2 |
|---|---|---|
| all closed | 3.2 / 5.4 / 10.1 | 3.1 / 5.4 / 10.1 |
| a section on each file, no view | 6.1 / 12.1 / 24.2 | 6.1 / 12.1 / 24.0 |
| closed again, nothing was read through it, files still open | 3.3 / 5.9 / 10.8 | 3.3 / 5.8 / 10.8 |
| closed again, pages were read, files still open | 6.0 / 11.7 / 23.5 | 6.0 / 11.8 / 23.4 |
| only a second handle left, one page was read | 5.9 / 11.7 / 23.3 | 5.9 / 11.7 / 23.3 |

"All closed" is the last line of each run. The first lines were a little slower, because the drive had to wake up, and something else disturbed one line of
run 2 (18.4 / 38.2 / 77.5). [`results/deepseek`](../../results/deepseek) has both outputs as they were printed.

**Together:** while the file is mapped, these reads take 1.5 to 1.8 times as long on B's drive, 1.8 times on A's fast one and 1.8 to 2.4 times on A's slow one.
Free, the slow one delivers such small pieces at 2.5 to 3.4 GB/s. (We once noted 1.6 to 1.75: its files were still mapped then.)

## What follows from it

- A section alone is enough to slow the reading. Nobody has to use it.
- If nothing was read through the mapping, closing it brings the speed back at once. Other open handles do no harm.
- If at least one page was read through it, closing the mapping is not enough. As long as any ordinary handle on the file stays open, the slow
  way stays, even if nothing was ever read through that handle.
- An ordinary read through an ordinary handle has the same effect, for as long as the handle is open.
- Handles that were opened for reading past the cache do no harm.

llama.cpp always reads pages through the mapping while it loads a model. So a cure must close the mapping **and** the ordinary handles. That is
what the patch does: [patches](../../patches/README.md). There you also find what it brought with a real model. One laptop alone gains the most
from it, and that is the bar for every number with two laptops.

## The probable cause: one at a time

The makers of [Strata](https://github.com/Niko1221/Strata) (MIT) knew the same effect long before us.
[A comment in their version 0.2.2](https://github.com/Niko1221/Strata/blob/v0.2.2/include/strata/core/expert_source.hpp#L871-L874), of October 2026, says that NTFS serves the reads past the cache of a mapped file one at a time. You can test it
with `--threads`: a single reader has nobody to wait for. On B, medians of two rounds:

| Readers at once | Free: 1, 2, 4 experts | Mapped, or kept in the cache by an open handle | Time against free |
|---|---|---|---|
| 1 | 2.9, 5.8, 10.9 ms | 3.0, 5.8, 11.0 ms | 1.00 to 1.02x |
| 2 | 2.0, 3.9, 7.6 ms | 2.3, 4.4, 8.6 ms | 1.12 to 1.15x |
| 8, as in llama.cpp | 1.6, 2.8, 5.2 ms | 2.6, 4.7, 8.9 ms | 1.6 to 1.7x |

It fits: one reader loses nothing. But eight readers of a mapped file still needed 14 to 19% less time than one, so this may not be the whole cause.

## What we do not know

- **Why Windows does this.** Probably it must make sure that a direct read and the pages in its cache agree. That is a guess.
- We measured it on three NVMe drives in two laptops with Windows 11, and nowhere else. Other versions of Windows, other file systems and other
  kinds of drives: not tried. If you try it, tell us what you saw.

## If your numbers look strange

- **The first line is slow already.** Another program has the files open or mapped. We also saw it directly after writing the files: 2.4 instead
  of 1.6 ms for one expert, and normal a second later. So `make_files.py` waits five seconds at its end. `mapped.py` tells you at the end if
  its last line is much faster than its first.
- **Both states are slow.** A drive can have two speeds of its own. A's slower SSD reads 2.6 GB/s for about 15 seconds and then 1.75. We thought
  of heat and were wrong: it was slow at 49 degrees and quick at 62.
- **New files can be quicker than old ones**, because many SSDs write into a quick part first. Compare the lines of one run with each other, and not
  one drive with another.
- Reading for a long time heats the drive. These programs read for half a minute. A large model reads for hours: watch the temperature.

## prove.py

It answers one question: does a change of the library change a single number? It needs Latarnik on the path, numpy, and a model in files of one
block (`latarnik blocks`) with a reference (`latarnik reference`). `TABLE.gguf` is the lookup table of DeepSeek-V4.1.

```
python prove.py run old.npz     --folder BLOCKS --engine OFFICIAL --blocks 0-19 --reference ref.json --engram TABLE.gguf --batch 5 --expert-cache 9000 --expert-ram 12288
set LLAMA_MOE_CACHE_UNMAP=1
python prove.py run new.npz     --folder BLOCKS --engine PATCHED  --blocks 0-19 --reference ref.json --engram TABLE.gguf --batch 5 --expert-cache 9000 --expert-ram 12288
python prove.py run control.npz --folder BLOCKS --engine PATCHED  --blocks 0-19 --reference ref.json --engram TABLE.gguf --batch 3 --expert-cache 9000 --expert-ram 12288
python prove.py compare old.npz new.npz control.npz
```

`old` and `new` must be the same to the last bit. `control` has another batch size, so it is rounded in another way and must differ. If it does
not, the test could not have failed, and the program says so. That happens with very small models on the processor: on our toy model the first
20 blocks gave the same numbers with batch 3 and batch 5.

With `--drive BLOCKS` it also measures the drive while the part is loaded. With the patch the speed for 1, 2 and 4 missing experts went from 3.5,
3.7 and 3.6 to 4.1 GB/s up to 5.3, 6.1 and 6.6.

## Who made this

The effect was found by a colleague, and worked out together with Alder. `bursts.py`, `mapped.py` and `prove.py` are the colleague's. For this
folder they were given arguments for the folder and the sizes; on the same files the old and the new versions measured the same.
`make_files.py` is new.
The way of reading follows `moe_cache_reader` in [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT licence), written again in Python.
