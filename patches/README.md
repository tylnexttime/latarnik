# Patches for llama.cpp

`qwen4exp-stage-input-b13880.patch` is for llama.cpp release **b13880 only**. It lets a later stage of a `qwen4exp` model take all four
streams of the stage before it. 27 added lines in three files, none of them in ggml or the CUDA code, so only `llama.dll` (or
`libllama.so`) has to be built again. Files without the key `qwen4exp.hyper_connection.stage_input` behave as before. Written by a
colleague.

What it was tested on, by the colleague who wrote it, on one RTX 4090 Laptop:

- **Qwen4-35B, cut at blocks 10 and 26,** against the whole model on the official library: 297 places, every score identical bit for
  bit. With only the mean of the four streams, 44 of 297 best words were the same, so the test does see a wrong cut.
- **Qwen3.8-Flash-Next (68 GB), cut at block 32,** the same seven texts that we measured: the same best word at 1,419 of 1,419 places.

To use it: take the source of b13880, `git apply` the patch, build `llama` as you always do, and put the new file over the one in a copy
of the official folder.
