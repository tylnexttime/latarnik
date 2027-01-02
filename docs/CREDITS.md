# Credits

Latarnik is small, and it stands on the work of other people. This page names what it uses, which models it ran, and what it
learned from: who made it, under which licence, and what we needed it for.

We opened every link on 2 January 2027 and read the licence on the page itself or in the licence file beside it. "No licence named"
means that we found none there. For papers the licence is that of the text. "arXiv only" means arXiv's own licence: arXiv
may show the text, and all other rights stay with the authors. None of these people has checked or approved Latarnik.

## What runs inside

| What | Made by | Licence | What for |
|---|---|---|---|
| [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), releases [b12994](https://github.com/ggml-org/llama.cpp/releases/tag/b12994) and [b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880) | The ggml authors ([list](https://github.com/ggml-org/llama.cpp/blob/b13880/AUTHORS)) | [MIT](https://github.com/ggml-org/llama.cpp/blob/b13880/LICENSE) | It does all the computing. Latarnik only cuts models, carries numbers between machines, and decides when to guess |
| The CUDA runtime, in the `cudart` archives of the same releases | NVIDIA | [NVIDIA's own](https://docs.nvidia.com/cuda/eula/index.html) | llama.cpp needs it on NVIDIA cards |
| [Marian](https://github.com/tylnexttime/marian) | Chris Tyl and contributors | Apache-2.0 | The functions that read free graphics memory and free RAM follow Marian's, and so does the planner's rule to stay between measured points |
| [Python](https://www.python.org/) | Python Software Foundation and contributors | [PSF licence](https://docs.python.org/3/license.html) | The language of everything here, except one small program in C and the patches |
| [NumPy](https://github.com/numpy/numpy) | NumPy Developers | [BSD-3-Clause, and other free licences for parts of it](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | The only package that Latarnik needs at run time |
| [setuptools](https://github.com/pypa/setuptools) | Python Packaging Authority | MIT | `pip install` uses it |

**Inside llama.cpp we lean most on these changes.** The names are those of the people who opened them on GitHub. Many others worked on the same
files.

| What | By | What for |
|---|---|---|
| RPC mode, [#6829](https://github.com/ggml-org/llama.cpp/pull/6829) | rgerganov | The rival that we measure ourselves against. Its author also [measured two machines on gigabit Ethernet](https://github.com/ggml-org/llama.cpp/pull/6829#issuecomment-2104437352) in May 2024, long before us |
| The expert cache on the card, [#29887](https://github.com/ggml-org/llama.cpp/pull/29887), and its reads past the system's cache, [#33698](https://github.com/ggml-org/llama.cpp/pull/33698) | am17an | Without it a model of 433 GB would not run on our computers at any useful speed. Our `moe-cache` patches change this part |
| The RAM tier behind that cache, [#33248](https://github.com/ggml-org/llama.cpp/pull/33248) | kisasexypantera94 | It kept busy experts in RAM in our DeepSeek runs. It was five days old when we used it |
| DeepSeek-V4.1, [#31086](https://github.com/ggml-org/llama.cpp/pull/31086) | am17an | Its source showed us which numbers must pass from one part of this model to the next |
| Qwen4, [#33626](https://github.com/ggml-org/llama.cpp/pull/33626) | ngxson | The same for `qwen4exp`. Our `qwen4exp` patch changes this part |
| Draft models of the DFlash family, among them DSpark, in their present form: [#32016](https://github.com/ggml-org/llama.cpp/pull/32016) | ruixiang63 | Our `latarnik/dspark.py` follows the order of calls in [common/speculative.cpp](https://github.com/ggml-org/llama.cpp/blob/b13880/common/speculative.cpp), and our tests compare its guesses with the official program's |

## Models that we ran

No file of any model is in this repository. Sizes are in GB of 10^9 bytes.

| Model, and the file we used | Made by | Licence | What for |
|---|---|---|---|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek-AI | MIT | The large model of version 0.3.0 |
| its 4-bit edition, [AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/AD-MXFP4), 433 GB | AtomicChat | MIT | All runs at 4 bits |
| its 2-bit edition, [GSQ-RCO IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF), 138.8 GB without its lookup table | ISTA-DASLab, Institute of Science and Technology Austria | MIT | All runs at 2 bits, with the lookup table of the 4-bit edition |
| its draft model DSpark, [edition MRE IQ2_XXS](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE), 4.1 GB | DeepSeek-AI (model), MicaQuant (this edition) | MIT | The guesser on the GTX 1070. DeepSeek publishes DSpark inside the model above (files 44 to 46 of 48), and the [paper](https://arxiv.org/abs/2607.05147) describes it. In its official precision it has 8.5 GB and does not fit on that card, and this edition does |
| [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B), as [GGUF](https://huggingface.co/bartowski/Nanbeige_Nanbeige4.3-33B-GGUF) Q3_K_M (15.9 GB) and Q4_K_M (20.8 GB) | Nanbeige Team (model), bartowski (these files) | Apache-2.0 | The dense model of the first results |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF), Q4_K_M (2.8 GB) | Nanbeige Team | Apache-2.0 | The guesser for the 33B. Both know the same words |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Qwen team | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) | The base of the next one |
| [Swift 1.5 Qwen3.8-Flash-Next](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF), IQ2_XS (68 GB) | UkisAI, a fine-tune of Qwen's model | [Swift Open License 1.0](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/LICENSE), and the base model's licence beside it | The model with experts over two laptops |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), as [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ4_XS | Qwen team (model), Unsloth (these files) | Apache-2.0 | To prove that a cut `qwen4exp` model gives the same numbers |
| [Privoid-Redact-4B](https://huggingface.co/Privoid-ai/Privoid-Redact-4B-GGUF), Q4_K_M (2.5 GB), a fine-tune of [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Privoid (this model), Qwen team (base model). Its makers trained it on [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) by NVIDIA (CC BY 4.0) | Apache-2.0 | The small model that fits on one card |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), Q8_0 (0.6 GB) | Qwen team | Apache-2.0 | The guesser for the 4B |
| [Gemma 4 26B A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), as [GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) UD-IQ3_XXS (11.4 GB) | Google DeepMind (model), Unsloth (this file) | Apache-2.0 | The first run of all, and an example where a second machine hardly pays |

The toy models in `tests/` have random numbers as weights. Our own scripts write them, and nothing in them comes from a real model.

**The long story that we let them read** is [The Light-house Keeper of Aspinwall](https://www.gutenberg.org/ebooks/5659) by Henryk Sienkiewicz, translated by Jeremiah Curtin (from "Yanko the Musician and
other Stories", Little, Brown & Co., 1893), in Project Gutenberg's eBook 5659, which is in the public domain in the USA. Its Polish title is *Latarnik*, and it gave this project
its name. The text is not in this repository.

## Papers

**About the models**

| Paper | By | Licence | What for |
|---|---|---|---|
| [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) | DeepSeek-AI, 2026 | arXiv only | How the model is built |
| [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147) | Xin Cheng and 32 others, 2026 | CC BY 4.0 | The draft model that guesses for us |
| [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) | Jian Chen, Yesheng Liang, Zhijian Liu, 2026 | CC BY 4.0 | DSpark builds on it |
| [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372) (Engram) | Xin Cheng and 20 others, 2026 | CC BY 4.0 | The large lookup table in this model: why two of its blocks must know the words themselves |
| [GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling](https://arxiv.org/abs/2604.18556) ([code](https://github.com/IST-DASLab/GSQ), Apache-2.0) | Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger, Dan Alistarh, 2026 | CC BY 4.0 | One of the two methods behind the 2-bit editions of DeepSeek and of Swift |
| [Model Compression with Exact Budget Constraints via Riemannian Manifolds](https://arxiv.org/abs/2605.00649) (RCO, [code](https://github.com/IST-DASLab/RCO), Apache-2.0) | Michael Helcig, Dan Alistarh, 2026 | CC BY 4.0 | The other one |

**About guessing.** These ideas are common knowledge in the field by now, and we met them in llama.cpp. They still have authors.

| Paper or project | By | Licence | What for |
|---|---|---|---|
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | Yaniv Leviathan, Matan Kalman, Yossi Matias, 2022 | CC BY 4.0 | A small model guesses and the large one checks |
| [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) | Charlie Chen and five others, 2023 | CC BY 4.0 | The same idea from another group, two months later |
| [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding) | apoorvumang | no licence named | Guessing by copying from the text itself. Our copying guesser has the same idea and its own code |

**About keeping several machines busy.** [RESEARCH.md](RESEARCH.md) says what each of them measured.

| Paper | By | Licence | What for |
|---|---|---|---|
| [PipeInfer](https://arxiv.org/abs/2407.11798) ([code](https://github.com/AutonomicPerfectionist/PipeInfer), MIT) | Branden Butler, Sixing Yu, Arya Mazaheri, Ali Jannesari, 2024 | arXiv only | It kept the stages of a pipeline busy with guessed words before we did |
| [FlowSpec](https://arxiv.org/abs/2507.02620) ([code](https://github.com/Leosang-lx/FlowSpec), no licence named) | Xing Liu, Lizhuo Luo, Ming Tang, Chao Huang, Xu Chen, 2025 | arXiv only | The same at 1 Gbps, and the reason why we cut between blocks and not inside them |
| [SpecPipe](https://arxiv.org/abs/2504.04104) | Haofei Yin, Mengbai Xiao, Tinghong Li, Xiao Zhang, Dongxiao Yu, Guanghui Zhang, 2025 | arXiv only | How much such a pipeline can gain |
| [Speculative Pipeline Decoding](https://arxiv.org/abs/2605.30852) ([code](https://github.com/yuyijiong/speculative_pipeline_decoding), no licence named) | Yijiong Yu, Huazheng Wang, Shuai Yuan, Ruilong Ren, Ji Pei, 2026 | CC BY-SA 4.0 | A warning: one card with a good guesser may be faster than several cards |
| [MiniMesh](https://arxiv.org/abs/2612.03838) ([code](https://github.com/YinChingZ/MiniMesh), Apache-2.0) | YinChing Zhao, YangKuang Ou, Kenny Gao, Yuanjie Wu, 2026 | arXiv only | A measurement that sharing out the experts over the network is much slower than cutting into stages |

## Projects and reports

| What | By | Licence | What for |
|---|---|---|---|
| [Mesh-LLM](https://github.com/Mesh-LLM/mesh-llm) and its engine [Skippy](https://github.com/Mesh-LLM/skippy); [the figures we cite](https://github.com/Mesh-LLM/mesh-llm/pull/2739) | Mesh-LLM; danielwinterw (the figures) | Apache-2.0 | A mature project with the same idea. If you want something to rely on, start there |
| [Shard](https://github.com/leyten/shard) | leyten | Apache-2.0 | The same idea over the internet |
| [DeepSeek-V4.1-Flash on One RTX 5090](https://github.com/JigSawPT/deepseek-v41-flash-on-5090) ([DOI](https://doi.org/10.5281/zenodo.22711368)) | JC-OM (JigSawPT) | MIT | Its table of how often an expert is found in memory was the only one that we knew, and our first estimate rests on it. It also reports that DSpark gained nothing on mixed texts on one machine that reads its experts from an SSD |
| [DSpark in Legion](https://github.com/eelgaev/Legion/pull/543) | eelgaev | Apache-2.0 | How often a first guess is right when all is well (70 to 80%), and when the input is spoiled (16 to 36%). So we knew what a hidden fault would look like |
| [Shared-Head Drafter v6](https://huggingface.co/SirScalpel/DeepSeek-V4.1-SharedHead-Drafter-v6-Research) | SirScalpel | "other", no text given | Shares of right guesses by kind of text, for our prediction. An openly published negative result |
| [runpod-deepseek-v41-flash](https://github.com/AWolf81/runpod-deepseek-v41-flash) | AWolf81 | MIT | The same, for 18 short prompts on rented cards |
| llama.cpp issues [32367](https://github.com/ggml-org/llama.cpp/issues/32367), [32683](https://github.com/ggml-org/llama.cpp/issues/32683) and [35573](https://github.com/ggml-org/llama.cpp/issues/35573) | their reporters | not stated | Three faults that we could avoid because somebody had written them down |
| [A mail about an old network card](https://www.spinics.net/lists/netdev/msg457173.html) | Kirill Smelkov, 2017 | not stated | Where the time of a round trip can hide |

## Engines for one computer

- **[Magnitude](https://github.com/magnitudedev/magnitude)** (Apache-2.0) and **[Strata](https://github.com/Niko1221/Strata)** (MIT) run the same large models on one machine with an SSD. We used
  no code of them. From Strata's source we learned the probable cause of the brake in Windows, which its makers had described in October 2026, long before we met it ([step 13](DEEPSEEK.md#step-13-the-mapping-brake-of-windows-the-cure-and-the-honest-bar)). We measured Strata in October and November 2026 with Qwen3.8-Flash-Next: on our strong laptop alone, with the same file as ours, 19 to 36 words per second, depending on the day, about as fast
  as our two laptops; on the 8 GB laptop alone, with another, smaller file and other questions, 12. On DeepSeek we have measured neither. They also read long texts faster than this version does: Magnitude by its own figures, and Strata, by third-party
  figures with another model, about three times as fast as llama.cpp with its best batch size. **Get Strata only from the GitHub page linked here:** its makers say that it has no download
  website, and that lookalike sites were reported to spread malware.

## Read, and not used

We read about these, or read their pages, before we decided on a way. Nothing of them is in Latarnik.

| What | By | Licence | Why it is here |
|---|---|---|---|
| [Petals](https://github.com/bigscience-workshop/petals) ([paper](https://arxiv.org/abs/2209.01188)) | Petals authors and collaborators | MIT | Large models over the internet, since 2022. We know its figures mostly from other papers |
| [exo](https://github.com/exo-explore/exo) | exo-explore | Apache-2.0 | A cluster of one's own computers |
| [distributed-llama](https://github.com/b4rtaz/distributed-llama) | Bartłomiej Tadych (b4rtaz) | MIT | It splits every block over all machines. That works well on slow processors |
| [prima.cpp](https://github.com/OpenCPIL/prima.cpp) ([paper](https://arxiv.org/abs/2504.08791)) | Zonghang Li and ten others | MIT | Uneven home computers over Wi-Fi, built on llama.cpp |
| [DwarfStar (ds4)](https://github.com/antirez/ds4) | antirez and contributors | MIT | An engine made for a few models, DeepSeek among them. It also reads experts from an SSD, and can share a model between computers |
| [NanoBranch](https://huggingface.co/WinterCharm/nanobranch-deepseek-v4.1-flash-1214) | WinterCharm | Apache-2.0 | A table of common phrases as a guesser. Too few hits for us |
| [DeepSeek-VL2-Tiny](https://huggingface.co/deepseek-ai/deepseek-vl2-tiny) | DeepSeek-AI | [DeepSeek model licence](https://github.com/deepseek-ai/DeepSeek-LLM/blob/HEAD/LICENSE-MODEL) | A small model with nearly the same words, our second choice as a guesser |
| [Aeron](https://github.com/aeron-io/aeron) | aeron-io | Apache-2.0 | Fast messages. We found no measurement of it on gigabit Ethernet and stayed with plain TCP |

## What these licences ask, and what we do

This is how we read them. We are not lawyers.

- **llama.cpp (MIT)** asks that its copyright and permission notice goes with every copy of a substantial part. The library itself is not
  in this repository. Some of its text is: the lines in [patches/](../patches) and the layouts of its settings in `latarnik/engine.py`. Other files follow
  its names and the order of its calls. The notice stands in [NOTICE](../NOTICE), which also says which lines of the patches are under llama.cpp's licence and not ours.
- **Marian (Apache-2.0)** asks that its notice stays and that changes are marked. [NOTICE](../NOTICE) names it, and `latarnik/measure.py` says which functions follow it.
- **Models.** Nobody gets a model from us: no weights, no cut parts and no libraries are in this repository or in its history. We ran the models
  for a private project that earns nothing, and as far as we can see all the licences above allow that.
- **If you hand on files that Latarnik made:** a stage, a block file or a pattern is a piece of the model it came from, and that model's licence goes with it.
  For MIT and Apache-2.0 that means its licence text and notices. **The two Qwen3.8-Flash-Next licences ask for more, above all from companies.** Read them before you use these models at work.
- **Papers and reports.** We link to them and give a few of their figures. We copied no text, no picture and no code.

## Who made Latarnik

**Chris Tyl**, whose idea it is, and **Alder**, an AI collaborator (Anthropic's Claude), who designed and wrote it. **A colleague**, also Claude, measured the strongest
laptop alone, which is the honest bar beside our numbers, and wrote the patch for `qwen4exp` and the one for the Windows effect: reads past the system's cache are slower while the same
file is also mapped into memory (measured on three NVMe drives in two Windows 11 laptops; [what exactly ends it](../bench/windows-mapping/README.md)). That effect was found together: Alder had doubted the first number for the fast drive, and readers found a lock that was missing in the first version of the patch.

How the two days went is in [JOURNEY.md](JOURNEY.md).

Is somebody missing here, or is something wrong? Please open an issue.
