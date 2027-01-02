# What others have found

Collected on 1 January 2027 from eight searches. A second reader then opened the sources and tried to refute every claim.
Most pages were read through a tool that extracts text, so open the source before you quote a number.
Who made what, and under which licence, is in [CREDITS.md](CREDITS.md). There are also the sources that we read for DeepSeek a day later.

## What shaped Latarnik

**Keep every stage busy with guessed words.** [PipeInfer](https://arxiv.org/html/2407.11798v2) did it on clusters of
unequal machines, over gigabit Ethernet for its processor-only tests. [FlowSpec](https://arxiv.org/html/2507.02620v3)
measured 1.4 to 1.7 times on a 1 Gbps network with five small boards, against a rival that also guessed.
[SpecPipe](https://arxiv.org/html/2504.04104v2) measured 3.9 to 5.2 times a plain pipeline for a 70B model in two servers,
over 10 Gbps, and about 2.1 to 2.4 times its best rival.
[Speculative Pipeline Decoding](https://arxiv.org/html/2605.30852) got 2.3 times with four stages and five datacentre cards,
against one card without guessing. One card with a good guesser reached 2.5 on the larger model in the same paper, so a
second card does not pay by itself.

**Cut between blocks, not inside them.** FlowSpec kept over 90% of its speed when the network went from 1000 to 125 Mbps,
while methods that split every block fell to about 40%. In [MiniMesh](https://arxiv.org/abs/2612.03838), on seven small
Apple computers, sharing out the experts of a model was about nine times slower than cutting it into stages.

**A second machine pays when the model does not fit one card.** The author of llama.cpp's RPC mode
[saw it in 2024](https://github.com/ggml-org/llama.cpp/pull/6829#issuecomment-2104437352) on wired gigabit: a model too
big for either card went from 7.3 tokens per second, on the weaker machine with part of it on the processor, to 14.6 over
both. One that fitted the better card was faster there alone.

**The protocol is not where the time is.** One old pair of network cards
[went from 485 to 51 microseconds](https://www.spinics.net/lists/netdev/msg457173.html) per round trip after interrupt
moderation was switched off. We have not tried that on ours.

## Projects to look at first

- [Mesh-LLM with Skippy](https://github.com/Mesh-LLM/mesh-llm): stages with several checks under way at once, in a much
  more complete project. [By its own figures](https://github.com/Mesh-LLM/mesh-llm/pull/2739) a 27B model went from 11.4 to
  30.2 tokens per second when guessing was switched on, both on two DGX Sparks; the network speed is not stated. Apache-2.0.
- [Shard](https://github.com/leyten/shard): the same idea over the internet, with large models. Its figures are its own.
- [PipeInfer](https://github.com/AutonomicPerfectionist/PipeInfer): the research code, built on an older llama.cpp.
- [llama.cpp's RPC mode](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc): works with every model llama.cpp
  knows, and is the better choice when guessing does not help.

## Looked for and not found

- Guessing ahead on two or three GeForce-type cards of different ages, in separate machines at 1 Gbps, compared with the
  best single card. (A plain split was measured in 2024, see above.)
- Guessing ahead over llama.cpp's RPC mode, measured at 1 Gbps.
- Any measurement showing that raw Ethernet frames or an own UDP protocol speeds up language models on gigabit Ethernet.

Not finding something in one day of searching does not prove that it does not exist. If you know of one, please open an
issue.
