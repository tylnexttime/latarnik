# Measuring

- [`windows-mapping/`](windows-mapping/README.md): small programs that show how Windows slows the reading of a file that is also mapped into
  memory, and a test that compares two llama.cpp libraries bit for bit.
- `tasks.json`: the seven prompts used in [docs/RESULTS.md](../docs/RESULTS.md). `latarnik bench` runs them plain,
  copying and guessing, in turns, and writes the result file after every run. The full command is in [docs/STAGES.md](../docs/STAGES.md).
- `tasks-new.json`: the three texts that nobody had used before, for the 68 GB model (section 5 there). Run them with
  `--tasks bench/tasks-new.json`.
- `tasks-sealed.json`: three more, for the same model with the warm-up. SHA-256 of the file:
  `e1f35a84a0e0fc25177c36baa927cadeda244a0db8909c6472a1417d6ec32f50`.
- `confirm.json`: two of the seven, for the confirming run that `latarnik plan` prints.
- `gate.py`: is a stage that was cut from a pattern as fast as one with real weights? See [docs/PLANNING.md](../docs/PLANNING.md).
- `tasks-long.json`: two long prompts, made from files of this repository.
- `long.txt`: 678 words (tokens) for DeepSeek-V4.1, for `latarnik reference --prompt-file`: only a text over 512 words shows whether the right earlier ones are picked.
- `netbench.py`: round trips and bulk speed between two machines, standard library only. The far side answers anybody who
  uses the allowed address, so let it run for a minute and not for a day.
  Far side: `python netbench.py serve ITS_ADDRESS PORT YOUR_ADDRESS SECONDS`. Near side:
  `python netbench.py run ITS_ADDRESS PORT out.json`.
- `relay.c` (Linux): a small gatekeeper that lets one address reach a service on 127.0.0.1. We used it in front of
  llama.cpp's `ggml-rpc-server`, which has no access control and must never listen on a network by itself. A first version in
  Python added up to half a millisecond to every round trip and would have been unfair to RPC.
  The relay checks an address and nothing else: whoever has that address can do everything the service behind it can do.
  `gcc -O2 -o relay relay.c`, then `./relay MY_ADDRESS PORT LOCAL_PORT SECONDS ALLOWED_ADDRESS`.
