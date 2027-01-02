"""What does the official llama-server guess, with the toys of tests/test_dspark.py? Prints the table OFFICIAL of that file, and compares it with our drafter.
Needed only after a change of the toys.

    LATARNIK_ENGINE=FOLDER python tests/official_draft.py FOLDER_WITH_LLAMA_SERVER
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from test_dspark import TestDrafter

LENGTHS = 5, 62, 128, 129, 300
STEPS = [n / 20 for n in range(20)]     # so sure must the draft model be: 0, 0.05 ... 0.95
CANDIDATE = re.compile(r"draft candidate\s+\d+, pos\s+0:\s+(\d+) \(\s*([\d.]+)\)")


def drafted(program, toys, text, least):
    """For every length the word after the prompt, and the three best words of the very first draft, or nothing if the server was not sure enough."""
    with socket.socket() as s:   # a free port
        s.bind(("127.0.0.1", 0))
        where = f"127.0.0.1:{s.getsockname()[1]}"
    ask = lambda path, body=None: json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        urllib.request.Request(f"http://{where}/{path}", json.dumps(body).encode() if body else None, {"Content-Type": "application/json"}), timeout=60))
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen([program, "-m", toys.path("toy-00001-of-00006.gguf"), "-md", toys.path("draft.gguf"), "--spec-type", "draft-dspark", "--spec-draft-n-max", "5",
                                   "--spec-draft-p-min", str(least), "-c", "512", "-b", "31", "-ub", "31", "-np", "1", "--cache-ram", "0", "-fit", "off", "-t", "2", "-ngl", "0",
                                   "--host", "127.0.0.1", "--port", where.split(":")[1], "-lv", "5", "--no-warmup", "--no-webui"], stdout=log, stderr=subprocess.STDOUT)

        def new(before):   # the server and we share one place in the file, so this leaves it at the end
            log.seek(before)
            return log.read().decode(errors="replace")
        try:
            for _ in range(300):
                try:
                    ask("health")
                    break
                except OSError:
                    time.sleep(0.2)
                    if server.poll() is not None:
                        sys.exit(new(0)[-3000:])
            out = {}
            for n in LENGTHS:
                before = os.fstat(log.fileno()).st_size
                answer = ask("completion", dict(prompt=text[:n], n_predict=8, temperature=0, samplers=["temperature"], cache_prompt=False, return_tokens=True, ignore_eos=True))
                time.sleep(0.2)
                out[n] = answer["tokens"][0], [(int(word), float(share)) for word, share in CANDIDATE.findall(new(before))[:3]]
            return out
        finally:
            server.kill()
            server.wait()


if __name__ == "__main__":
    program = os.path.join(sys.argv[1], "llama-server" + (".exe" if os.name == "nt" else ""))
    TestDrafter.setUpClass()
    try:
        first, sure = drafted(program, TestDrafter, TestDrafter.text, 0), dict.fromkeys(LENGTHS, 0)
        for least in STEPS[1:]:
            for n, (_, best) in drafted(program, TestDrafter, TestDrafter.text, least).items():
                if best == first[n][1]:   # otherwise the first draft was refused, and these are words of a later one
                    sure[n] = least
        print("OFFICIAL = {" + ",\n            ".join(f"{n}: ({word}, {best}, {sure[n]})" for n, (word, best) in first.items()) + "}")
        from latarnik.dspark import Drafter
        d = Drafter(TestDrafter.library, TestDrafter.files, 512, 2)
        for n, (word, _) in first.items():
            d.begin()
            d.feed(0, TestDrafter.text[:n], TestDrafter.rows[:n])
            print("ours", n, d.guess(word), [(int(i), round(float(x), 3)) for i, x in TestDrafter.shares(d.scores)])
        d.close()
    finally:
        TestDrafter.tearDownClass()
