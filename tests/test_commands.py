"""The commands as people type them, from the pattern to the confirmed plan, with toy machines instead of graphics cards.

A toy machine needs real time for every word, in proportion to the bytes of the stage that it holds, and five times as much
when its memory is too full. The files, the cutting, the sockets, the card files and the printed lines are the real ones.
"""
import argparse
import contextlib
import gc
import importlib.util
import io
import json
import math
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import toy_qwen4exp
from latarnik.__main__ import confirm, load, main, parser
from latarnik.far_guess import FarGuesser
from latarnik.gguf import Gguf, _encode, sizes
from latarnik.plan import BUFFERS, document, held, read_plan, save, work
from recorded import A, B, C, DENSE_33B_Q4, GUESSER_3B, card, plans

MACHINES = {}   # by the name of their "engine folder"
WORDS = [bytes([97 + i]) for i in range(23)]


class Machine:
    def __init__(self, free, rate, extra=300):
        self.free, self.rate, self.extra, self.lie, self.held = free, rate, extra, 0, []


class ToyLibrary:
    name, new = "ggml toy", True

    def __init__(self, folder):
        self.machine = MACHINES[folder]
        self.cards = self.find_cards()

    def find_cards(self):
        return [("Toy card", max(0, int(self.machine.free - sum(self.machine.held))), self.machine.free + 100)]


class ToyModel:
    """The same running number over all words as in test_chain.py, but on a real file."""
    batch, words = 512, len(WORDS)

    def __init__(self, library, path, takes="tokens", gives="scores", context=4096, batch=512, threads=4, experts_in_ram=0, expert_cache_mib=0, probe=None, streams=1, most_scores=None):
        g = Gguf(path)
        size, end = sizes(g), g.blocks - (probe is not None)
        g.close()
        assert (probe is not None) == (gives == "rows" and g.streams() == 1) and streams == (g.streams() if "rows" in (takes, gives) else 1)
        self.library, self.machine, self.takes, self.gives, self.context, self.width, self.blocks = library, library.machine, takes, gives, context, size["width"], g.blocks
        self.goes_back, self.most_scores = g.arch != "qwen4exp", most_scores or 512
        assert gives == "rows" or self.most_scores == (512 if self.goes_back else 1), "room for more scores than anybody will want"
        self.need = held(size, 0, end, experts_in_ram, context, gives == "rows") + self.machine.extra
        self.gb = work(size, 0, end, experts_in_ram)[0]
        self.machine.held.append(self.need)
        self.state, self.length = [7], 0

    def close(self):
        self.machine.held.remove(self.need)

    def rewind(self, position):
        if position < self.length:
            assert self.goes_back or not position, "this model cannot take back words"
            self.length = position
            del self.state[position + 1:]

    def run(self, x, position, last_only=False):
        assert self.gives == "rows" or last_only or len(x) <= self.most_scores
        full = sum(self.machine.held) > self.machine.free - self.machine.lie
        end = time.perf_counter() + self.machine.rate * self.gb * (5 if full else 1) / 1e3
        self.rewind(position)
        assert position == self.length and len(x) <= self.batch
        out = []
        for item in x:
            self.state.append((self.state[-1] * 31 + int(item if self.takes == "tokens" else item[0]) + 1) % 1_000_003)
            out.append(self.state[-1])
        self.length += len(x)
        result = np.zeros((len(x), self.width if self.gives == "rows" else self.words), np.float32)
        result[np.arange(len(x)), 0 if self.gives == "rows" else [s % 5 if s % 7 else s % self.words for s in out]] = out if self.gives == "rows" else 1
        while time.perf_counter() < end:
            pass
        return result[-1:] if last_only else result

    def tokens(self, text):
        return [ord(c) % self.words for c in text][:60]

    def text(self, tokens):
        return "".join(WORDS[t].decode() for t in tokens)

    def ends(self, token):
        return False


def write_model(path, blocks, rows, arch="llama", words=WORDS):
    """Blocks with one table for attention and one for the rest, in rows of 1,100 bytes."""
    template = b"{{'<|im_start|>' + message['role']}}"
    meta = [("general.architecture", 8, arch.encode()), (f"{arch}.block_count", 4, blocks), (f"{arch}.embedding_length", 4, 256), (f"{arch}.attention.head_count", 4, 8),
            ("tokenizer.ggml.tokens", 9, (8, words)), ("tokenizer.chat_template", 8, template)]
    tensors = [("token_embd.weight", rows // 4)] + [(f"blk.{i}.{kind}.weight", n) for i in range(blocks) for kind, n in (("attn_q", rows // 5), ("ffn_up", rows))] + [("output.weight", rows // 2)]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(_encode(8, k.encode()) + struct.pack("<I", t) + _encode(t, v) for k, t, v in meta))
        at = 0
        for name, n in tensors:
            f.write(_encode(8, name.encode()) + struct.pack("<I2QIQ", 2, 2560, n, 11, at))
            at += math.ceil(n * 1100 / 32) * 32
        f.write(b"\0" * (-f.tell() % 32))
        for i, (name, n) in enumerate(tensors):
            f.write((bytes([i + 1]) * (n * 1100)).ljust(math.ceil(n * 1100 / 32) * 32, b"\0"))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestCommands(unittest.TestCase):
    def setUp(self):
        self.before, self.folder = os.getcwd(), tempfile.mkdtemp()
        shutil.copytree(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"), os.path.join(self.folder, "bench"))
        os.chdir(self.folder)
        write_model("big.gguf", 12, 1600)    # blocks of 2 MiB
        write_model("small.gguf", 2, 200)
        for patch in (mock.patch("latarnik.engine.Library", ToyLibrary), mock.patch("latarnik.engine.Model", ToyModel), mock.patch("latarnik.measure.nvidia_smi", lambda query: [])):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        os.chdir(self.before)
        gc.collect()   # on Windows nobody can delete a file that an old frame still holds
        shutil.rmtree(self.folder, ignore_errors=True)

    def run_it(self, *words):
        """Run one command. Returns (what it printed, how it ended)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                main([str(w) for w in words])
                code = None
            except SystemExit as end:
                code = end.code
        return out.getvalue() + (code if isinstance(code, str) else ""), code

    def good(self, *words):
        text, code = self.run_it(*words)
        self.assertIsNone(code, text)
        if os.environ.get("SHOW"):   # to read what a person would see
            sys.__stdout__.write(f"\n>>> latarnik {' '.join(map(str, words))}\n{text}")
        return text

    def printed(self, text):
        """The commands that a person would copy out of this text."""
        lines = [shlex.split(line) for line in text.splitlines() if line.strip().startswith("latarnik ")]
        for line in lines:
            parser().parse_args([re.sub(r"^[A-Z]_ADDRESS", "127.0.0.1", w) for w in line[1:]])   # every printed line is a valid one
        return {line[1]: line[1:] for line in lines}

    def start(self, stage, port):
        """Run this `latarnik stage` line on a free port of this computer, and wait until it is ready."""
        stage[stage.index("--listen") + 1] = f"127.0.0.1:{port}"
        threading.Thread(target=lambda: main(stage), daemon=True).start()
        end = time.time() + 20
        while time.time() < end:
            with socket.socket() as s:
                s.settimeout(1)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return
            time.sleep(0.05)
        self.fail("the stage did not start")

    def follow(self, text, port):
        """Do what the plan says: slice, start the stage on A, run the bench on B. Returns what the bench printed."""
        todo = self.printed(text)
        self.good(*todo["slice"])
        stage = todo["stage"]
        stage[stage.index("FOLDER")] = "A"
        shutil.copy(os.path.join("parts", stage[1]), stage[1])
        self.start(stage, port)
        bench = [{"FOLDER": "B", "GUESSER.gguf": "small.gguf", "96": "24"}.get(w, w) for w in todo["bench"]]
        bench[bench.index("--stage") + 1] = f"127.0.0.1:{port}"
        self.bench = bench
        return self.good(*bench)

    def test_from_the_pattern_to_a_confirmed_plan(self):
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=1130, rate=400))
        self.assertIn("latarnik measure big.pattern.gguf", self.good("pattern", "big.gguf"))
        self.assertLess(os.path.getsize("big.pattern.gguf"), os.path.getsize("big.gguf") / 3)
        quick = ("--context", 1024, "--seconds", 0.25)
        self.good("measure", "big.pattern.gguf", "--engine", "A", "--out", "A.json", *quick)
        self.good("measure", "big.gguf", "--last", "--guesser", "small.gguf", "--engine", "B", "--out", "B.json", *quick)
        self.assertEqual([MACHINES[m].held for m in "AB"][0], [])
        self.assertEqual([f for f in os.listdir(".") if "trial" in f or f.endswith(".part")], [])
        MACHINES["B"].held.clear()   # that process has ended

        port = free_port()
        text = self.good("plan", "big.pattern.gguf", "A.json", "B.json", "--machines", 2, "--address", f"A=127.0.0.1:{port}", "--address", "B=127.0.0.1")
        self.assertIn("PROPOSAL, not confirmed.   big, 12 blocks, context 1024", text)
        self.assertIn("--template chatml --plan plan.json", text)
        self.assertIn(f"--listen 127.0.0.1:{port} --allow 127.0.0.1", text)
        first = read_plan("plan.json")
        far = first["parts"][0]
        self.assertLessEqual(far["need"] + 500, 840)

        text = self.follow(text, port)
        self.assertIn("CONFIRMED.", text)
        run = self.printed(text)["run"]
        self.assertEqual(run[run.index("--stage") + 1], f"127.0.0.1:{port}")
        self.assertEqual(read_plan("plan.json")["state"], "confirmed")
        self.assertEqual(read_plan("plan.json")["parts"], first["parts"])
        MACHINES["B"].held.clear()

        for change, words in ((("--context", "2048"), "context: the plan says 1024, and this run has 2048"), (("--threads", "3"), "threads"), (("--experts-in-ram", "1"), "experts in ram"),
                              (("--expert-cache", "100"), "expert cache")):   # argparse takes the last one
            self.assertIn(words, self.run_it(*self.bench, *change)[0])
        self.assertIn("No such file", self.run_it(*self.bench, "--tasks", "nowhere.json")[0])
        self.assertEqual(MACHINES["B"].held, [])   # and nothing was loaded for any of these
        alone = list(self.bench)
        del alone[alone.index("--guesser"):alone.index("--guesser") + 2]
        self.assertIn("guesser: the plan says", self.run_it(*alone)[0])
        self.good("slice", "big.gguf", "--at", first["cuts"][0] + 1, "--out", "other")
        self.assertIn("blocks: the plan says", self.run_it(*[w if "stage2of2" not in w else "other/big.stage2of2.gguf" for w in self.bench])[0])

        # Something else had slowed down B while it was measured. Now it is five times as fast, so it should get more blocks.
        MACHINES["B"].rate, port = 80, free_port()
        for name in [f for f in os.listdir(".") if re.fullmatch(r"plan\.\d\.json", f)]:
            os.remove(name)   # guessing is no help with toys, so the first run may have asked for another cut already
        text = self.good(*self.bench)
        self.assertIn("CONFIRMED.", text)
        self.assertIn("It is a proposal again, in plan.2.json", text)
        self.assertIn("tokens per second without guessing, and this run wrote", text)
        self.assertLess(read_plan("plan.2.json")["cuts"], first["cuts"])
        MACHINES["B"].held.clear()
        text = self.follow(text, port)
        self.assertIn("CONFIRMED.", text)
        self.assertNotIn("proposal again", text)
        self.assertEqual(read_plan("plan.2.json")["state"], "confirmed")
        MACHINES["B"].held.clear()

        # Another program takes A's memory. Nothing fails there, everything gets slow, and only the run can tell.
        far = read_plan("plan.2.json")["parts"][0]
        MACHINES["A"].held.pop(0)   # the first stage, which a person would have stopped
        MACHINES["A"].lie = 840 - (far["need"] - 5)
        text = self.good(*self.bench)
        self.assertIn("Over the graphics memory on A", text)
        self.assertNotIn("run", self.printed(text))
        self.assertEqual(read_plan("plan.2.json")["state"], "over the graphics memory on A")
        self.assertEqual(len(read_plan("plan.2.json")["checks"]), 2)

        for name in ("A.json", "B.json", "plan.json", "plan.2.json"):   # nothing that says whose machine this is, or where
            with open(name, encoding="utf-8") as f:
                content = f.read()
            for secret in ("127.0.0.1", socket.gethostname(), self.folder, os.sep * 2, "/", ".gguf"):
                self.assertNotIn(secret, content)

    def test_a_pattern_is_not_a_model(self):
        self.good("pattern", "big.gguf")
        self.good("slice", "big.gguf", "--at", 6, "--out", "parts")
        with mock.patch("latarnik.engine.Library", side_effect=AssertionError("too late")):
            far = ("--stage", "127.0.0.1:1", "--engine", "B")
            door = ("--engine", "A", "--listen", "127.0.0.1:1", "--allow", "127.0.0.1")
            for words in (("slice", "big.pattern.gguf", "--at", 6), ("stage", "big.pattern.gguf", *door), ("guesser", "big.pattern.gguf", *door),
                          ("run", "big.pattern.gguf", "--prompt", "x", *far), ("bench", "big.pattern.gguf", "--out", "x.json", *far),
                          ("verify", "big.pattern.gguf", "parts/big.stage1of2.gguf", "--engine", "A"), ("verify", "big.gguf", "big.pattern.gguf", "--engine", "A")):
                text, code = self.run_it(*words)
                self.assertTrue(code, words)
                self.assertIn("the shape of the model but not its weights", text, words)

    def test_a_warning_before_a_stage_that_is_too_large(self):
        """Besides what `held` counts: room for the scores of a whole batch, or of one word if nothing can guess, and never in a far stage."""
        write_model("big.gguf", 12, 1600, words=[b"%d" % i for i in range(60000)])
        self.good("slice", "big.gguf", "--at", 6, "--out", "parts")
        toy_qwen4exp.write("wide.gguf", 12)
        self.good("slice", "wide.gguf", "--at", 5, "--out", "parts")
        size, wide, scores = sizes(Gguf("big.gguf")), sizes(Gguf("wide.gguf")), 512 * 4 * 60000 / 2**20
        for path, gives, need in (("parts/big.stage1of2.gguf", "rows", held(size, 0, 6, 0, 1024)), ("parts/big.stage2of2.gguf", "scores", held(size, 6, 12, 0, 1024) + scores),
                                  ("parts/wide.stage1of2.gguf", "rows", held(wide, 0, 5, 0, 1024)), ("parts/wide.stage2of2.gguf", "scores", held(wide, 5, 12, 0, 1024))):
            for free, warned in ((need + BUFFERS + 2, False), (need + BUFFERS - 2, True)):
                MACHINES.update(A=Machine(free=int(free), rate=1))
                a, said = argparse.Namespace(context=1024, threads=4, experts_in_ram=0, expert_cache=0), io.StringIO()
                with contextlib.redirect_stderr(said):
                    load(a, ToyLibrary("A"), path, "rows" if "2of2" in path else "tokens", gives)
                self.assertEqual("this will be very slow" in said.getvalue(), warned, (path, free, said.getvalue()))

    def test_what_measure_refuses(self):
        MACHINES.update(A=Machine(free=840, rate=150))
        start = ("measure", "big.gguf", "--engine", "A", "--seconds", 0.1)
        for words, said in (((*start, "--out", "A B.json"), "the machine's name"), ((*start, "--out", "A.txt"), "the machine's name"), ((*start, "--out", "A.json", "--guesser", "small.gguf"), "needs --last"),
                            ((*start, "--out", "A.json", "--context", 256), "at least 512")):
            self.assertIn(said, self.run_it(*words)[0])
        with mock.patch.object(ToyLibrary, "find_cards", lambda self: [("one", 1, 1), ("two", 1, 1)]):
            self.assertIn("exactly one graphics card", self.run_it(*start, "--out", "A.json")[0])
        with mock.patch.object(ToyLibrary, "find_cards", lambda self: []):   # for most people the first command that loads the library
            self.assertIn("unpack the cudart archive", self.run_it(*start, "--out", "A.json")[0])
        self.assertIn("No such file", self.run_it(*start, "--out", "nowhere/A.json")[0])
        with mock.patch("latarnik.measure.shutil.disk_usage", lambda folder: shutil._ntuple_diskusage(1, 1, 10**9)):
            text, _ = self.run_it(*start, "--out", "A.json")
        self.assertIn("Another disk: --work FOLDER", text)
        self.assertEqual([f for f in os.listdir(".") if "trial" in f], [])

    def test_numbers_that_make_no_sense_are_refused_at_the_door(self):
        """Before, `plan` wrote a file that `bench` refused, and `measure` worked for minutes on a card file that `plan` refused."""
        plan, measure = ("plan", "big.gguf", "A.json"), ("measure", "big.gguf", "--engine", "A", "--out", "A.json")
        bench = ("bench", "big.gguf", "--engine", "A", "--stage", "127.0.0.1:1", "--out", "x.json")
        for words, option, values in ((plan, "--network-ms", ("-3", "nan", "inf", "x", "1001")), (plan, "--machines", ("0", "6", "2.5")), (measure, "--threads", ("0", "-1", "5000", "x")),
                                      (measure, "--seconds", ("0", "-1", "nan", "inf")), (measure, "--context", ("0", "-4096", "1e3")), (bench, "--rounds", ("0",)),
                                      (bench, "--experts-in-ram", ("-1",)), (bench, "--expert-cache", ("-1",)), (bench, "--ahead", ("-1", "512", "2.5"))):
            for value in values:
                text, code = self.run_it(*words, f"{option}={value}")
                self.assertEqual(code, 2, (words[0], option, value, text))
                self.assertIn(f"argument {option}: expected a", text)
        self.assertEqual(os.path.exists("A.json"), False)

    def test_only_models_that_somebody_has_checked(self):
        """A wrong cut gives wrong words without any error, and a guesser with other words only wastes time. So both are asked before the work."""
        MACHINES.update(A=Machine(free=840, rate=150))
        write_model("strange.gguf", 4, 200, arch="strange")
        write_model("other.gguf", 2, 200, words=WORDS[::-1])
        with mock.patch("latarnik.engine.Library", side_effect=AssertionError("too late")):
            for words, said in ((("pattern", "strange.gguf"), "I will not cut this model"), (("measure", "strange.gguf", "--engine", "A", "--out", "A.json"), "I will not cut this model"),
                                (("measure", "big.gguf", "--last", "--guesser", "other.gguf", "--engine", "A", "--out", "A.json"), "this guesser does not fit")):
                text, code = self.run_it(*words)
                self.assertTrue(code, words)
                self.assertIn(said, text)
        self.assertEqual([f for f in os.listdir(".") if "pattern" in f or f == "A.json"], [])
        self.good("pattern", "strange.gguf", "--unchecked")
        self.good("measure", "strange.pattern.gguf", "--engine", "A", "--context", 1024, "--seconds", 0.05, "--out", "A.json")   # a pattern has been through this already

    def test_a_guesser_that_cannot_take_back_words(self):
        """`run` and `bench` refuse it, so `measure` must not make a card file that counts on it."""
        MACHINES.update(B=Machine(free=5000, rate=400))
        write_model("big.gguf", 12, 1600, words=toy_qwen4exp.WORDS)
        toy_qwen4exp.write("running.gguf", 12)
        self.good("slice", "big.gguf", "--at", 6, "--out", "parts")
        for words in (("measure", "big.gguf", "--last", "--out", "B.json", "--seconds", 0.05), ("run", "parts/big.stage2of2.gguf", "--stage", "127.0.0.1:1", "--prompt", "x")):
            text, code = self.run_it(*words, "--guesser", "running.gguf", "--engine", "B", "--context", 1024)
            self.assertIn("it would have to take back every wrong guess", str(code), text)
        self.assertIn("incomplete: measure B again", self.run_it("plan", "big.gguf", "B.json")[0])

    def test_what_a_killed_measurement_leaves_behind(self):
        """Each of these files can be as large as the model. The next measurement in that folder deletes them, if their program has ended."""
        MACHINES.update(A=Machine(free=840, rate=150))
        dead = subprocess.Popen([sys.executable, "-c", ""])
        dead.wait()
        living = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        self.addCleanup(living.communicate)
        old = [f"latarnik-trial-{dead.pid}.gguf", f"latarnik-trial-{dead.pid}.gguf.part"]
        keep = [f"latarnik-trial-{living.pid}.gguf", "latarnik-trial-x.gguf", "my-latarnik-trial-1.gguf", f"latarnik-trial-{dead.pid}.gguf.txt"]
        os.mkdir("work")
        for name in old + keep:
            with open(os.path.join("work", name), "wb") as f:
                f.write(b"x" * 1000)
        text = self.good("measure", "big.gguf", "--engine", "A", "--work", "work", "--context", 1024, "--seconds", 0.05, "--out", "A.json")
        self.assertEqual(sorted(os.listdir("work")), sorted(keep))
        for name in old:
            self.assertIn(f"{name} (0.0 GB), from an earlier measurement that did not end well: deleted", text)
        self.assertIn(f"program {living.pid} still runs, so I leave it", text)

    def test_a_weak_far_machine_is_left_out(self):
        """C has room for one block only. That is no reason to have no plan for the others."""
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=5000, rate=400), C=Machine(free=807, rate=150))
        quick = ("--context", 1024, "--seconds", 0.05)
        for name in "AC":
            self.good("measure", "big.gguf", "--engine", name, "--out", f"{name}.json", *quick)
        self.good("measure", "big.gguf", "--engine", "B", "--last", "--out", "B.json", *quick)
        text = self.good("plan", "big.gguf", "A.json", "C.json", "B.json")
        self.assertIn("Careful: C is left out. C: only the smallest stage ran well", text)
        self.assertEqual({c["name"] for c in read_plan("plan.json")["cards"]}, {"A", "B"})
        os.replace("C.json", "C.far.json")
        self.good("measure", "big.gguf", "--engine", "C", "--last", "--out", "C.json", *quick)   # and without a last machine there is no plan
        text, code = self.run_it("plan", "big.gguf", "A.json", "C.json")
        self.assertTrue(code)
        self.assertIn("C: only the smallest stage ran well", text)

    def recorded(self, *cards):
        """Card files as `measure` would have written them. Returns their names."""
        for path, c in cards:
            save(path, c.data)
        return [path for path, _ in cards]

    def test_with_a_guesser_and_without(self):
        """One more card file of B answers what the guesser costs: a third machine."""
        twin, size = dict(source="2" * 16, ms=GUESSER_3B[1], mib=2900), DENSE_33B_Q4
        files = self.recorded(("A.json", card("A", size, "far", 15000, A, 2048)), ("C.json", card("C", size, "far", 7900, C, 2048)), ("B.json", card("B", size, "last", 7900, B, 2048, guesser=twin)),
                              ("B.plain.json", card("B", size, "last", 7900, B, 2048)))
        with mock.patch("latarnik.__main__.sizes", lambda g: size):
            text = self.good("plan", "big.gguf", *files)
            self.assertIn("Without a guesser: 2 machines (A, B, cut at 36), 17.3 tokens per second", text)
            self.assertEqual(read_plan("plan.json")["cuts"], [37, 49])
            self.assertEqual([c["name"] for c in read_plan("plan.json")["cards"]], ["A", "C", "B"])   # a plan is for one of the two
            text = self.good("plan", "big.gguf", *files[:2], files[3])
            self.assertNotIn("guesser", text)
            self.assertEqual(read_plan("plan.json")["cuts"], [36])
            text = self.good("plan", "big.gguf", files[0], *files[2:])   # with a guesser, A and B are too small for it
            self.assertIn("With the guesser nothing fits. This is a plan without it", text)
            self.assertEqual(read_plan("plan.json")["cuts"], [36])

    def test_nothing_fits(self):
        size = DENSE_33B_Q4
        files = self.recorded(("A.json", card("A", size, "far", 15000, A, 2048)), ("B.json", card("B", size, "last", 7100, B, 2048)))
        with mock.patch("latarnik.__main__.sizes", lambda g: size):
            self.assertIn("No cut fits. The closest one: A, B, cut at 37. It is about 10 MiB short on B.", self.run_it("plan", "big.gguf", *files)[0])
            files = self.recorded(("A.json", card("A", size, "far", 11000, A, 2048)), *[])
            self.assertIn("Nothing fits. You are about", self.run_it("plan", "big.gguf", "A.json", "B.json")[0])

    def confirmed(self, cuts, ms, per_second, engine="E", far_guesser=None):
        """What `bench --plan` says after the 20.8 GB model ran on three machines. ms: of the stages and the network; per_second: {mode: one number per text}"""
        size, twin = DENSE_33B_Q4, None if far_guesser else dict(source="2" * 16, ms=GUESSER_3B[1], mib=2900)
        cards = [card("A", size, "far", 15000, A, 2048), card("C", size, "far", 7900, C, 2048), card("B", size, "last", 7900, B, 2048, guesser=twin)]
        plan = next(p for p in plans(size, cards) if p["cuts"] == cuts)
        save("plan.json", document(size, [c.data for c in cards], plan, 1.15))
        a = parser().parse_args(["bench", "big.gguf", "--engine", engine, "--context", "2048", "--stage", "127.0.0.1:1", "--stage", "127.0.0.1:2", *(("--far-guesser", far_guesser) if far_guesser else ("--guesser", "small.gguf")), "--plan", "plan.json", "--out", "x.json"])
        rows = []
        for mode, speeds in per_second.items():
            for text, speed in zip("ab", speeds):
                part = 1 if mode == "plain" else 0.2   # with guesses a stage gives several words at once. That says nothing about the plan
                rows.append(dict(task=text, mode=mode, passes=100, stages=[[100, x * part] for x in ms[:2]], checking=ms[2] * part / 10, seconds=sum(ms) * part / 10, per_second=speed))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            confirm(a, read_plan("plan.json"), rows, "127.0.0.1")
        if os.environ.get("SHOW"):
            sys.__stdout__.write(out.getvalue())
        return out.getvalue()

    def test_what_is_better_with_guessing_says_so(self):
        """The recorded run. It was told that a cut at 36 and 49 "should be faster: 15.0", right after it had written 16.0."""
        run = [37, 45], (28.0, 17.5, 13.8, 3.1)
        text = self.confirmed(*run, dict(plain=(16, 16), guessing=(25, 25)))
        self.assertIn("CONFIRMED.   16.0 tokens per second", text)
        self.assertIn("I expect a cut at 36 and 49 to be better with guessing. Without guessing it would write 15.0 tokens per second, and this run wrote 16.0.", text)
        self.assertNotIn("should be faster", text)
        text = self.confirmed(*run, dict(plain=(16, 16), guessing=(15, 15)))   # and if guessing does not help, its order of plans does not count
        self.assertNotIn("49", text)
        for offer in re.findall(r"should be faster: ([\d.]+)", text):
            self.assertGreater(float(offer), 16)

    def test_a_far_guesser_is_in_no_plan(self):
        """A cut that is faster without guesses says nothing about writing with them. So when that guesser helps, there is no advice about the cut."""
        slow_c, where = ([37, 45], (28.0, 30.0, 10.0, 3.1)), "192.0.2.9:50100"   # C turns out slow, so for plain writing another cut is better
        text = self.confirmed(*slow_c, dict(plain=(14, 14), copying=(14, 14), guessing=(14, 14)), far_guesser=where)
        self.assertIn("It is a proposal again, in plan.2.json", text)
        self.assertIn("without guessing, and this run wrote 14.1", text)
        self.assertEqual(read_plan("plan.2.json")["state"], "proposal")
        again = self.printed(text)["bench"]
        self.assertEqual(again[again.index("--far-guesser") + 1], where)   # the next run is like this one
        os.remove("plan.2.json")

        text = self.confirmed(*slow_c, dict(plain=(14, 14), copying=(14, 14), guessing=(25, 25)), far_guesser=where)
        self.assertIn("Best: guessing, 1.79 times as fast as plain", text)
        self.assertIn("I do not know whether another cut would be better with it", text)
        self.assertNotIn("proposal again", text)
        self.assertFalse(os.path.exists("plan.2.json"))
        run = self.printed(text)["run"]
        self.assertEqual(run[run.index("--far-guesser") + 1], where)
        self.assertNotIn("--guesser", run)
        self.assertNotIn("None", text)

        text = self.confirmed([37, 45], (80.0, 17.5, 13.8, 3.1), dict(plain=(9, 9), guessing=(25, 25)), far_guesser=where)   # too full is too full
        self.assertIn("Over the graphics memory on A", text)
        self.assertIn("If your guesser runs on one of these machines, it takes memory there", text)

    def test_a_planned_run_with_a_far_guesser(self):
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=5000, rate=400), C=Machine(free=900, rate=1))
        quick = ("--context", 1024, "--seconds", 0.05)
        self.good("pattern", "big.gguf")
        self.good("measure", "big.pattern.gguf", "--engine", "A", "--out", "A.json", *quick)
        self.good("measure", "big.gguf", "--engine", "B", "--last", "--out", "B.json", *quick)
        text, door = self.good("plan", "big.gguf", "A.json", "B.json", "--machines", 2, "--address", "B=127.0.0.1"), free_port()
        self.start(["guesser", "small.gguf", "--engine", "C", "--context", "1024", "--listen", "", "--allow", "127.0.0.1"], door)
        self.assertIn("CONFIRMED.", self.follow(text, free_port()))
        MACHINES["B"].held.clear()
        text = self.good(*self.bench, "--far-guesser", f"127.0.0.1:{door}")
        self.assertIn("No plan knows of a guesser on a machine of its own", text)
        self.assertIn("CONFIRMED.", text)
        with open("confirm.json", encoding="utf-8") as f:
            self.assertEqual({r["mode"] for r in json.load(f)["rows"] if r["guessed"]}, {"guessing"})
        for name in ("big.stage1of2.gguf", "small.gguf"):
            os.remove(name)   # a stage and a guesser have read the header and let go of the file, or this would fail on Windows
        MACHINES["B"].held.clear()
        plan = read_plan("plan.json")   # and a plan that counts on a guesser on B is not for this run
        plan["cards"][1]["guesser"] = dict(source="2" * 16, ms=1.0, mib=100)
        save("with.json", plan)
        text, code = self.run_it(*self.bench, "--plan", "with.json", "--far-guesser", f"127.0.0.1:{door}")
        self.assertTrue(code)
        self.assertIn("guesser: the plan says 2222222222222222, and this run has none", text)
        self.assertEqual(MACHINES["B"].held, [])

    def chain_with_a_far_guesser(self, context=1024, allow="127.0.0.1"):
        """A on a stage, C as the guesser. Returns the words that `run` and `bench` need for both, without a plan."""
        MACHINES.update(A=Machine(free=5000, rate=300), B=Machine(free=5000, rate=300), C=Machine(free=5000, rate=1))
        self.good("slice", "big.gguf", "--at", 6, "--out", "parts")
        stage, guesser = free_port(), free_port()
        self.start(["stage", "parts/big.stage1of2.gguf", "--engine", "A", "--context", "1024", "--listen", "", "--allow", "127.0.0.1"], stage)
        self.start(["guesser", "small.gguf", "--engine", "C", "--context", str(context), "--listen", "", "--allow", allow], guesser)
        return ("parts/big.stage2of2.gguf", "--engine", "B", "--context", 1024, "--stage", f"127.0.0.1:{stage}", "--far-guesser", f"127.0.0.1:{guesser}", "--words", 24)

    def test_bench_stops_when_the_far_guesser_goes_away(self):
        """It once went on, measured a guesser that was not there, and said that guessing did not help."""
        words, tell, texts = self.chain_with_a_far_guesser(), FarGuesser.tell, []

        def dies_in_its_second_text(guesser, known, position=0, *a, **k):
            texts.extend([1] * (position == 0 and bool(a)))
            if len(texts) == 2:
                guesser.link.shutdown(socket.SHUT_RDWR)
            tell(guesser, known, position, *a, **k)
        bench = ("bench", *words, "--tasks", "bench/confirm.json", "--rounds", 1, "--out", "x.json")
        with mock.patch.object(FarGuesser, "tell", dies_in_its_second_text):
            text, code = self.run_it(*bench)
        self.assertIn("the far guesser went away, so the numbers for guessing would be wrong", str(code), text)
        with open("x.json", encoding="utf-8") as f:
            self.assertEqual([r["mode"] for r in json.load(f)["rows"]], ["plain", "copying", "guessing", "plain", "copying"])
        with mock.patch.object(FarGuesser, "close", autospec=True, side_effect=FarGuesser.close) as bye:
            self.assertNotIn("went away", self.good(*bench))
        self.assertEqual(bye.call_count, 1)

    def test_run_says_when_the_far_guesser_went_away(self):
        for context, lost in ((1024, False), (32, True)):   # 32: the prompt does not fit, so the guesser hangs up
            words = self.chain_with_a_far_guesser(context)
            with mock.patch.object(FarGuesser, "close", autospec=True, side_effect=FarGuesser.close) as bye:
                text = self.good("run", *words, "--prompt", "The lamp turns, and the lamp turns, and the lamp turns again.")
            self.assertEqual("The far guesser went away" in text, lost, text)
            self.assertEqual(bye.call_count, 1)
            self.assertIn("[24 tokens", text)

    def test_a_far_guesser_that_allows_somebody_else(self):
        words = self.chain_with_a_far_guesser(allow="127.0.0.2")
        self.assertIn("it says `refused` and your address", self.run_it("run", *words, "--prompt", "x")[0])

    def test_only_a_model_in_one_file_is_warmed_up(self):
        """The places are places in the first file. Of a model in two files it once read the wrong ones, and said that the file ends too early."""
        MACHINES.update(A=Machine(free=5000, rate=1))
        toy_qwen4exp.write("wide.gguf", 12)
        toy_qwen4exp.write("two.gguf", 12, files=2)
        for path, no, cache, wanted in (("wide.gguf", False, 0, True), ("wide.gguf", False, 64, True), ("wide.gguf", True, 0, False), ("two-00001-of-00002.gguf", False, 0, False)):
            a, steps = argparse.Namespace(context=1024, threads=4, experts_in_ram=5, expert_cache=cache, no_warm_up=no), mock.Mock()
            with mock.patch("latarnik.engine.Model", steps.load), mock.patch("latarnik.warm.warm", steps.warm), mock.patch("latarnik.warm.let_go", steps.let_go):
                load(a, ToyLibrary("A"), path, "tokens", "scores")
            self.assertEqual([c[0] for c in steps.method_calls], ["load", "let_go", "warm"] if wanted else ["load", "warm"])   # llama.cpp may read and pin them itself: look after that
            self.assertEqual((bool(steps.warm.call_args[0][1]), steps.warm.call_args[1]["pinned"]), (wanted, cache > 0))

    def test_several_streams_from_the_pattern_to_a_confirmed_plan(self):
        """qwen4exp, stored in two files: no probe, wider rows, blocks of two kinds, and no way to take back a word."""
        MACHINES.update(A=Machine(free=5000, rate=2500), B=Machine(free=5000, rate=3500))
        toy_qwen4exp.write("wide.gguf", 12, files=2)
        name, quick = "wide-00001-of-00002.gguf", ("--context", 1024, "--seconds", 0.15)
        self.good("pattern", name)
        self.good("measure", "wide-00001-of-00002.pattern.gguf", "--engine", "A", "--out", "A.json", *quick)
        text, code = self.run_it("measure", name, "--last", "--guesser", "small.gguf", "--engine", "B", "--out", "B.json", *quick)
        self.assertTrue(code)
        self.assertIn("cannot take back words, so nothing can guess for it", text)
        self.good("measure", name, "--last", "--engine", "B", "--out", "B.json", *quick)
        text, port = self.good("plan", name, "A.json", "B.json", "--machines", 2, "--address", "B=127.0.0.1"), free_port()
        self.assertIn("Every machine but the first needs the patched llama.cpp library", text)
        plan = read_plan("plan.json")
        self.assertEqual(plan["model"], json.loads(json.dumps(sizes(Gguf(name)))))
        self.assertIn(plan["cuts"][0], range(4, 12))
        text = self.follow(text, port)
        self.assertIn("CONFIRMED.", text)
        self.assertIn("This run wrote plainly. It says nothing about copying and guessing.", text)
        self.assertNotIn("Guessing did not help", text)
        run = self.printed(text)["run"]
        self.assertEqual(run[run.index("--copy") + 1], "0")
        with open("confirm.json", encoding="utf-8") as f:
            self.assertEqual({r["mode"] for r in json.load(f)["rows"]}, {"plain"})

    def test_a_library_that_cannot_run_a_later_stage(self):
        """Smaller stages would not help, and no other program is to blame. So `measure` stops and says what is missing."""
        from latarnik.engine import WrongLibrary

        class Official(ToyModel):
            def __init__(self, library, path, takes="tokens", *a, **k):
                if takes == "rows":
                    raise WrongLibrary("so it is not the patched one")
                super().__init__(library, path, takes, *a, **k)
        MACHINES.update(B=Machine(free=5000, rate=1))
        toy_qwen4exp.write("wide.gguf", 12)
        with mock.patch("latarnik.engine.Model", Official):
            text, code = self.run_it("measure", "wide.gguf", "--last", "--engine", "B", "--out", "B.json", "--context", 1024, "--seconds", 0.05)
        self.assertEqual(code, "latarnik: so it is not the patched one")
        self.assertEqual([f for f in os.listdir(".") if "trial" in f], [])
        self.assertIn("incomplete: measure B again", self.run_it("plan", "wide.gguf", "B.json")[0])

    def test_when_guessing_did_not_help(self):
        """The guesser took the room of a whole machine. So do not just say "write without it"."""
        text = self.confirmed([37, 49], (28.0, 26.0, 9.0, 3.1), dict(plain=(15, 15), copying=(15, 15), guessing=(14, 14)))
        self.assertIn("Guessing did not help here", text)
        self.assertIn("this cut was made for guessing, and the guesser takes 2,900 MiB on B", text)
        self.assertIn("B.plain.json", text)
        self.assertNotIn("made for guessing", self.confirmed([37, 49], (28.0, 26.0, 9.0, 3.1), dict(plain=(15, 15), guessing=(25, 25))))

    def test_only_plain_writing_is_compared_with_the_plan(self):
        for guessed in ((60, 60), (5, 5)):
            self.assertIn("CONFIRMED.   16.0 tokens per second", self.confirmed([37, 45], (28.0, 17.5, 13.8, 3.1), dict(plain=(16, 16), copying=guessed, guessing=guessed)))

    def test_three_machines_with_a_wrong_cut_in_the_middle(self):
        """The last stage is the planned one, and the chain is whole. But A holds a block too many and C one too few."""
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=5000, rate=400), C=Machine(free=840, rate=150))
        quick = ("--context", 1024, "--seconds", 0.05)
        for name in "AC":
            self.good("measure", "big.gguf", "--engine", name, "--out", f"{name}.json", *quick)
        self.good("measure", "big.gguf", "--engine", "B", "--last", "--out", "B.json", *quick)
        text = self.good("plan", "big.gguf", "A.json", "C.json", "B.json", "--machines", 3)
        one, two = read_plan("plan.json")["cuts"]
        bench = self.printed(text)["bench"]
        bench = [{"FOLDER": "B", bench[1]: "wrong/big.stage3of3.gguf", "96": "12"}.get(w, w) for w in bench]
        places = [i + 1 for i, w in enumerate(bench) if w == "--stage"]
        for out, first in (("wrong", one + 1 if one + 1 < two else one - 1), ("right", one)):
            for m in MACHINES.values():
                m.held.clear()
            self.good("slice", "big.gguf", "--at", first, two, "--out", out)
            for i, machine, place in zip((1, 2), "AC", places):
                port = free_port()
                self.start(["stage", f"{out}/big.stage{i}of3.gguf", "--engine", machine, "--context", "1024", "--listen", "", "--allow", "127.0.0.1"], port)
                bench[place] = f"127.0.0.1:{port}"
            text, code = self.run_it(*bench)
            self.assertEqual(bool(code), out == "wrong", text)
            self.assertEqual("blocks: the plan says" in text, out == "wrong", text)
            self.assertEqual(read_plan("plan.json")["state"] == "proposal", out == "wrong")

    def test_a_stage_with_another_version(self):
        """It may use its memory in another way, and then the comparison would blame the cut."""
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=5000, rate=400))
        quick = ("--context", 1024, "--seconds", 0.05)
        self.good("pattern", "big.gguf")
        self.good("measure", "big.pattern.gguf", "--engine", "A", "--out", "A.json", *quick)
        self.good("measure", "big.gguf", "--engine", "B", "--last", "--out", "B.json", *quick)
        text, port = self.good("plan", "big.gguf", "A.json", "B.json", "--machines", 2, "--address", "B=127.0.0.1"), free_port()
        from latarnik import __version__
        with mock.patch("latarnik.__main__.describe", lambda g: f"latarnik 0.1.0\x1b[2J|{g.fingerprint()}|{'|'.join(map(str, g.part()))}"):
            with self.assertRaises(AssertionError) as caught:
                self.follow(text, port)
        self.assertIn(f"A runs Latarnik 0.1.0?[2J and was measured with {__version__}", str(caught.exception))
        self.assertEqual(read_plan("plan.json")["state"], "proposal")
        with mock.patch("latarnik.__main__.__version__", "0.9.9"):   # the same for this machine, and before anything is loaded
            text, _ = self.run_it(*self.bench)
        self.assertIn(f"B runs Latarnik 0.9.9 and was measured with {__version__}", text)

    def test_names_that_a_command_window_could_misunderstand(self):
        name = "x$(calc) & calc.gguf"
        os.replace("big.gguf", name)
        text = self.good("pattern", name, "--out", "a$b.pattern.gguf")
        self.assertIn("latarnik measure SIMPLE_NAME.pattern.gguf", text)
        self.assertIn("Rename it first", text)
        files = self.recorded(("A.json", card("A", DENSE_33B_Q4, "far", 15000, A, 2048)), ("B.json", card("B", DENSE_33B_Q4, "last", 7900, B, 2048)))
        with mock.patch("latarnik.__main__.sizes", lambda g: DENSE_33B_Q4):
            text = self.good("plan", name, *files)
        self.printed(text)
        self.assertNotIn("calc", text.split("Written:")[1])
        self.assertIn("SIMPLE_NAME stands for a file", text)
        os.replace(name, "big.gguf")
        text = self.confirmed([37, 45], (28.0, 17.5, 13.8, 3.1), dict(plain=(16, 16)), engine="my%OS%llama")
        self.assertIn("latarnik run big.gguf --engine FOLDER", text)
        self.assertIn("Write your own values for FOLDER", text)
        self.assertNotIn("%", text)

    def test_a_card_file_that_plan_would_refuse_is_never_complete(self):
        MACHINES.update(A=Machine(free=840, rate=150))
        with mock.patch("latarnik.measure.time_words", lambda model, seconds: dict(ms=1.0, windows=[0.0] * 4, finite=True)):
            text, code = self.run_it("measure", "big.gguf", "--engine", "A", "--context", 1024, "--out", "A.json")
        self.assertTrue(code)
        self.assertIn("windows is '0.0'", text)
        self.assertIn("incomplete: measure A again", self.run_it("plan", "big.gguf", "A.json")[0])

    def test_a_measurement_that_was_stopped(self):
        MACHINES.update(A=Machine(free=840, rate=150), B=Machine(free=1130, rate=400))
        calls = []

        def stop(model, seconds):
            calls.append(model)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return dict(ms=1.0, windows=[1.0] * 4, finite=True)
        with mock.patch("latarnik.measure.time_words", stop):
            self.assertEqual(self.run_it("measure", "big.gguf", "--engine", "A", "--context", 1024, "--out", "A.json")[1], "stopped")
        self.assertEqual([f for f in os.listdir(".") if "trial" in f], [])
        with open("A.json", encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)["points"]), 1)
        self.assertIn("incomplete: measure A again", self.run_it("plan", "big.gguf", "A.json")[0])

    def test_the_gate(self):
        """bench/gate.py with toy machines: it passes when both take the same time, and fails when the pattern is faster."""
        spec = importlib.util.spec_from_file_location("gate", "bench/gate.py")
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        MACHINES.update(B=Machine(free=5000, rate=400))
        words = ["big.gguf", "--blocks", "4", "12", "--engine", "B", "--context", "1024", "--seconds", "0.2"]
        for faster, said, code in ((1, "PASSED", 0), (0.8, "FAILED", 1), (None, "", "FAILED: the real stage did not run")):
            class Model(ToyModel):
                def __init__(self, library, path, *a, **k):
                    if faster is None:
                        raise RuntimeError("could not create a context")
                    super().__init__(library, path, *a, **k)
                    g = Gguf(path)
                    self.gb *= faster if g.fingerprint().startswith("pattern") else 1
                    g.close()
            out = io.StringIO()
            with mock.patch("latarnik.engine.Model", Model), contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as end:
                gate.main(words)
            self.assertEqual(end.exception.code, code, out.getvalue())
            self.assertIn(said, out.getvalue())
            self.assertEqual([f for f in os.listdir(".") if "gate" in f or "trial" in f], [])

    def test_one_machine_is_enough(self):
        MACHINES.update(A=Machine(free=840, rate=300), B=Machine(free=5000, rate=100))
        quick = ("--context", 1024, "--seconds", 0.1)
        self.good("measure", "big.gguf", "--engine", "A", "--out", "A.json", *quick)
        self.good("measure", "big.gguf", "--engine", "B", "--last", "--out", "B.last.json", *quick)   # two dots: the same machine in its second role
        text = self.good("plan", "big.gguf", "A.json", "B.last.json")
        self.assertIn("Use B alone. You do not need Latarnik for this model.", text)
        self.assertNotIn("latarnik stage", text)
        self.assertIn("no card file has this name", self.run_it("plan", "big.gguf", "A.json", "B.last.json", "--address", "C=192.0.2.1")[0])


if __name__ == "__main__":
    unittest.main()
