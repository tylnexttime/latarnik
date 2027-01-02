"""Two lines of this program became one: stages (`run`) and files of one block (`write`). What they share, and what happens when
somebody mixes them up. No graphics card and no llama.cpp needed.
"""
import argparse
import contextlib
import io
import os
import socket
import sys
import tempfile
import threading
import types
import unittest
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_chain   # the module, not its classes: unittest would run their tests here again
import toy_deepseek41
from latarnik import __version__, code, parts, wire
from latarnik.__main__ import TEMPLATES, main, parser
from latarnik.dspark import PROTOCOL as DRAFTER, FarDrafter
from latarnik.far_guess import FarGuesser, guessing_session
from latarnik.gguf import Gguf, cut, pattern
from latarnik.keeper import Chain
from latarnik.meter import Meter
from latarnik.part_chain import PROTOCOL as PART, There
from test_gguf import write_rows

STEER = "\x1b]0;owned\x07\x1b[2J"   # a terminal would obey this


class Greeter:
    """Somebody on the other side who greets in his own way, and answers the first message with SORRY."""

    def __init__(self, test, protocol, width, context, about, note=0, sorry=""):
        door = socket.create_server(("127.0.0.1", 0))
        test.addCleanup(door.close)
        self.address, text = door.getsockname(), lambda x: x.encode()[:wire.HELLO_BYTES].ljust(wire.HELLO_BYTES, b"\0")

        def greet():
            with contextlib.suppress(OSError):
                guest, _ = door.accept()
                with guest:
                    wire.send(guest, wire.HELLO, protocol, width, context, text(about), note=note)
                    if sorry and guest.recv(1):
                        wire.send(guest, wire.SORRY, payload=text(sorry))
                    while guest.recv(4096):
                        pass
        threading.Thread(target=greet, daemon=True).start()


class TestWires(unittest.TestCase):
    """Four programs wait for calls. Each says what it is, and nobody takes one for another."""

    def test_a_guesser_is_no_drafter_and_a_stage_is_no_part(self):
        guesser, stage = test_chain.start(test_chain.SmallToy(2, 1, 1.0), guessing_session), test_chain.start(test_chain.Toy("tokens", "rows"))
        for where in (guesser, stage):
            with self.assertRaisesRegex(RuntimeError, "is no drafter of this version"):
                FarDrafter(where)
            with self.assertRaisesRegex(RuntimeError, "holds something else than blocks with side doors"):
                There(where, None)

    def test_a_drafter_is_no_guesser_and_a_part_is_no_stage(self):
        drafter = f"latarnik {__version__}|drafter|1,2|99|{code()}"
        part = f"latarnik {__version__}|x|0|27|40|ggml|{code()}"
        last = types.SimpleNamespace(width=8, batch=512)
        warnings.simplefilter("ignore", ResourceWarning)   # the program ends here, and nobody closes the connection before; unittest puts the filters back
        for protocol, width, about in ((DRAFTER, 24, drafter), (PART, 31, part), (PART, 8, part)):
            with self.assertRaisesRegex(RuntimeError, "does not hold a guesser"):
                FarGuesser(Greeter(self, protocol, width, 512, about).address)
            with self.assertRaisesRegex(RuntimeError, "does not hold a stage of this model"):
                Chain([Greeter(self, protocol, width, 512, about).address], last, 512)

    def test_nobody_steers_the_terminal(self):
        folder = types.SimpleNamespace(source=b"x", total=40, doors=lambda first, end: types.SimpleNamespace(needs=()))
        for call in (lambda where: There(where, folder), FarDrafter):
            with self.assertRaises(RuntimeError) as caught:
                call(Greeter(self, PART, 31, 512, f"latarnik 9{STEER}").address)
            self.assertIn("latarnik 9?]0;owned??[2J", str(caught.exception))
        far = There(Greeter(self, PART, 31, 512, f"latarnik {__version__}|x|0|27|40|ggml|{code()}", sorry=f"no{STEER}").address, folder)
        with self.assertRaises(RuntimeError) as caught:
            far.run(1, [5], 0, {})
        far.close()
        self.assertRegex(str(caught.exception), r"could not do it: no\?\]0;owned\?\?\[2J$")
        with contextlib.redirect_stderr(io.StringIO()) as said:
            drafter = FarDrafter(Greeter(self, DRAFTER, 2, 512, f"latarnik {__version__}|drafter|1|99|{code()}", sorry=f"no{STEER}").address)
            drafter.tell(0, [5], np.zeros((1, 2), np.float32), 6)
            self.assertIsNone(drafter.take(5))
            drafter.close()
        self.assertIn("is gone (no?]0;owned??[2J)", said.getvalue())


class TestFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = lambda name: os.path.join(folder.name, name)

    def run_it(self, *words):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                main([str(w) for w in words])
                end = ""
            except SystemExit as problem:
                end = problem.code
        return out.getvalue() + str(end)

    def test_each_way_of_cutting_names_the_other(self):
        """`info` once said that DeepSeek-V4.1 cannot be cut, while another command did it."""
        toy_deepseek41.write(self.path("deep.gguf"))
        write_rows(self.path("plain.gguf"), 4)
        for words in (("info", "deep.gguf"), ("slice", "deep.gguf", "--at", 3), ("pattern", "deep.gguf")):
            self.assertIn("`latarnik blocks`", self.run_it(words[0], self.path(words[1]), *words[2:]))
        self.assertIn("use `slice`", self.run_it("blocks", self.path("plain.gguf"), "--out", self.path("b")))
        self.assertEqual(sorted(os.listdir(self.path("."))), ["deep.gguf", "plain.gguf"])

    def test_a_pattern_has_no_blocks_to_cut(self):
        """It has the full length in its header and a few rows in the file. Copied, they would be wrong numbers with a right checksum."""
        toy_deepseek41.write(self.path("deep.gguf"))
        g = Gguf(self.path("deep.gguf"))
        pattern(g, self.path("deep.pattern.gguf"), piece=1000)
        g.close()
        for where in ("--out", "--sums"):
            self.assertIn("not its weights", self.run_it("blocks", self.path("deep.pattern.gguf"), where, self.path("x")))
        self.assertFalse(os.path.exists(self.path("x")))

    def test_a_block_file_is_no_stage_and_no_whole_model(self):
        """`stage` once sent people to `run` with it, and `run` sent them back."""
        toy_deepseek41.write(self.path("deep.gguf"))
        source = parts.Source(self.path("deep.gguf"))
        made = parts.split(source, self.path("b"), range(source.blocks), say=lambda *_: None)
        source.close()
        self.assertGreater(len(made), 4)
        door, far = ("--listen", "127.0.0.1:1", "--allow", "127.0.0.1"), ("--stage", "127.0.0.1:1", "--prompt", "x")
        with mock.patch("latarnik.__main__.open_library", side_effect=AssertionError("loaded")):
            for path in made:
                for words in (("stage", path, "--engine", "x", *door), ("run", path, "--engine", "x", *far), ("guesser", path, "--engine", "x", *door), ("slice", path, "--at", 1)):
                    self.assertIn("files of one block: use `hold` and `write`", self.run_it(*words), (words[0], path))
                self.assertIn("is a block file already", self.run_it("blocks", path, "--out", self.path("again")))
        self.assertFalse(os.path.exists(self.path("again")))
        block = self.path("b/deep.block-00.gguf")   # and it has no list of words
        for words in ((self.path("deep.gguf"), block), (block, self.path("deep.gguf"))):
            self.assertIn("deep.block-00.gguf has no list of words", self.run_it("same-words", *words))

    def test_a_new_block_file_that_somebody_looks_into(self):
        """A virus scanner holds it for a moment, and then Windows refuses to give it its name."""
        toy_deepseek41.write(self.path("deep.gguf"))
        source, real, refused = parts.Source(self.path("deep.gguf")), os.replace, []

        def replace(*paths):
            if len(refused) < 3:
                refused.append(paths)
                raise PermissionError("in use")
            real(*paths)
        with mock.patch("os.replace", replace):
            made = parts.split(source, self.path("b"), [5], say=lambda *_: None)
        source.close()
        self.assertEqual((len(refused), [parts.fault(path, full=True) for path in made], len(os.listdir(self.path("b")))), (3, [None] * len(made), len(made)))

    def test_a_wrong_address_costs_no_loading(self):
        write_rows(self.path("plain.gguf"), 4)
        g = Gguf(self.path("plain.gguf"))
        cut(g, self.path("stage.gguf"), 0, 2)
        g.close()
        with mock.patch("latarnik.__main__.open_library", side_effect=AssertionError("loaded")), mock.patch("latarnik.stage.leave_at"):
            for command, name in (("stage", "stage.gguf"), ("guesser", "plain.gguf")):
                said = self.run_it(command, self.path(name), "--engine", "x", "--listen", "192.0.2.77:45100", "--allow", "127.0.0.1")
                self.assertIn("is not an address of this machine", said)

    def test_a_folder_for_the_results_is_made_before_the_work(self):
        for command, words in (("bench", ("last.gguf", "--stage", "127.0.0.1:1")), ("write", ("folder", "--here", "0-39"))):
            with mock.patch(f"latarnik.__main__.command_{command}") as work:
                self.run_it(command, *words, "--engine", "x", "--out", self.path(f"{command}/result.json"))
            self.assertEqual((work.call_count, os.path.isdir(self.path(command))), (1, True))


class TestCommands(unittest.TestCase):
    hold = ("hold", "folder", "0-26", "--engine", "x", "--listen", "127.0.0.1:1", "--allow", "127.0.0.1")
    write = ("write", "folder", "--here", "27-39", "--engine", "x")

    def parse(self, *words):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            try:
                return parser().parse_args([str(w) for w in words]), ""
            except SystemExit:
                return None, said.getvalue()

    def test_every_command_of_both_lines_is_there(self):
        commands = next(x for x in parser()._actions if isinstance(x, argparse._SubParsersAction)).choices
        self.assertEqual(set(commands), set("info slice stage guesser run bench pattern measure plan same-words verify".split())
                         | set("blocks check share part hold drafter write reference compare".split()))
        for name in ("run", "bench", "write", "reference"):
            self.assertEqual(next(x for x in commands[name]._actions if x.dest == "template").choices, TEMPLATES)
        for name, release in (("run", "b12994 or b13880"), ("hold", "release b13880"), ("write", "release b13880"), ("drafter", "release b13880")):
            self.assertIn(release, " ".join(commands[name].format_help().split()))
        said = " ".join(parser().format_help().split())
        for name in commands:   # the two families at the end of the help name all of them but one
            self.assertTrue(name == "same-words" or name in said[said.index("Two families"):], name)

    def test_numbers_that_make_no_sense(self):
        self.assertEqual((self.parse(*self.hold)[1], self.parse(*self.write)[1]), ("", ""))
        for words, option, values in ((self.hold, "--context", ("0", "-1", "x")), (self.hold, "--threads", ("0",)), (self.hold, "--batch", ("0", "32")), (self.hold, "--words-back", ("-1", "30")),
                                      (self.hold, "--expert-cache", ("-1", "nan")), (self.hold, "--expert-ram", ("-1",)), (self.write, "--patience", ("0", "nan")),
                                      (self.write, "--least", ("-0.1", "1.1", "nan")), (self.write, "--wrong-every", ("-1",)), (self.write, "--ahead", ("2",))):
            for value in values:
                self.assertIn(f"argument {option}:", self.parse(*words, f"{option}={value}")[1])
        self.assertEqual(self.parse(*self.write[:3], "0-26", "27-39", "--engine", "x", "--expert-cache", 6500, 3700)[0].expert_cache, [6500, 3700])

    def test_one_source_for_free_memory(self):
        meter = Meter(types.SimpleNamespace(find_cards=lambda: [("one", 1234, 8000), ("two", 5, 6)]), [__file__])
        cost = meter.cost(0.5)
        self.assertEqual((cost.ms, cost.card, cost.ram > 100), (500, 1234, True))
        self.assertEqual(Meter(types.SimpleNamespace(find_cards=lambda: []), [__file__]).cost(0).card, 0)


if __name__ == "__main__":
    unittest.main()
