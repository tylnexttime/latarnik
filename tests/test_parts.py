"""Very large models in files of one block, run through the side door. All on a toy model with the structure of DeepSeek-V4.1.

The first half needs no library. The second half runs the toy on the processor, with the official llama.cpp b13880:

    LATARNIK_ENGINE=FOLDER python -m unittest tests.test_parts
"""
import contextlib
import csv
import hashlib
import io
import itertools
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_deepseek41 as toy
from latarnik import deepseek41, parts, wire
from latarnik.engine import Library
from latarnik.gguf import Gguf
from latarnik.parts import HEAD, Alone, Folder, Part, Source, check_numbers, fault, split

ENGINE = os.environ.get("LATARNIK_ENGINE")
QUIET = dict(say=lambda *_: None)


def read(path):
    with open(path, "rb") as f:
        return f.read()


class Files(unittest.TestCase):
    """A toy in six files, as the real one is downloaded, and cut into files of one block."""
    more = {}

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        toy.write(cls.path("toy.gguf"), files=6, real_types=True, **cls.more)
        cls.engram = cls.path("toy-00003-of-00006.gguf")
        cls.said = []
        source = Source(cls.path("toy-00001-of-00006.gguf"))
        split(source, cls.path("all"), range(40), say=cls.said.append)
        source.close()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def path(cls, *names):
        return os.path.join(cls.folder.name, *names)

    def source(self):
        g = Source(self.path("toy-00001-of-00006.gguf"))
        self.addCleanup(g.close)
        return g

    def copy(self, name):
        shutil.copytree(self.path("all"), self.path(name), dirs_exist_ok=True)
        return Folder(self.path(name))

    def part(self, folder, first, end):
        return folder.part(first, end, engram=self.engram, **QUIET)


class TestFiles(Files):
    def test_every_number_arrives(self):
        source, folder = self.source(), Folder(self.path("all"))
        names = sorted(os.listdir(self.path("all")))
        self.assertEqual(len(names), 43)
        self.assertEqual(names[:3] + names[-3:], ["toy.block-00.gguf", "toy.block-01.gguf", "toy.block-02.gguf", "toy.frame.gguf", "toy.output.gguf", "toy.words.gguf"])
        self.assertTrue(any("--engram" in x and "00003" in x for x in self.said))   # a table with a file of its own stays where it is
        seen = {}
        for path in folder.files():
            g = Alone(path)
            self.assertIsNone(fault(path, full=True))
            if "block" in path:
                self.assertEqual(g.files[0][1], HEAD)
            for name, dims, kind, offset, size in g.tensors:
                old = next(t for t in source.tensors if t[0] == name)
                self.assertEqual((dims, kind), (old[1], old[2]))
                self.assertEqual(g.at(offset).read(old[4]), source.at(old[3]).read(old[4]), name)
                self.assertEqual((g.files[0][1] + offset) % (HEAD if "block" in path else 32), 0)
                seen[name] = seen.get(name, 0) + 1
            g.close()
        self.assertEqual(set(seen) | {deepseek41.TABLE}, {t[0] for t in source.tensors})
        twice = {name for name, n in seen.items() if n > 1}   # the frame has copies of what a stand-in may need
        self.assertEqual(twice, {x for x in deepseek41.shared(parts._settings(source)) if x in seen})

    def test_only_some_blocks_and_their_tables(self):
        for blocks, files in ((range(24, 27), {"frame", "block-24", "block-25", "block-26"}), (range(38, 40), {"frame", "output", "block-38", "block-39"}),
                              (range(0, 1), {"frame", "words", "block-00"})):
            out = self.path(f"some{blocks[0]}")
            split(self.source(), out, blocks, **QUIET)
            self.assertEqual({x.split(".")[1] for x in os.listdir(out)}, files)

    def test_a_model_in_one_file_gives_its_table_away_too(self):
        toy.write(self.path("one.gguf"), real_types=True)
        one = Source(self.path("one.gguf"))
        split(one, self.path("one"), range(40), **QUIET)
        one.close()
        part = Folder(self.path("one")).part(0, 20, **QUIET)
        self.assertEqual(os.path.basename(part.files[-1]), "one.engram.gguf")

    def test_it_goes_on_where_it_stopped(self):
        folder, said = self.copy("again"), []
        before = {path: os.stat(path).st_mtime_ns for path in folder.files()}
        os.remove(folder.file("block-07"))
        with open(folder.file("block-09"), "r+b") as f:
            f.truncate(os.path.getsize(folder.file("block-09")) - 100)
        split(self.source(), self.path("again"), range(40), say=said.append)
        self.assertIn("2 files to write", "\n".join(said))
        changed = {os.path.basename(path) for path, was in before.items() if os.stat(path).st_mtime_ns != was}
        self.assertEqual(changed, {"toy.block-07.gguf", "toy.block-09.gguf"})
        self.assertTrue(all(fault(path, full=True) is None for path in folder.files()))

    def test_damaged_files_are_found(self):
        folder = self.copy("damaged")
        path = folder.file("block-03")
        good = read(path)

        def with_(data):
            with open(path, "wb") as f:
                f.write(data)
            return fault(path), fault(path, full=True)
        self.assertEqual(with_(good), (None, None))
        self.assertTrue(all(with_(good[:-1])))
        self.assertTrue(all(with_(good[:5000])))
        self.assertTrue(all(with_(b"")))
        self.assertIn("stopped half way", with_(good[:len(good) * 2 // 3] + bytes(len(good) - len(good) * 2 // 3))[0])   # Windows gives a copy its full length at once
        big = bytearray(good + bytes(1 << 20))
        self.assertTrue(with_(bytes(big))[0])
        samples = [HEAD + (len(good) - HEAD - 4096) * i // 64 for i in range(65)]
        at = next(at for at in range(HEAD, len(good)) if not any(s <= at < s + 4096 for s in samples)) if samples[1] - samples[0] > 4096 else None
        spoiled = bytearray(good)
        spoiled[at or HEAD + 5] ^= 1
        self.assertTrue(with_(bytes(spoiled))[1])   # one bit: the full check finds it wherever it is
        with self.assertRaisesRegex(ValueError, "block-03.gguf: "):
            with_(good[:-1])
            self.part(folder, 0, 20)

    def test_checksums_from_another_machine(self):
        """Somebody cut his blocks from the same drive and read one bit wrongly. His file is as it was written, so only the other machine's checksum tells."""
        from latarnik.parts import checksum, sums
        folder, source = self.copy("sums"), self.source()
        known = sums(source, range(40), **QUIET)
        self.assertEqual(known, {os.path.basename(path): checksum(path) for path in folder.files()})
        self.assertEqual(sums(source, [30], **QUIET), {name: known[name] for name in ("toy.frame.gguf", "toy.block-30.gguf")})
        real, offset = source.at, next(t[3] for t in source.tensors if t[0] == "blk.30.ffn_down_exps.weight")

        def spoiled(at):
            f = real(at)
            return io.BytesIO(bytes([f.read(1)[0] ^ 1]) + f.read()) if at == offset else f
        os.remove(folder.file("block-30"))
        with mock.patch.object(source, "at", spoiled):
            split(source, self.path("sums"), [30], **QUIET)
        self.assertIsNone(fault(folder.file("block-30"), full=True))
        self.assertNotEqual(checksum(folder.file("block-30")), known["toy.block-30.gguf"])

    def test_an_unfinished_lookup_table(self):
        g = Alone(self.engram)
        g.close()
        start, size = g.files[0][1], g.tensors[0][4]
        self.assertEqual(parts.holes(io.BytesIO(read(self.engram)), start, size), 0)
        bad = self.path("bad", "toy-00003-of-00006.gguf")
        os.makedirs(self.path("bad"), exist_ok=True)
        for first, last, refused in ((start + 4096, start + size, True), (start + size // 2, start + size // 2 + 20000, True), (start + size // 2, start + size // 2 + 6000, False)):
            data = bytearray(read(self.engram))
            data[first:last] = bytes(last - first)
            with open(bad, "wb") as f:
                f.write(data)
            said, folder = [], self.copy("hole")
            if refused:
                with self.assertRaisesRegex(ValueError, "Is the download complete"):
                    folder.part(0, 20, engram=bad, say=said.append)
            else:   # a little hole may be the truth: say so, and go on
                folder.part(0, 20, engram=bad, say=said.append)
                self.assertTrue(any("CAREFUL" in x for x in said))

    def test_no_room(self):
        usage = type("U", (), dict(free=parts.SPARE + 1000))
        with mock.patch.object(shutil, "disk_usage", lambda _: usage), self.assertRaisesRegex(ValueError, "not enough room"):
            split(self.source(), self.path("full"), range(40), **QUIET)
        self.assertEqual(os.listdir(self.path("full")), [])

    def test_a_broken_cut_leaves_nothing_with_a_good_name(self):
        source = self.source()
        with mock.patch.object(source, "at", side_effect=OSError("the drive was pulled out")), self.assertRaises(OSError):
            parts._write(parts._Job(self.path("x.gguf"), {}, {}, [("a", (32,), 0, 128, 0)], 32), source)
        self.assertFalse(os.path.exists(self.path("x.gguf")) or os.path.exists(self.path("x.gguf.part")))

    def test_the_lookup_table_may_be_missing_and_nothing_else(self):
        for i in range(1, 7):
            shutil.copy(self.path(f"toy-0000{i}-of-00006.gguf"), self.path(f"gone-0000{i}-of-00006.gguf"))
        os.remove(self.path("gone-00003-of-00006.gguf"))
        g = Source(self.path("gone-00001-of-00006.gguf"))
        g.close()
        self.assertIn("00003", g.gone)
        self.assertNotIn(deepseek41.TABLE, [t[0] for t in g.tensors])
        shutil.copy(self.engram, self.path("gone-00003-of-00006.gguf"))
        os.remove(self.path("gone-00005-of-00006.gguf"))
        with self.assertRaisesRegex(ValueError, "holds more than the lookup table"):
            Source(self.path("gone-00001-of-00006.gguf"))


class TestMeter(unittest.TestCase):
    def test_a_card_that_is_too_small(self):
        from latarnik.part_engine import too_full
        # the real numbers: the whole model on A, blocks 0 to 26 on A, 27 to 39 on B, 25 and 26 on C
        for free, weights, cache, good in ((15074, 7960, 7168, False), (15074, 7960, 6500, True), (15074, 5383, 9700, False), (15074, 5383, 9000, True),
                                           (7095, 2932, 4200, False), (7095, 2932, 3700, True), (6777, 700, 6000, False), (6777, 700, 5200, True)):
            self.assertEqual(too_full(free, weights, cache) is None, good, (free, weights, cache))
        self.assertIn("take --expert-cache 6700 or less", too_full(15074, 7960, 7168))
        self.assertIn("fewer blocks", too_full(7000, 6800, 1000))

    def test_reading_a_file_is_counted(self):
        from latarnik import meter
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(os.urandom(3 << 20))
        self.addCleanup(os.remove, f.name)
        before = meter._process()
        read(f.name)
        if os.name == "nt":   # Linux counts only what really came from the disk
            self.assertGreaterEqual(meter._process() - before, 3 << 20)
        self.assertGreater(meter.ram_mib(), 100)

    def test_what_linux_writes(self):
        from latarnik.meter import _numbers
        self.assertEqual(_numbers(["MemAvailable:   22000000 kB\n", "HugePages_Total:       0\n", "\n"]), {"MemAvailable": 22000000, "HugePages_Total": 0})


class TestParts(Files):
    def test_moving_a_cut_writes_the_first_16_kb_only(self):
        folder = self.copy("move")
        path = folder.file("block-27")
        before = read(path)
        part = self.part(folder, 27, 40)
        after = read(path)
        self.assertNotEqual(before[:HEAD], after[:HEAD])
        self.assertEqual(before[HEAD:], after[HEAD:])
        self.assertIsNone(fault(path, full=True))   # the checksums are about the numbers
        g = Alone(path)
        g.close()
        self.assertEqual(({t[0].split(".")[1] for t in g.tensors}, g.meta["latarnik.block"]), ({"0"}, 27))
        self.assertEqual([os.path.basename(x).split(".")[1] for x in part.files], ["part-27-39", "output"] + [f"block-{i}" for i in range(27, 40)])
        self.part(folder, 0, 40)
        self.assertEqual(read(path), before)

    def test_it_does_not_write_what_is_right_already(self):
        folder = self.copy("twice")
        part = self.part(folder, 24, 27)
        before = {path: os.stat(path).st_mtime_ns for path in part.files}
        self.assertEqual({path: os.stat(path).st_mtime_ns for path in self.part(folder, 24, 27).files}, before)

    def test_blocks_on_two_drives(self):
        one, two = self.path("fast"), self.path("slow")
        said = []
        split(self.source(), one, range(0, 5), **QUIET)
        split(self.source(), two, range(5, 40), say=said.append)
        folder = Folder(one, [two])
        part = self.part(folder, 0, 40)
        self.assertEqual([os.path.dirname(x) for x in part.files], [one, one, two] + [one] * 5 + [two] * 35 + [os.path.dirname(self.engram)])
        self.assertEqual(len(folder.files()), 43)
        self.assertEqual([os.path.dirname(x) for x in self.part(Folder(two, [one]), 2, 20).files[:5]], [two, one, one, one, two])
        with self.assertRaisesRegex(ValueError, "block-05.gguf: it is missing"):
            self.part(Folder(one), 2, 8)
        shutil.copy(os.path.join(one, "toy.frame.gguf"), os.path.join(one, "another.frame.gguf"))
        with self.assertRaisesRegex(ValueError, "of one model"):
            Folder(one, [two])

    def shared(self, one, two, cut=5):
        split(self.source(), self.path(one), range(0, cut), **QUIET)
        split(self.source(), self.path(two), range(cut, 40), **QUIET)
        folder = Folder(self.path(one), [self.path(two)])
        parts.share(folder, range(40), **QUIET)
        return folder

    def test_a_block_shared_between_two_drives(self):
        folder, source = self.shared("c", "e"), self.source()
        self.assertEqual(len(folder.files()), 83)
        seen = {}
        for path in folder.files():
            self.assertIsNone(fault(path, full=True), path)
            g = Alone(path)
            if "block" in path:
                self.assertEqual(g.files[0][1], HEAD)
                for name, dims, kind, offset, size in g.tensors:
                    old = next(t for t in source.tensors if t[0] == name)
                    self.assertEqual((dims, kind, g.at(offset).read(old[4])), (old[1], old[2], source.at(old[3]).read(old[4])), name)
                    seen[name] = os.path.dirname(path)
            g.close()
        self.assertEqual(set(seen), {t[0] for t in source.tensors if t[0].startswith("blk.")})
        for i in range(40):
            self.assertEqual({seen[f"blk.{i}.ffn_gate_exps.weight"], seen[f"blk.{i}.ffn_up_exps.weight"]}, {self.path("c"), self.path("e")})
            self.assertEqual(seen[f"blk.{i}.ffn_gate_exps.weight"], self.path("c" if i < 5 else "e"))
        said = []
        parts.share(folder, range(3), say=said.append)
        self.assertEqual(said, [f"block {i} is shared already" for i in range(3)])
        whole, now = self.part(Folder(self.path("all")), 2, 20), self.part(folder, 2, 20)
        self.assertEqual((now.expert_bytes, now.on_card), (whole.expert_bytes, whole.on_card))
        self.assertEqual(len(now.files), len(whole.files) + 18)
        self.part(folder, 14, 30)   # moving the cut numbers both halves
        with self.assertRaisesRegex(ValueError, "other half of block 8"):
            self.part(Folder(self.path("e")), 8, 14)

    def test_kinds_of_blocks_share_the_expert_cache(self):
        """Measured on 2 January 2027: 13 blocks of one kind and 3,700 MiB gave 205 places, as the log of llama.cpp says."""
        part = Part([], 27, 40, 40, "", None, 0, 6, kinds=((13, 18_800_640),))
        self.assertTrue(200 <= part.places(3700 << 20)[0] <= 205)
        three = part._replace(kinds=((1, 8_664_576), (19, 8_668_000)))   # and with 3,600 MiB a kind with one block of 20 got 20 places: never say more
        self.assertLessEqual(three.places(3600 << 20)[0], 20)
        self.assertIsNone(part.too_small(3700 << 20, 31))
        self.assertIsNone(part.too_small(0, 31))
        two = part._replace(kinds=((1, 8_000_000), (26, 9_000_000)))   # every kind gets the same share, so one block alone gets little
        few, many = two.places(9000 << 20)
        self.assertEqual((few, many), (37, 1002))
        self.assertIsNone(two.too_small(9000 << 20, 6))
        said = two.too_small(9000 << 20, 8)
        self.assertIn("2 kinds of blocks, and the smallest share has room for 37 experts", said)
        self.assertIn("Take --batch 6 or --expert-cache ", said)
        self.assertIsNone(two.too_small(int(said.split()[-1]) << 20, 8))   # what it advises is enough
        self.assertNotIn("--batch", two.too_small(100 << 20, 8))           # not even one word
        from latarnik.part_engine import PartModel
        library = mock.Mock(new=True, cards=["a card"])
        library.name = "toy"
        library.ram = None
        doors = mock.Mock(most_context=4096, gives={}, takes={}, looks=(), every_word=False)
        with mock.patch("latarnik.part_engine.doors", mock.Mock(same_build=lambda *_: True)), self.assertRaisesRegex(ValueError, "Take --batch 6"):
            PartModel(library, two._replace(doors=doors), batch=8, expert_cache_mib=9000)
        self.assertEqual((two.places(3500 << 20)[0], two.too_small(3500 << 20, 2)), (14, None))   # enough for batches of 2, and taking back needs room for 3
        with mock.patch("latarnik.part_engine.doors", mock.Mock(same_build=lambda *_: True)), self.assertRaisesRegex(ValueError, "ready for 3 words at once.*Only the first machine"):
            PartModel(library, two._replace(doors=doors), batch=2, expert_cache_mib=3500, words_back=1)
        library.llama.llama_model_load_from_splits.assert_not_called()   # refused before anything is loaded
        library.llama.llama_init_from_model.return_value = None
        for batch, cache, back, ready in ((2, 3500, 0, 2), (1, 3500, 0, 1), (2, 9000, 1, 3), (3, 9000, 1, 3)):   # if nobody asked for it, the part runs all the same
            with mock.patch("latarnik.part_engine.doors", mock.Mock(same_build=lambda *_: True)), contextlib.redirect_stderr(io.StringIO()) as said:
                with self.assertRaisesRegex(RuntimeError, "could not create a context"):   # so it came past all checks
                    PartModel(library, two._replace(doors=doors), batch=batch, expert_cache_mib=cache)
            settings = library.llama.llama_context_default_params.return_value
            self.assertEqual((settings.n_rs_seq, settings.n_ubatch), (back, ready))
            self.assertEqual("blocks 27 to 39 run with --words-back 0" in said.getvalue(), not back, said.getvalue())
        real = self.part(Folder(self.path("all")), 0, 40)
        self.assertEqual(sum(blocks for blocks, _ in real.kinds), 40)
        self.assertEqual(real.kinds, self.part(self.shared("k1", "k2"), 0, 40).kinds)

    def test_the_command_takes_a_range(self):
        from latarnik.__main__ import main
        split(self.source(), self.path("r1"), range(0, 8), **QUIET)
        os.makedirs(self.path("r2"), exist_ok=True)
        with mock.patch("builtins.print"):
            main(["share", self.path("r1"), "2-5", "--also", self.path("r2")])
            with self.assertRaises(SystemExit) as end:
                main(["check", self.path("r1"), "--also", self.path("r2")])
        self.assertEqual(end.exception.code, 0)
        self.assertEqual(sorted(os.listdir(self.path("r2"))), [f"toy.block-0{i}-up.gguf" for i in (2, 3, 4, 5)])

    def test_sharing_needs_two_drives_and_room(self):
        with self.assertRaisesRegex(ValueError, "two different drives"):
            parts.share(Folder(self.path("all")), [1], **QUIET)
        with self.assertRaisesRegex(ValueError, "two different drives"):
            parts.share(Folder(self.path("all"), [self.path("all")]), [1], **QUIET)
        folder = self.copy("full")
        os.makedirs(self.path("other"), exist_ok=True)
        folder = Folder(self.path("full"), [self.path("other")])
        with mock.patch.object(shutil, "disk_usage", return_value=mock.Mock(free=parts.SPARE)), self.assertRaisesRegex(ValueError, "to spare"):
            parts.share(folder, [3], **QUIET)
        before = read(folder.file("block-03"))
        with mock.patch.object(parts, "_write", side_effect=OSError("the drive is gone")), self.assertRaises(OSError):
            parts.share(folder, [3], **QUIET)
        real = parts.fault
        with mock.patch.object(parts, "fault", side_effect=lambda path, full=False: "its checksum is wrong" if "-up" in path else real(path, full)), self.assertRaisesRegex(ValueError, "Block 3 is as it was"):
            parts.share(folder, [3], **QUIET)
        self.assertEqual(read(folder.file("block-03")), before)
        self.assertEqual(os.listdir(self.path("other")), [])

    def test_sharing_may_be_stopped_at_any_moment(self):
        split(self.source(), self.path("whole"), range(0, 5), **QUIET)   # freshly cut: other tests give the blocks of the common folder new numbers
        whole = Folder(self.path("whole"))
        good, real = read(whole.file("block-03")), os.fsync
        for moment in (1, 2, 3, 4):   # the other half is written; shortened; the end moved and read; the new head written
            one, two = self.path(f"stop{moment}"), self.path(f"stop{moment}b")
            split(self.source(), one, range(0, 5), **QUIET)
            os.makedirs(two)
            folder, count = Folder(one, [two]), []

            def stop(number):
                count.append(number)
                real(number)
                if len(count) == moment:
                    raise KeyboardInterrupt
            with mock.patch.object(os, "fsync", side_effect=stop), self.assertRaises(KeyboardInterrupt):
                parts.share(folder, [3], **QUIET)
            path = folder.file("block-03")
            if moment == 1:
                self.assertEqual(read(path), good)
            elif moment < 4:
                self.assertIsNotNone(fault(path), moment)   # also the quick check, and also without the other folder
                with self.assertRaises(ValueError):
                    parts.share(folder, [3], **QUIET)
                split(self.source(), one, [3], **QUIET)     # "cut it again"
            parts.share(folder, [3], **QUIET)
            for end in (path, folder.file("block-03-up")):
                self.assertIsNone(fault(end, full=True))
                self.assertEqual(parts.checksum(end), parts.checksum(whole.file("block-03")))

    def test_sharing_refuses_what_is_damaged_or_in_use(self):
        import mmap
        folder = self.copy("damaged")
        os.makedirs(self.path("damaged2"), exist_ok=True)
        folder = Folder(self.path("damaged"), [self.path("damaged2")])
        path = folder.file("block-03")
        before = read(path)
        with open(path, "r+b") as f:
            for at in range(HEAD, len(before), 997):   # a wrong byte that the quick check does not see
                f.seek(at)
                f.write(bytes([before[at] ^ 1]))
                f.flush()
                if fault(path) is None:
                    break
                f.seek(at)
                f.write(before[at:at + 1])
            else:
                at = None
        if at is not None:
            with self.assertRaisesRegex(ValueError, "checksum is wrong"):
                parts.share(folder, [3], **QUIET)
            with open(path, "r+b") as f:
                f.write(before)
        if os.name == "nt":   # Linux lets everybody shorten a file that somebody reads
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ):
                with self.assertRaisesRegex(ValueError, "in use"):
                    parts.share(folder, [3], **QUIET)
            import ctypes as C
            kernel = C.WinDLL("kernel32")
            kernel.CreateFileW.restype, kernel.CloseHandle.argtypes = C.c_void_p, (C.c_void_p,)
            reader = kernel.CreateFileW(path, 0x80000000, 7, None, 3, 0, None)   # as llama.cpp's reader opens it: everybody may do everything
            self.addCleanup(kernel.CloseHandle, reader)
            with self.assertRaisesRegex(ValueError, "in use"):   # a library that let go of its mapping has only this left
                parts.share(folder, [3], **QUIET)
        self.assertEqual(read(path), before)
        self.assertEqual(os.listdir(self.path("damaged2")), [])

    def test_shared_blocks_still_know_the_checksum_of_the_whole_one(self):
        from latarnik.__main__ import main
        one, two, sums = self.path("s1"), self.path("s2"), self.path("sums.json")
        split(self.source(), one, range(0, 5), **QUIET)
        os.makedirs(two, exist_ok=True)
        known = {os.path.basename(path): parts.checksum(path) for path in Folder(one).files()}

        def check(*more):
            with open(sums, "w") as f:
                json.dump(known, f)
            with mock.patch("builtins.print"), self.assertRaises(SystemExit) as end:
                main(["check", one, *more, "--against", sums])
            return end.exception.code
        parts.share(Folder(one, [two]), [1, 3], **QUIET)
        self.assertEqual(check("--also", two), 0)
        self.assertNotEqual(check(), 0)   # the other halves are missing
        name = next(name for name in known if "block-03" in name)
        known[name] = known[name][::-1]
        self.assertNotEqual(check("--also", two), 0)

    def test_a_wrong_row_of_numbers_is_refused(self):
        folder = self.copy("row")
        part = self.part(folder, 24, 27)
        check_numbers(part)
        self.part(folder, 0, 40)   # somebody else gave the blocks their old numbers again
        with self.assertRaisesRegex(ValueError, "holds block 24 under number"):
            check_numbers(part)
        part = self.part(folder, 24, 27)
        for files in (part.files[:-1], [part.files[0], *part.files[2:]], [part.files[0], part.files[2], part.files[1], part.files[3]]):
            with self.assertRaises(ValueError):
                check_numbers(part._replace(files=files))

    def test_settings(self):
        folder = self.copy("settings")

        def meta(first, end):
            g = Gguf(self.part(folder, first, end).files[0])
            g.close()
            return {key.replace("deepseek41.", ""): value[1] if isinstance(value, tuple) else value for key, value in g.meta.items()}, {t[0] for t in g.tensors}, g
        m, names, g = meta(27, 40)
        self.assertEqual((m["block_count"], m["attention.compress_ratios"], len(m["swiglu_clamp_exp"]), g.part()), (13, [1] * 13, 13, (27, 40, 40)))
        self.assertEqual((m["attention.kv_source_layers"], m["attention.indexer.source_layers"]), ([0], [0, 1, 5, 9]))
        self.assertFalse([key for key in m if "ple." in key or "engram" in key or "candidate" in key or "split" in key])
        self.assertEqual(names, {"output_norm.weight", "token_embd.weight"} | {"blk.0." + x for x in deepseek41.SOURCE + deepseek41.INDEX if "gate" not in x})
        m, names, _ = meta(24, 27)   # block 24 has an index of its own
        self.assertEqual((m["attention.kv_source_layers"], m["attention.indexer.source_layers"]), ([0], [0]))
        self.assertEqual(names, {"output_norm.weight", "token_embd.weight", "output.weight"} | {"blk.0." + x for x in deepseek41.SOURCE if "gate" not in x})
        m, names, _ = meta(14, 24)
        self.assertEqual((m["attention.kv_source_layers"], m["attention.indexer.source_layers"], m["attention.indexer.candidate_source_layer"]), ([0, 6], [0, 6], 6))
        self.assertEqual((m["ple.layers"], m["ple.head_vocab_sizes"], m["ple.head_offsets"][0]), ([0], toy.PRIMES[24:], sum(toy.PRIMES[:24])))
        self.assertEqual(m["ple.layer_multipliers"][0], 67716810739261)
        m, names, _ = meta(0, 40)
        self.assertEqual((m["attention.compress_ratios"], m["attention.indexer.source_layers"], names), (toy.RATIOS[:40], toy.INDEXED, {"output_norm.weight"}))

    def test_what_cannot_be_a_part(self):
        folder = self.copy("cannot")
        for first, end, why in ((5, 40, "one row for two words"), (0, 15, "one row for two words"), (30, 41, "only blocks 0 to 39"), (8, 8, "only blocks")):
            with self.assertRaisesRegex(ValueError, why):
                self.part(folder, first, end)
        with self.assertRaisesRegex(ValueError, "--engram"):
            folder.part(0, 20, **QUIET)
        with self.assertRaisesRegex(ValueError, "is not the lookup table"):
            folder.part(0, 20, engram=folder.file("words"), **QUIET)
        os.remove(folder.file("block-30"))
        with self.assertRaisesRegex(ValueError, "block-30.gguf: it is missing"):
            self.part(folder, 27, 40)
        toy.write(self.path("toy.gguf"), real_types=True, top=25)   # another model with the same name
        other = Source(self.path("toy.gguf"))
        split(other, self.path("other"), [30], **QUIET)
        other.close()
        shutil.copy(self.path("other", "toy.block-30.gguf"), folder.file("block-30"))
        with self.assertRaisesRegex(ValueError, "belongs to another model"):
            self.part(folder, 27, 40)

    def test_doors(self):
        folder = self.copy("doors")
        doors = lambda first, end: folder.doors(first, end)
        self.assertEqual(doors(0, 20).gives, {"rows": ("l_out-19", 1), "mix": ("hc_pre-19", 2)})
        self.assertEqual((doors(20, 40).gives, doors(20, 40).needs, set(doors(20, 40).takes)), ({}, ("rows", "mix"), {"hc_init", "hc_attn_pre-0"}))
        self.assertEqual(doors(0, 24).gives["latent"], ("comp_latent-20", 1))
        self.assertNotIn("picks", doors(0, 24).gives)   # block 24 picks by itself
        self.assertEqual((doors(24, 27).gives["latent"], doors(24, 27).gives["picks"]), (("comp_latent-0", 1), ("idx_top_k-0", 1)))
        self.assertEqual((doors(25, 30).gives["latent"], doors(25, 30).gives["picks"]), (("comp_latent-0", 1), ("idx_top_k-3", 1)))
        self.assertEqual(doors(25, 27).gives["picks"], ("idx_top_k-0", 1))
        self.assertEqual(doors(27, 40).needs, ("rows", "mix", "latent", "picks"))
        self.assertEqual((doors(14, 20).looks, doors(20, 27).looks), (("engram_out-0",), ()))


@unittest.skipUnless(ENGINE, "LATARNIK_ENGINE is not set: a folder with llama.cpp b13880")
class Running(Files):
    context = 512

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.library = Library(ENGINE)
        cls.text = np.random.default_rng(5).integers(3, 260, 330).tolist()
        cls.blocks = Folder(cls.path("all"))
        whole = cls.load(0, 40)
        cls.want = cls.through([whole])
        whole.close()

    @classmethod
    def load(cls, first, end, doors=None, **more):
        from latarnik.part_engine import PartModel
        part = cls.blocks.part(first, end, engram=cls.engram, **QUIET)
        return PartModel(cls.library, part._replace(doors=doors) if doors else part, **{**dict(context=cls.context, threads=2), **more})

    def chain(self, *cuts, **more):
        at = [0, *cuts, 40]
        models = [self.load(first, end, **more) for first, end in zip(at, at[1:])]
        for model in models:
            self.addCleanup(lambda m=model: m.close() if m.ctx else None)
        return models

    @classmethod
    def through(cls, models, change=lambda things: things, text=None):
        """The scores after every batch of the text, in batches of different sizes."""
        out, at, text = [], 0, text or cls.text
        for n in [31, 31, 18] + [1] * 40 + [5, 31, 31, 2] + [1] * 400:
            things = {}
            if at + n > len(text):
                break
            for model in models:
                things = model.run(text[at:at + n], at, change(things))
            out.append(things["scores"][0])
            at += n
        return np.stack(out)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(float(np.abs(a - b).max()), 0.0)


class TestRunning(Running):
    def test_parts_give_the_scores_of_the_whole(self):
        for cuts in ((1,), (8,), (14,), (20,), (24,), (27,), (24, 27), (25, 27), (2, 14, 21, 30, 39)):
            models = self.chain(*cuts)
            for _ in range(2):   # the second time nothing of the first text may be left
                self.same(self.through(models), self.want)
            for model in models:
                model.close()

    def test_blocks_on_two_drives_give_the_same_scores(self):
        old = type(self).blocks
        for place in ("c", "e"):
            os.makedirs(self.path(place), exist_ok=True)
        for i, path in enumerate(old.files()):
            shutil.copy(path, self.path("c" if i % 2 else "e"))
        type(self).blocks = Folder(self.path("c"), [self.path("e")])
        try:
            parts.share(self.blocks, range(40), **QUIET)
            self.assertEqual(len(self.blocks.files()), 83)
            models = self.chain(14, 27)
            self.same(self.through(models), self.want)
            for model in models:
                model.close()
        finally:
            type(self).blocks = old

    def test_small_batches(self):
        """The 2-bit edition needs them. With as many words to take back as usual, llama.cpp would end the program."""
        from latarnik.part_chain import PartChain
        for size in (1, 2, 5, 6):
            scores = []
            for cuts in ((), (20, 27)):
                models = self.chain(*cuts, batch=size)
                chain = PartChain([mock.Mock(part=m.part, batch=m.batch, context=m.context, mark=0, run=lambda epoch, words, at, things, m=m: m.run(words, at, things)) for m in models])
                scores.append(np.stack([chain.read(self.text[:33]), chain.run([self.text[33]], 33)]))
                for m in models:
                    m.close()
            self.same(*scores)

    def test_the_controls_fail(self):
        from latarnik.part_chain import without_mix
        models = self.chain(27)
        self.assertGreater(np.abs(self.through(models, without_mix) - self.want).max(), 0.1)
        doors = self.blocks.doors(0, 27)
        first = self.load(0, 27, doors._replace(gives={**doors.gives, "mix": ("hc_pre-26", 1)}))   # the weights of the attention: easy to take by mistake
        self.addCleanup(first.close)
        self.assertGreater(np.abs(self.through([first, models[1]]) - self.want).max(), 0.1)
        self.same(self.through(models), self.want)

    def test_stopping_early_changes_nothing(self):
        models = self.chain(20, stop_early=False)
        self.same(self.through(models), self.want)

    def test_taking_words_back(self):
        models, wrong = self.chain(20, 27), [7, 8, 9, 10]

        def run(words, at):
            things = {}
            for model in models:
                things = model.run(words, at, things)
            return things["scores"][0]
        run(self.text[:31], 0)
        straight = [run([word], 31 + i) for i, word in enumerate(self.text[31:35])]
        run(self.text[:31], 0)
        run([self.text[31], *wrong], 31)   # one right word and four wrong guesses in one batch
        self.assertLess(np.abs(run([self.text[32]], 32) - straight[1]).max(), 1e-4)   # a batch of another shape rounds differently
        self.assertLess(np.abs(run([self.text[33]], 33) - straight[2]).max(), 1e-4)
        with self.assertRaisesRegex(RuntimeError, "cannot take back"):
            run([self.text[20]], 20)
        run(self.text[:31], 0)   # a new text is always possible
        self.same(run([self.text[31]], 31), straight[0])

    def test_it_refuses_what_makes_no_sense(self):
        first, last = self.chain(27)
        things = first.run(self.text[:5], 0)
        self.assertEqual({name: x.shape for name, x in things.items()}, {"rows": (5, 256), "mix": (5, 4), "latent": (5, 16), "picks": (5, 24)})
        for words, at, came, why in ((self.text[:5], 3, things, "position 3"), ([], 0, things, "0 words"), (self.text[:32], 0, things, "32 words"), ([264], 0, things, "does not know"),
                                     (self.text[:5], 0, {}, "needs rows, mix, latent, picks"), (self.text[:5], 0, {**things, "picks": things["picks"] + 5000}, "outside of the memory"),
                                     (self.text[:5], 0, {**things, "rows": things["rows"][:4]}, "bytes in llama.cpp")):
            with self.assertRaisesRegex((ValueError, RuntimeError), why):
                last.run(words, at, came)
        last.rewind(0)
        last.run(self.text[:5], 0, things)
        for more in (dict(batch=32), dict(context=20000)):
            with self.assertRaisesRegex(ValueError, "at most 31 words in a batch and 16384"):
                self.load(0, 27, **more)
        with self.assertRaisesRegex(RuntimeError, "never computed no_such_step"):
            doors = self.blocks.doors(0, 27)
            odd = self.load(0, 27, doors._replace(gives={**doors.gives, "mix": ("no_such_step", 1)}))
            self.addCleanup(odd.close)
            odd.run(self.text[:5], 0)

    def test_a_number_that_is_none(self):
        """Without an error the best word would be number 0 for ever."""
        first, last = self.chain(27)
        things = first.run(self.text[:5], 0)
        spoiled = {**things, "rows": things["rows"].copy()}
        spoiled["rows"][-1, 7] = np.nan
        with self.assertRaisesRegex(RuntimeError, "not a number came in as `rows` for blocks 27 to 39"):
            last.run(self.text[:5], 0, spoiled)
        with mock.patch.object(last, "_sound") as sound:   # llama.cpp itself says nothing
            self.assertTrue(np.isnan(last.run(self.text[:5], 0, spoiled)["scores"]).all())
        self.assertEqual(sound.call_args[0][1], "came out as scores of")
        with self.assertRaisesRegex(RuntimeError, "came out as scores of blocks 27 to 39"):
            last._sound(*sound.call_args[0])
        middle = self.load(20, 27)   # nor does a part in the middle
        self.addCleanup(middle.close)
        middle._writes = {**middle._writes, b"hc_init": lambda came, seen: came["rows"] * np.float32(np.inf)}
        ready = self.load(0, 20)
        self.addCleanup(ready.close)
        with self.assertRaisesRegex(RuntimeError, "came out as `rows` of blocks 20 to 26"):
            middle.run(self.text[:5], 0, ready.run(self.text[:5], 0))

    def test_another_model_through_the_same_door(self):
        """qwen4exp: its stages come from `slice`, and later ones needed a patched library until now."""
        import toy_qwen4exp
        from latarnik import doors
        from latarnik.gguf import cut
        from latarnik.part_engine import PartModel
        toy_qwen4exp.write(self.path("q.gguf"), 12)
        g = Gguf(self.path("q.gguf"))
        self.addCleanup(g.close)

        def load(first, end):
            path = self.path(f"q{first}-{end}.gguf")
            cut(g, path, first, end)
            model = PartModel(self.library, Part([path], first, end, 12, "", doors.find("qwen4exp", g.meta, first, end)), context=512, threads=2, words_back=0)
            self.addCleanup(model.close)
            return model
        want = self.through([load(0, 12)])
        for cuts in ((5,), (4, 8)):
            at = [0, *cuts, 12]
            self.same(self.through([load(first, end) for first, end in zip(at, at[1:])]), want)


class TestManyRows(Running):
    """As in the real model, more rows are picked than there are at the beginning of a text, so the number of picks grows."""
    more, context = dict(top=300), 1024

    def test_picks_grow(self):
        text = np.random.default_rng(6).integers(3, 260, 420).tolist()
        whole, models, widths = self.chain(), self.chain(27), set()

        def note(things):
            widths.update([things["picks"].shape[1]] if "picks" in things else [])
            return things
        self.same(self.through(models, note, text=text), self.through(whole, text=text))
        self.assertEqual(widths, {256, 300})


    def test_only_a_long_prompt_shows_wrong_picks(self):
        """The picks of block 20 instead of 24. While all rows are picked, nobody can see that."""
        from latarnik.meter import Meter
        from latarnik.part_chain import Here, PartChain, write
        from latarnik.reference import best, both, feed, judge, same_batches
        text, doors = np.random.default_rng(6).integers(3, 260, 420).tolist(), self.blocks.doors(0, 27)
        here = lambda model: Here(model, Meter(self.library, model.part.files))
        whole = PartChain([here(self.load(0, 40))])
        right = PartChain([here(m) for m in self.chain(27)])
        wrong = PartChain([here(self.load(0, 27, doors._replace(gives={**doors.gives, "picks": ("idx_top_k-20", 1)}))), right.parts[1]])
        self.addCleanup(wrong.parts[0].close)
        for length, seen in ((40, False), (420, True)):
            top, early = [], []
            words, _ = write(whole, text[:length], 8, on_scores=lambda x: top.append(best(x)), on_reading=lambda x: early.append(best(x)))
            reference = dict(prompt=text[:length], words=words, top=top, early=early, batch=31)
            self.assertEqual(len(early), (length - 1) // 31)
            said = []
            self.assertTrue(judge(reference, *both(right, feed(reference, 31)), exact=True, say=said.append)[0], said)
            self.assertEqual(judge(reference, *both(wrong, feed(reference, 31)), exact=True, say=said.append)[0], not seen, said)
        self.assertTrue(any("in the prompt, which has 420 words" in x for x in said))
        self.assertEqual(same_batches(reference, 8)["early"], [])   # other batches, other places
        with self.assertRaisesRegex(ValueError, "in batches of 31 words and this is 8"):
            same_batches(reference, 8, exact=True)
        whole.close()


class TestRealHeads(Running):
    """With the head sizes of the real model."""
    more = dict(heads=toy.REAL)

    def test_parts_give_the_scores_of_the_whole(self):
        for cuts in ((14,), (24, 27), (25, 30)):
            self.same(self.through(self.chain(*cuts)), self.want)


class TestChain(Running):
    def serve(self, model, allow="127.0.0.1", seconds=3, about=None, stay=True):
        from latarnik.meter import Meter
        from latarnik.part_chain import describe, session
        from latarnik.stage import serve
        ready, where, said = threading.Event(), [], []
        done = threading.Thread(target=serve, args=(model, ("127.0.0.1", 0), allow, seconds), daemon=True,
                                kwargs=dict(about=about or describe(model), session=session(Meter(self.library, model.part.files)), say=lambda *x: said.append(" ".join(map(str, x))),
                                            ready=lambda a: (where.append(a), ready.set())))
        done.start()
        if stay:
            self.addCleanup(done.join)   # before the model is closed
        ready.wait(5)
        return where[0], said

    def test_writing_over_connections(self):
        from latarnik.meter import Lines, Meter
        from latarnik.part_chain import Here, PartChain, There, write
        whole, a, c, b = self.load(0, 40), *self.chain(24, 27)
        alone = PartChain([Here(whole, Meter(self.library, whole.part.files))])
        lines = Lines(self.path("lines.csv"))
        far = [There(self.serve(m)[0], self.blocks) for m in (a, c)]
        chain = PartChain([*far, Here(b, Meter(self.library, b.part.files))], lines)
        for text in (self.text[:50], self.text[100:140], self.text[:50]):
            self.assertEqual(write(chain, text, 40)[0], write(alone, text, 40)[0])
        lines.close()
        alone.close()
        with open(self.path("lines.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3 * 3 * (2 + 39))
        self.assertEqual(([r["blocks"] for r in rows[:4]], rows[-1]["text"], rows[0]["words"]), (["0-23", "24-26", "27-39", "0-23"], "3", "31"))
        self.assertTrue(all(float(r["total_ms"]) >= float(r["compute_ms"]) > 0 and int(r["free_ram_mib"]) > 100 for r in rows))
        with self.assertRaisesRegex(ValueError, "do not fit"):
            write(chain, self.text, 400)
        for p in far:
            p.close()

    def test_the_epoch_and_the_order_of_parts(self):
        from latarnik.part_chain import PartChain

        class Fake:
            batch, context, cost, mark = 31, 512, None, 0

            def __init__(self, first, end, seen):
                self.part, self.name, self.seen = Part([], first, end, 40, "", None), f"{first}-{end}", seen

            def run(self, epoch, words, at, things):
                self.seen.append((epoch, at))
                return {"scores": np.zeros((1, 5))}
        seen = []
        for ends in ([(0, 20), (21, 40)], [(0, 20), (20, 39)], [(20, 40)], [(20, 40), (0, 20)]):
            with self.assertRaises(RuntimeError):
                PartChain([Fake(*x, seen) for x in ends])
        chain = PartChain([Fake(0, 40, seen)])
        for words, at in (([1, 2], 0), ([3], 2), ([4, 5], 3), ([6], 4), ([1], 0)):
            chain.run(words, at)
        self.assertEqual(seen, [(1, 0), (1, 2), (1, 3), (2, 4), (3, 0)])

    def call(self, where):
        s = socket.create_connection(where, 5)
        self.addCleanup(s.close)
        s.settimeout(5)
        return s

    def hello(self, where):
        s = self.call(where)
        self.assertEqual(wire.HEADER.unpack(wire.receive(s, 16))[0], wire.HELLO)
        wire.receive(s, 128)
        return s

    def test_bad_guests(self):
        """Whatever a guest sends, the visit ends and the next one is served."""
        from latarnik.part_chain import WIDTH, pack
        first, last = self.chain(27)
        things = first.run(self.text[:2], 0)
        where, said = self.serve(last)
        good = np.array(self.text[:2], np.int32).tobytes() + pack(things, last.doors.needs)
        ask = lambda s, *a, **k: wire.send(s, *a, **k)
        for name, message in (("another operation", (wire.TOKENS, 1, 0, 2, good)), ("too many words", (wire.PART, 1, 0, 32, good)), ("no words", (wire.PART, 1, 0, 0, b"")),
                              ("beyond the context", (wire.PART, 1, 511, 2, good)), ("rows of another width", (wire.PART, 1, 0, 2, good[:8] + WIDTH.pack(255) + good[12:])),
                              ("a huge width", (wire.PART, 1, 0, 2, good[:8] + WIDTH.pack(1 << 31) + good[12:]))):
            s = self.hello(where)
            ask(s, *message)
            with self.assertRaises((EOFError, ConnectionError), msg=name):
                wire.receive(s, 16)
        for name, message in (("a word that does not exist", np.array([999, 1], np.int32).tobytes() + good[8:]), ("picks outside", good[:-4] + np.array([1 << 20], np.int32).tobytes())):
            s = self.hello(where)
            ask(s, wire.PART, 1, 0, 2, message)
            self.assertEqual(wire.HEADER.unpack(wire.receive(s, 16))[0], wire.SORRY, name)   # this one is told why
            wire.receive(s, 128)
            with self.assertRaises((EOFError, ConnectionError)):
                wire.receive(s, 16)
        s = self.hello(where)
        ask(s, wire.PART, 1, 0, 2, good)
        self.assertEqual(wire.HEADER.unpack(wire.receive(s, 16)), (wire.THINGS, 0, 1, 0, 2))
        wire.send(s, wire.BYE)

    def test_a_new_call_after_a_pulled_cable(self):
        """The old connection is silent and nobody has closed it. Whoever calls again must not wait for an hour."""
        from latarnik import part_chain
        from latarnik.part_chain import There
        where, said = self.serve(self.chain(27)[0], seconds=6)
        with mock.patch.object(part_chain, "SILENT", 1):
            old = There(where, self.blocks)
            old.run(1, self.text[:5], 0, {})
            started = time.time()
            new = There(where, self.blocks)
            self.assertLess(time.time() - started, 4)
            self.assertEqual(new.run(1, self.text[:5], 0, {})["rows"].shape, (5, 256))
            self.assertTrue(any("a newer call" in x for x in said))
            with self.assertRaises(EOFError):
                old.run(1, self.text[5:6], 5, {})
        time.sleep(1.5)   # silence alone ends nothing
        new.run(1, self.text[5:6], 5, {})
        for p in (old, new):
            p.close()

    def test_a_busy_visit_ends_on_time(self):
        from latarnik.part_chain import There
        where, said = self.serve(self.chain(27)[0], seconds=2)
        far, started, n = There(where, self.blocks), time.time(), 0
        self.addCleanup(far.close)
        with self.assertRaisesRegex(EOFError, "went away"):
            while time.time() - started < 6:   # never quiet for half a second
                far.run(1, self.text[n:n + 1], n, {})
                n += 1
                time.sleep(0.02)
        self.assertLess(time.time() - started, 4)
        for _ in range(100):
            if any("out of time" in x for x in said):
                break
            time.sleep(0.02)
        self.assertTrue(any("out of time" in x for x in said))

    def test_a_part_that_never_greets(self):
        from latarnik import part_chain
        with socket.socket() as door:
            door.bind(("127.0.0.1", 0))
            door.listen()
            with mock.patch.object(part_chain, "GREETING", .5), self.assertRaisesRegex(RuntimeError, "Ctrl\\+C and start it again"):
                part_chain.There(door.getsockname(), self.blocks)

    def test_an_answer_that_never_comes(self):
        from latarnik.part_chain import There
        first = self.chain(27)[0]
        want, run, go = first.run(self.text[:5], 0), first.run, threading.Event()

        def stuck(*x):
            go.wait(10)
            return run(*x)
        first.run = stuck
        where, _ = self.serve(first)
        far = There(where, self.blocks, patience=1)
        with self.assertRaisesRegex(EOFError, "no answer from .* for 1 s"):
            far.run(1, self.text[5:10], 0, {})
        go.set()
        far.patience = 10
        self.same(far.run(2, self.text[:5], 0, {})["rows"], want["rows"])   # the old answer comes first, and nobody takes it for the new one
        self.assertEqual(far.useless, 1)
        far.close()

    def test_another_program_or_library(self):
        from latarnik import __version__, doors
        from latarnik.part_chain import There, describe
        first = self.chain(27)[0]
        right = describe(first)
        self.assertLess(len(right), wire.HELLO_BYTES)
        for about, why in ((right.replace(__version__, "0.2.0"), "runs latarnik 0.2.0.*\n.*again"), (right.replace("ggml 1.4.0", "ggml 1.2.0"), "another llama.cpp"),
                           ("latarnik 0.2.0|x|0|27|40", "runs latarnik 0.2.0"), (right.replace("|27|", "|x|"), "something strange")):
            where, _ = self.serve(first, seconds=1, about=about)
            with self.assertRaisesRegex(RuntimeError, why):
                There(where, self.blocks, build=self.library.name)
            time.sleep(1.2)   # one model cannot serve at two doors
        where, _ = self.serve(first, seconds=1, about=right[:-8] + "00000000")   # a forgotten copy, but not another version: only a word about it
        with contextlib.redirect_stderr(io.StringIO()) as said:
            There(where, self.blocks, build=self.library.name).close()
        self.assertIn("not the same files", said.getvalue())
        self.assertTrue(doors.same_build("ggml 1.4.0 2836c22", doors.BUILD))
        self.assertFalse(doors.same_build("ggml 1.4.0 2836c23f3", doors.BUILD))
        with mock.patch.object(self.library, "name", "ggml 1.5.0 123456789"), self.assertRaisesRegex(RuntimeError, "b13880 only"):
            self.load(0, 27)

    def test_the_door_is_tried_before_loading(self):
        from latarnik.stage import try_door
        with self.assertRaisesRegex(RuntimeError, "not an address of this machine"):
            try_door(("192.0.2.77", 45100))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            with self.assertRaisesRegex(RuntimeError, "is taken"):
                try_door(s.getsockname(), patience=.3)
            threading.Timer(.5, s.close).start()   # the last program is just going away
            try_door(s.getsockname())

    def test_a_dead_cable_is_noticed(self):
        with socket.socket() as s:
            wire.tune(s)
            if hasattr(socket, "TCP_KEEPIDLE"):
                self.assertEqual([s.getsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_KEEP" + x)) for x in ("IDLE", "INTVL", "CNT")], [10, 5, 6])

    def test_only_one_address_may_come_in(self):
        where, said = self.serve(self.chain(27)[1], allow="192.0.2.7", seconds=1)
        with self.assertRaises((EOFError, ConnectionError)):
            wire.receive(self.call(where), 16)
        time.sleep(0.2)
        self.assertTrue(any("refused 127.0.0.1" in x for x in said))

    def test_the_wrong_neighbour(self):
        from latarnik.part_chain import There
        where, _ = self.serve(self.chain(27)[0])
        with mock.patch.object(self.blocks, "source", b"another"), self.assertRaisesRegex(RuntimeError, "holds blocks 0 to 26 of model"):
            There(where, self.blocks)
        good = There(where, self.blocks, patience=5)
        self.assertEqual((good.part.first, good.part.end, good.batch, good.context), (0, 27, 31, 512))
        with self.assertRaisesRegex(RuntimeError, "could not do it: a word with a number"):
            good.run(1, [999], 0, {})
        for _ in range(2):   # whoever asks again hears it at once too
            with self.assertRaisesRegex(EOFError, "went away"):
                good.run(1, [5], 0, {})
        good.close()


class TestHook(unittest.TestCase):
    """The guess of `write`, without a model: in what order things happen, and what is never sent."""
    TRUTH = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    def chain(self, late=None):
        from latarnik.part_chain import PartChain, There
        seen, truth, test = [], self.TRUTH, self

        class Far(There):
            def __init__(self):
                self.part, self.name, self.batch, self.context, self.cost, self.words_back, self.useless = Part([], 0, 20, 40, "", None), "far", 2, 512, None, 1, 0
                self.free = self.arrived = 0.0
                self.mark = 0

            def post(self, epoch, words, position, came):
                seen.append(("sent", epoch, position, words))

            def collect(self, epoch, position, count):
                return {}

        class Last:
            part, name, batch, context, cost, mark = Part([], 20, 40, 40, "", None), "last", 2, 512, None, 0

            def run(self, epoch, words, at, things):
                test.assertEqual(words, truth[at:at + len(words)])   # never a guess
                seen.append(("computed", at))
                if late:
                    late(at)
                return {"scores": np.eye(20, dtype=np.float32)[truth[at + len(words)]][None], "rows": np.array(words)[:, None]}
        return PartChain([Far(), Last()]), seen

    def write(self, guess, count=5, late=None, **more):
        from latarnik.part_chain import write
        chain, seen = self.chain(late)

        def asked(words, rows):
            seen.append(("asked", words[-1], rows["rows"][:, 0].tolist()))
            return guess(words)
        words, info = write(chain, self.TRUTH[:3], count, guess=asked, **more)
        self.assertEqual(words, self.TRUTH[3:3 + count])
        return seen, [info[x] for x in ("guessed", "right", "wrong")]

    def test_the_order(self):
        reading = [("sent", 1, 0, [5, 6]), ("sent", 1, 2, [7]), ("computed", 0), ("computed", 2)]
        seen, counts = self.write(lambda words: words[-1] + 1)
        self.assertEqual(seen, reading + [("sent", 1, 3, [8]), ("asked", 8, [5, 6, 7]), ("sent", 1, 4, [9]), ("computed", 3), ("asked", 9, [8]), ("sent", 1, 5, [10]), ("computed", 4),
                                          ("asked", 10, [9]), ("sent", 1, 6, [11]), ("computed", 5), ("computed", 6)])
        self.assertEqual(counts, [3, 3, 0])
        seen, counts = self.write(lambda words: 0)
        self.assertEqual(seen, reading + [("sent", 1, 3, [8]), ("asked", 8, [5, 6, 7]), ("sent", 1, 4, [0]), ("computed", 3), ("sent", 2, 4, [9]), ("asked", 9, [8]), ("sent", 2, 5, [0]), ("computed", 4),
                                          ("sent", 3, 5, [10]), ("asked", 10, [9]), ("sent", 3, 6, [0]), ("computed", 5), ("sent", 4, 6, [11]), ("computed", 6)])
        self.assertEqual(counts, [3, 0, 3])

    def test_what_is_no_guess(self):
        for guess in (lambda words: None, lambda words: 20, lambda words: -1, lambda words: 3):
            self.assertEqual(self.write(guess, ends=lambda word: word == 3)[1], [0, 0, 0])
        seen, counts = self.write(lambda words: words[-1] + 1, count=3, ends=lambda word: word == 10)   # 10 is never sent, as a guess or as the truth
        self.assertEqual(([x[3] for x in seen if x[0] == "sent"], counts), ([[5, 6], [7], [8], [9]], [1, 1, 0]))

    def test_an_answer_that_comes_later(self):
        from concurrent.futures import Future
        open_ = []

        def ask(words):
            open_.append((Future(), words[-1] + 1))
            return open_[-1][0]

        def while_computing(at):   # in another thread, as it is with an answer from another machine
            if at > 2:
                helper = threading.Thread(target=lambda: [future.set_result(word) for future, word in open_[-1:] if not future.done()])
                helper.start()
                helper.join()
        seen, counts = self.write(ask, late=while_computing)
        self.assertEqual(counts, [3, 3, 0])
        self.assertEqual([x for x in seen if x[0] != "asked"][4:8], [("sent", 1, 3, [8]), ("computed", 3), ("sent", 1, 4, [9]), ("computed", 4)])

        def too_late(words):   # the answer to the last question, when the next one is asked: by then the truth is known
            old = open_[-1:]
            future = ask(words)
            for f, word in old:
                f.done() or f.set_result(word)
            return future
        seen, counts = self.write(too_late)
        self.assertEqual((counts, [x[3] for x in seen if x[0] == "sent"]), ([0, 0, 0], [[5, 6], [7], [8], [9], [10], [11]]))
        open_[-1][0].set_result(5)   # after the text: nothing happens
        for end in (lambda f: f.set_exception(OSError("the guesser went away")), lambda f: f.cancel()):   # the text goes on without it
            def fails(words):
                end(ask(words))
                return open_[-1][0]
            self.assertEqual(self.write(fails)[1], [0, 0, 0])

    def test_an_answer_that_comes_too_late(self):
        """The truth is known, and then the answer to the old question comes. If it were sent, the last part would compute a guess as if it were true."""
        from concurrent.futures import Future
        from latarnik.part_chain import PartChain, write
        open_, real = [], PartChain.send
        only_true = [[5, 6], [7], [8], [9], [10], [11]]

        def ask(words):
            open_.append(Future())
            return open_[-1]

        def last_word(at):   # nobody asks again after this one
            if at == 6:
                open_[-1].set_result(0)
        seen, counts = self.write(ask, late=last_word)
        self.assertEqual((counts, [x[3] for x in seen if x[0] == "sent"]), ([0, 0, 0], only_true))

        def then_the_old_answer(chain, words, position):   # between the truth and the next question
            real(chain, words, position)
            if open_ and not open_[-1].done():
                open_[-1].set_result(0)
        open_.clear()
        with mock.patch.object(PartChain, "send", then_the_old_answer):
            seen, counts = self.write(ask)
        self.assertEqual((counts, [x[3] for x in seen if x[0] == "sent"]), ([0, 0, 0], only_true))

        def pulled(at):
            if at == 4:
                raise EOFError("the cable")
        chain, seen = self.chain(pulled)
        with self.assertRaisesRegex(EOFError, "the cable"):
            write(chain, self.TRUTH[:3], 5, guess=lambda words, rows: ask(words))
        open_[-1].set_result(0)   # the text is broken off: the first part must not get a word of it any more
        self.assertEqual([x[3] for x in seen if x[0] == "sent"], only_true[:4])

    def test_an_answer_in_the_same_moment_as_the_truth(self):
        """Half-way through sending a guess, the truth is there. It must wait until the guess is really sent."""
        from concurrent.futures import Future
        open_, inside = [], threading.Event()

        def ask(words):
            open_.append((Future(), words[-1] + 1))
            return open_[-1][0]

        def ends(word):   # asked about every guess just before it is sent
            if threading.current_thread() is not threading.main_thread():
                inside.set()
                time.sleep(.05)
            return False

        def while_computing(at):
            if 3 <= at < 6:
                future, word = open_[-1]
                inside.clear()
                threading.Thread(target=future.set_result, args=(word,)).start()
                inside.wait(5)
        seen, counts = self.write(ask, late=while_computing, ends=ends)
        self.assertEqual((counts, [x[1:] for x in seen if x[0] == "sent"]), ([3, 3, 0], [(1, 0, [5, 6]), (1, 2, [7]), (1, 3, [8]), (1, 4, [9]), (1, 5, [10]), (1, 6, [11])]))

    def test_the_time_of_the_first_part(self):
        """What --lines and the cost lines say: how long a batch took, and not how long it waited behind the batches before it."""
        from latarnik.meter import Cost
        from latarnik.part_chain import There, write
        chain, _ = self.chain()
        far, ready, ticks = chain.parts[0], [0.0], itertools.count()
        far.answers, far.patience = queue.SimpleQueue(), 1

        def post(epoch, words, position, came):   # a machine that needs 50 ms for every batch, on paper
            ready[0] = max(ready[0], time.perf_counter()) + .05
            far.answers.put(((epoch, position, len(words)), Cost(50.0, 0, 0, 0, 0), 0, {}, ready[0]))
        far.post, far.collect = post, lambda *what: There.collect(far, *what)
        for guess in (None, lambda words, rows: words[-1] + 1, lambda words, rows: 0):
            with mock.patch.object(time, "perf_counter", lambda: next(ticks) * 1e-6):   # our own clock: a busy machine must not spoil this
                self.assertEqual(write(chain, self.TRUTH[:7], 3, guess=guess)[0], self.TRUTH[7:10])
            times = [total for _, name, total, _ in chain.history if name == "far"]
            self.assertEqual(len(times), 6)
            for took in times:
                self.assertAlmostEqual(took, 50, delta=.01)
        self.assertEqual(far.useless, 1)
        far.answers.put(((9, 0, 1), Cost(50.0, 0, 0, 0, 0), 0, {}, 100.0))
        far.answers.put(((9, 1, 1), Cost(50.0, 0, 0, 0, 0), 0, {}, 100.04))   # the answer before this one was slow to come in: never less than the computing alone
        far.collect(9, 0, 1), far.collect(9, 1, 1)
        self.assertAlmostEqual(far.arrived - far.free, .05)

    def test_copying_and_spoiling(self):
        from latarnik.guess import copying, spoiled
        text, guess, bad = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3, 4], copying(), spoiled(copying(), 2, 10)
        self.assertEqual([guess(text[:n], None) for n in range(1, 12)], [None] * 10 + [5])
        self.assertEqual([bad(text[:n], None) for n in range(1, 12)], [None, 3, None, 5, None, 0, None, 2, None, 4, 5])
        self.assertEqual(bad(text + [5], None), 0)   # copying says 9, the last word that we know is 9


class TestAhead(Running):
    """One guessed word ahead: the words and all scores are those without guesses, to the last bit."""

    def served(self, cut, last=None, **more):
        """Two parts over a real connection. `busy`: what the first one has begun, as positions. `went_back`: the places to which it really went back."""
        from latarnik.meter import Meter
        from latarnik.part_chain import Here, PartChain, There
        more = {**dict(batch=3), **more}
        a, b = self.load(0, cut, **more), self.load(cut, 40, **{**more, **(last or {})})
        for model in (a, b):
            self.addCleanup(model.close)
        a.busy, a.went_back, run, rewind = [], [], a.run, a.rewind

        def noted_run(words, position, came=None):
            a.busy.append(position)
            return run(words, position, came)

        def noted_rewind(position):
            if 0 < position < a.length:
                a.went_back.append(position)
            rewind(position)
        a.run, a.rewind = noted_run, noted_rewind
        far = There(TestChain.serve(self, a, seconds=100, stay=False)[0], self.blocks)
        self.addCleanup(lambda: (far.close(), self.wait_for(lambda: not a.length)))   # when the visit is over, nobody touches the model any more
        return PartChain([far, Here(b, Meter(self.library, b.part.files))]), a, b

    def wait_for(self, what):
        end = time.time() + 5
        while not what():
            self.assertLess(time.time(), end, "waited in vain")
            time.sleep(0)

    def write(self, chain, count, guess=None):
        from latarnik.part_chain import write
        scores = []
        words, info = write(chain, self.text[:50], count, on_scores=scores.append, guess=guess)
        return words, np.stack(scores), info

    def test_the_scores_stay_the_same(self):
        from concurrent.futures import Future
        for cut in (20, 27):
            chain, a, b = self.served(cut)
            words, want, info = self.write(chain, 400)
            self.assertEqual((len(words), info["guessed"], a.went_back), (400, 0, []))
            self.assertGreater(len(set(words)), 50)   # not one word for ever
            dice, run, late = np.random.default_rng(7), b.run, []
            right = lambda so_far, rows: words[len(so_far) - 50]
            wrong = lambda so_far, rows: (right(so_far, rows) + 1 + int(dice.integers(262))) % 264
            half = lambda so_far, rows: (right if dice.random() < .5 else wrong)(so_far, rows)

            def last_moment(so_far, rows):
                late.append((Future(), half(so_far, rows)))
                return late[-1][0]

            def last(*x):
                out = run(*x)
                if late:   # the truth follows at once, and sometimes overtakes this guess before anybody has begun with it
                    future, word = late.pop()
                    future.set_result(word)
                    return out
                # Otherwise the truth comes when the first part has really begun with the guess, and often while it is still computing it
                self.wait_for(lambda: not chain.waiting or a.busy[-1] == chain.waiting[-1][2])
                return out
            b.run = last
            for guess in (right, wrong, half, last_moment):
                a.went_back.clear()
                got, scores, info = self.write(chain, 400, guess)
                self.assertEqual(got, words)
                self.same(scores, want)
                self.assertEqual((info["guessed"], info["right"] + info["wrong"], info["taken_back"]), (398, 398, len(a.went_back)))
                if guess in (wrong, half):   # really gone back, to odd and even places, before and after the window of 256 cells was full
                    self.assertEqual(len(a.went_back), info["wrong"])
                    self.assertGreater(info["wrong"], 100)
                    for odd, after in ((0, False), (1, False), (0, True), (1, True)):
                        self.assertGreater(len([p for p in a.went_back if p % 2 == odd and (p > 256) == after]), 20)
                else:
                    self.assertLessEqual(len(a.went_back), info["wrong"])

    def test_rows_of_a_wrong_guess_would_be_seen(self):
        """The control: if the last part ever got what the first one made of the wrong word, the scores would tell."""
        chain, a, _ = self.served(20)
        words, want, _ = self.write(chain, 30)
        run, first = a.run, {}

        def mixed_up(given, position, came=None):
            out = run(given, position, came)
            return first.setdefault(position, out) if position > 50 else out
        a.run = mixed_up
        _, scores, info = self.write(chain, 30, lambda so_far, rows: (words[len(so_far) - 50] + 1) % 264)
        self.same(scores[:2], want[:2])   # the word after the prompt was no guess
        self.assertGreater(np.abs(scores[2] - want[2]).max(), 0.01)

    def test_rows_of_another_word_are_noticed(self):
        """Suppose that the epoch fails: the answer to a wrong guess arrives in place of the truth, for the right place and with the right size."""
        from latarnik.part_chain import write
        chain, a, b = self.served(20)
        words, want, _ = self.write(chain, 12)
        far = chain.parts[0]

        def careless(epoch, position, count):   # takes whatever comes first
            _, far.cost, far.mark, things, far.arrived = far.answers.get(timeout=10)
            return things
        with mock.patch.object(far, "collect", careless):
            with self.assertRaisesRegex(RuntimeError, "do not have the same words in their memory at position 5[1-9]"):
                def guess(so_far, rows):
                    self.wait_for(lambda: not chain.waiting or a.length == len(so_far))   # the first part is through with the truth
                    return (words[len(so_far) - 50] + 1) % 264
                write(chain, self.text[:50], 12, guess=guess, on_word=lambda word: time.sleep(0.05))
        got, scores, _ = self.write(chain, 12)   # and a new text is clean again
        self.assertEqual(got, words)
        self.same(scores, want)

    def test_the_mark_knows_every_word_and_its_place(self):
        model = self.load(0, 40)
        try:
            seen = []
            for text in ([1, 2, 3, 4], [1, 2, 4, 3], [2, 1, 3, 4], [1, 2, 3], [1, 2, 3, 0, 4], [0, 1, 2, 3, 4]):
                model.run(text, 0)
                seen.append(model.mark)
            self.assertEqual(len(set(seen)), len(seen))
            model.run([1, 2, 3], 0)
            model.run([9], 3)
            model.run([4], 3)   # back, and another word in the same place
            self.assertEqual(model.mark, seen[0])
            model.rewind(0)
            self.assertEqual(model.mark, 0)
        finally:
            model.close()

    def test_a_first_part_that_cannot_go_back(self):
        from latarnik.part_chain import Here, PartChain, write
        chain, a, b = self.served(20, words_back=0)
        words, _, _ = self.write(chain, 10)
        begun = len(a.busy)
        with self.assertRaisesRegex(ValueError, "cannot take back a word.*without --words-back 0"):
            self.write(chain, 10, lambda words, rows: 5)
        self.assertEqual(len(a.busy), begun)   # said before anything was sent
        chain.parts[0].words_back = 1          # and if somebody sent one all the same, the library itself refuses
        with self.assertRaisesRegex(RuntimeError, "could not do it: cannot take back 1 words: 0 of the last batch"):
            self.write(chain, 10, lambda so_far, rows: (words[len(so_far) - 50] + 1) % 264)
        with self.assertRaisesRegex(ValueError, "needs a first part on another machine"):
            write(PartChain([Here(self.load(0, 40), None)]), [5], 3, guess=lambda words, rows: 5)

    def test_only_the_first_part_must_be_able_to_go_back(self):
        chain, a, b = self.served(20, last=dict(words_back=0, batch=2))
        words, want, _ = self.write(chain, 20)
        got, scores, info = self.write(chain, 20, lambda so_far, rows: (words[len(so_far) - 50] + 1) % 264)
        self.assertEqual((got, b.words_back, info["wrong"], info["taken_back"] > 0), (words, 0, 18, True))
        self.same(scores, want)

    def test_words_back_with_small_batches(self):
        for more, back in ((dict(batch=1), 1), (dict(batch=2), 1), (dict(batch=3), 1), (dict(batch=5), 3), (dict(batch=31), 4), (dict(batch=2, words_back=4), 4), (dict(batch=2, words_back=0), 0)):
            model = self.load(0, 40, **more)
            try:
                self.assertEqual(model.words_back, back)
                n, text = model.batch, self.text
                for at in range(0, 12, n):
                    model.run(text[at:at + n], at)
                place = 12 if 12 % n == 0 else -(-12 // n) * n
                want = model.run([text[place]], place)["scores"]
                if back:
                    model.run([7], place)
                    self.same(model.run([text[place]], place)["scores"], want)
                    with self.assertRaisesRegex(RuntimeError, f"cannot take back 2 words: 1 of the last batch.* allows {back}"):
                        model.run([7], place - 1)
                else:
                    with self.assertRaisesRegex(RuntimeError, "cannot take back 1 words: 0 of the last batch"):
                        model.run([7], place)
            finally:
                model.close()
        with self.assertRaisesRegex(ValueError, "0 to 29 are possible"):
            self.load(0, 40, words_back=30)

    def test_after_half_a_batch_only_a_new_text_can_follow(self):
        before, model, _ = self.chain(14, 20)
        text = [(self.text[:21], 0), ([self.text[21]], 21), ([self.text[22]], 22)]
        came = [before.run(*x) for x in text]
        want = [model.run(*x, y) for x, y in zip(text, came)]
        stop = mock.patch.object(model, "_writes", {**model._writes, b"hc_init": lambda came, seen: 1 // 0})   # before the first block has computed anything

        def again():
            model.run(*text[0], came[0])
            with stop, self.assertRaises(ZeroDivisionError):
                model.run(*text[1], came[1])
        again()
        for words, place in (text[1], text[2]):
            with self.assertRaisesRegex(RuntimeError, "stopped half-way.*from position 0"):
                model.run(words, place, came[1])
        again()
        model.broken = False   # llama.cpp itself goes back as if nothing had happened, and what comes out is wrong
        self.assertGreater(np.abs(model.run(*text[1], came[1])["rows"] - want[1]["rows"]).max(), 0.01)
        for x, y, good in zip(text, came, want):
            self.same(model.run(*x, y)["rows"], good["rows"])
        with self.assertRaisesRegex(ValueError, "does not know"):   # refused before anything was computed: nothing is broken
            model.run([999], 22, came[2])
        self.same(model.run(*text[2], came[2])["rows"], want[2]["rows"])

    def test_the_prompt_is_read_by_both_at_the_same_time(self):
        from latarnik.part_chain import Here, PartChain
        chain, a, b = self.served(20, batch=5)
        text, run, ready, scores, right = self.text[:98], b.run, [], [], []
        alone = PartChain([Here(self.load(0, 40, batch=5), mock.Mock())])
        self.addCleanup(alone.close)
        want = alone.read(text, right.append)

        def last(*x):   # never finish before the first part has begun with all that is on the way
            self.wait_for(lambda: not chain.waiting or a.busy[-1] == chain.waiting[-1][2])
            ready.append(len(chain.waiting))
            return run(*x)
        b.run = last
        self.same(np.stack([chain.read(text, scores.append), *scores]), np.stack([want, *right]))
        self.assertEqual((a.busy, ready), (list(range(0, 98, 5)), [3] * 17 + [2, 1, 0]))
        chain.run([text[0]], 98)   # and the text goes on as usual
        b.run, spoiled = run, text[:22] + [999] + text[23:]
        with self.assertRaisesRegex(RuntimeError, "could not do it: a word with a number"):   # the reason arrives, although more was on the way
            chain.read(spoiled)


class TestReference(Running):
    def test_right_and_wrong_parts(self):
        from latarnik.meter import Meter
        from latarnik.part_chain import Here, PartChain, write
        from latarnik.reference import best, both, feed, judge, one_by_one
        here = lambda model: Here(model, Meter(self.library, model.part.files))
        whole, top = PartChain([here(self.load(0, 40))]), []
        words, _ = write(whole, self.text[:40], 48, on_scores=lambda x: top.append(best(x)))
        reference = json.loads(json.dumps(dict(prompt=self.text[:40], words=words, top=top)))
        self.assertEqual([t[0][0] for t in top], words)
        said = []
        self.assertEqual(judge(reference, *both(whole, feed(reference, 31)), say=lambda *x: said.append(" ".join(x)))[0], False)   # no cut, so the control proves nothing
        self.assertIn("proves nothing", said[-1])
        whole.close()
        for cuts in ((20,), (24, 27)):
            at = [0, *cuts, 40]
            chain = PartChain([here(m) for m in self.chain(*cuts)])
            right, rows = judge(reference, *both(chain, feed(reference, 31)), **QUIET)
            self.assertTrue(right)
            self.assertLess(max(r["good"]["difference"] for r in rows), 1e-9)
            again = one_by_one([lambda a=a, b=b: here(self.load(a, b)) for a, b in zip(at, at[1:])], feed(reference, 31))
            self.assertEqual(judge(reference, *again, **QUIET)[1], rows)
        doors = self.blocks.doors(0, 27)   # a real mistake must not pass, even if nearly all words stay the same
        wrong = PartChain([here(self.load(0, 27, doors._replace(gives={**doors.gives, "mix": ("hc_pre-26", 1)}))), here(self.chain(27)[1])])
        self.assertFalse(judge(reference, *both(wrong, feed(reference, 31)), **QUIET)[0])
        wrong.parts[0].close()

    def test_a_fault_that_begins_late(self):
        from latarnik.meter import Meter
        from latarnik.part_chain import Here, PartChain, without_mix, write
        from latarnik.reference import best, both, feed, judge
        here = lambda model: Here(model, Meter(self.library, model.part.files))
        whole, top = PartChain([here(self.load(0, 40))]), []
        words, _ = write(whole, self.text[:40], 64, on_scores=lambda x: top.append(best(x)))
        whole.close()
        reference = dict(prompt=self.text[:40], words=words, top=top)
        chain = PartChain([here(m) for m in self.chain(27)])
        good, bad = both(chain, feed(reference, 31))
        self.assertTrue(judge(reference, good, bad, **QUIET)[0] and judge(reference, good, bad, exact=True, **QUIET)[0])
        for start in (75, 85, 95):
            late = []
            for words, at in feed(reference, 31):
                chain.change = without_mix if at >= start else None
                late.append(chain.run(words, at))
            self.assertFalse(judge(reference, late, bad, **QUIET)[0], start)
        said = []
        late = good[:-1] + [good[-1] + np.arange(264, dtype=np.float32) * 1e-6]   # one place, a millionth
        self.assertTrue(judge(reference, late, bad, **QUIET)[0])
        self.assertFalse(judge(reference, late, bad, exact=True, say=said.append)[0])
        self.assertIn("the first difference is at place 63 of 64", said)

    def test_a_reference_from_a_server(self):
        """The server leaves out the scores of a word that ends in the middle of a character."""
        from latarnik import reference
        place = lambda word: dict(id=word, logprob=-1.0, top_logprobs=[dict(id=word, logprob=-1.0), dict(id=word + 1, logprob=-2.0)])
        for words, scored, n in (([5, 6, 7], [5, 6, 7], 3), (list(range(20)), [*range(12), *range(13, 20)], 12), ([*range(9), 50, 50, 50, 60], [*range(9), 50, 50, 60], 9),
                                 (list(range(12)), list(range(11)), 11)):
            answers = [dict(tokens=[1, 2]), dict(tokens=words, completion_probabilities=[place(x) for x in scored], content="")]
            opener = mock.Mock(open=lambda request, timeout: contextlib.closing(io.BytesIO(json.dumps(answers.pop(0)).encode())))
            with mock.patch.object(reference.urllib.request, "build_opener", return_value=opener):
                got = reference.from_server("http://127.0.0.1:1", "x", len(words))
            self.assertEqual((got["words"], [t[0][0] for t in got["top"]]), (words[:n], words[:n]))


class TestProgram(Running):
    def program(self, *a, start=False):
        command = [sys.executable, "-m", "latarnik", *map(str, a)]
        more = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if start:
            return subprocess.Popen(command, **more)
        p = subprocess.run(command, timeout=60, **more)
        return p.returncode, p.stdout

    def test_the_whole_way(self):
        machine = ("--engine", ENGINE, "--processor", "--context", "512", "--engram", self.engram)
        b = self.path("p")
        code, text = self.program("blocks", self.path("toy-00001-of-00006.gguf"), "--out", b)
        self.assertEqual(code, 0, text)
        code, text = self.program("check", b)
        self.assertEqual(code, 0, text)
        self.assertIn("of 40; 0 bad files", text)
        code, text = self.program("blocks", self.path("toy-00001-of-00006.gguf"), "--sums", self.path("sums.json"), "--blocks", "3-39")
        self.assertEqual(code, 0, text)
        code, text = self.program("check", b, "--quick", "--against", self.path("sums.json"))
        self.assertEqual((code, text.count("does not know it"), text.count("good")), (1, 4, 39), text)   # the table of words and three blocks are not in it
        code, text = self.program("part", b, "0-39", "--engram", self.engram)
        self.assertEqual(code, 0, text)
        self.assertIn('--shard "', text)
        ref = self.path("a new folder", "ref.json")
        code, text = self.program("reference", b, *machine, "--prompt", "Three machines on one desk.", "--words", "20", "--out", ref)
        self.assertEqual(code, 0, text)
        code, text = self.program("compare", b, "--here", "0-26", "27-39", "--one-by-one", "--exact", *machine, "--reference", ref)
        self.assertEqual(code, 0, text)
        self.assertIn("RIGHT", text)
        with socket.socket() as s:   # a free port
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        far = self.program("hold", b, "0-26", *machine, "--listen", f"127.0.0.1:{port}", "--allow", "127.0.0.1", "--hours", "0.02", "--log", self.path("log.txt"), start=True)
        try:
            lines = []
            while not lines or "ready on" not in lines[-1]:
                lines.append(far.stdout.readline())
                self.assertTrue(lines[-1], "".join(lines))
            code, text = self.program("hold", b, "0-26", *machine, "--listen", f"127.0.0.1:{port}", "--allow", "127.0.0.1", "--hours", "0.02", "--log", self.path("log2.txt"))
            self.assertEqual((code, "still run in another window" in text), (1, True), text)
            self.assertFalse(os.path.exists(self.path("log2.txt")))   # nothing was loaded for it
            code, text = self.program("compare", b, "--far", f"127.0.0.1:{port}", "--here", "27-39", *machine, "--reference", ref, "--lines", self.path("l.csv"), "--out", self.path("c.json"))
            self.assertEqual(code, 0, text)
            self.assertIn("same best word at 20 of 20 places; difference of the 10 best scores: middle 0, worst tenth from 0, largest 0", text)
            self.assertIn(f"127.0.0.1:{port}", text)
            for name, more in (("t.json", ()), ("ahead.json", ("--ahead", "1", "--wrong-every", "2"))):
                code, text = self.program("write", b, "--far", f"127.0.0.1:{port}", "--here", "27-39", *machine, "--prompt", "Hello", "Again", "--words", "25", "--out", self.path(name), *more)
                self.assertEqual(code, 0, text)
            self.assertRegex(text, r"guessed \d+, right \d+, wrong \d+, of these computed and taken back \d+")
            code, text = self.program("write", b, "--here", "0-39", *machine, "--prompt", "Hello", "--ahead", "1")
            self.assertEqual(code, 1, text)
            self.assertIn("needs a first part on another machine", text)
            code, text = self.program("write", b, "--far", f"127.0.0.1:{port}", "--here", "24-39", *machine, "--prompt", "Hello")
            self.assertEqual(code, 1, text)
            self.assertIn("block 27 should come next", text)
        finally:
            far.kill()
            far.wait()
            far.stdout.close()
        with open(self.path("t.json")) as f, open(self.path("ahead.json")) as g:
            plain, ahead = json.load(f), json.load(g)
        self.assertEqual([(len(t["tokens"]), t["guessed"], t["settings"]["ahead"], t["text"]) for t in plain], [(25, 0, "0", "Hello"), (25, 0, "0", "Again")])
        from latarnik.part_chain import Here, PartChain, write
        alone = PartChain([Here(self.load(0, 40), mock.Mock())])
        self.addCleanup(alone.close)
        for t in plain:   # every score of a word counts: this is what decides on the real machines
            sums = []
            write(alone, t["prompt"], 25, on_scores=lambda x: sums.append(hashlib.sha256(x.tobytes()).hexdigest()[:16]))
            self.assertEqual((t["checksums"], len(set(sums))), (sums, 25))
        self.assertEqual([(t["tokens"], t["checksums"]) for t in ahead], [(t["tokens"], t["checksums"]) for t in plain])
        self.assertTrue(all(t["wrong"] >= 10 and t["taken_back"] > 0 for t in ahead), ahead)
        with open(self.path("log.txt"), encoding="utf-8") as f:
            self.assertIn("llama_context", f.read())


if __name__ == "__main__":
    unittest.main()
