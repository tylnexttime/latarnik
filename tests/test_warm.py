"""The warm-up reads every expert that stays in RAM, and nothing else."""
import ctypes as C
import io
import mmap
import os
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from latarnik import warm


class TestWarm(unittest.TestCase):
    def model(self, *tensors):
        return types.SimpleNamespace(files=[(None, 1000, 0)], tensors=[(name, (), 0, offset, size) for name, offset, size in tensors])

    def test_it_finds_the_experts_of_the_first_blocks_and_joins_neighbours(self):
        m = self.model(("token_embd.weight", 0, 500), ("blk.0.ffn_up_exps.weight", 512, 100), ("blk.0.ffn_down_exps.weight", 640, 100), ("blk.0.attn_q.weight", 50_000, 9),
                       ("blk.1.ffn_gate_up_exps.weight", 90_000, 7), ("blk.2.ffn_up_exps.weight", 200_000, 7), ("blk.0.ffn_gate_inp.weight", 300_000, 5))
        self.assertEqual(warm.places(m, 2), [(1512, 228), (91_000, 7)])
        self.assertEqual(warm.places(m, 0), [])

    def test_in_a_real_file(self):
        """The places must be where the cutter finds the same tensors."""
        import toy_qwen4exp as toy
        from latarnik.gguf import Gguf
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "toy.gguf")
            toy.write(path, 8)
            g = Gguf(path)
            try:
                wanted = sorted((offset, size) for name, _, _, offset, size in g.tensors if name.startswith("blk.3.ffn_") and "exps" in name)
                self.assertTrue(wanted)
                with open(path, "rb") as f:
                    data = f.read()
                for offset, size in wanted:
                    there = g.at(offset).read(size)
                    self.assertTrue(any(start <= data.find(there) and data.find(there) + size <= start + length for start, length in warm.places(g, 4)))
                self.assertLess(sum(size for _, size in warm.places(g, 4)), sum(t[4] for t in g.tensors))
            finally:
                g.close()

    def read(self, parts, free, piece=1000, cold=(1, 0)):
        """cold: what the look before and the look after find. A file just written is in RAM already."""
        said, old = [], warm.PIECE
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x")
            with open(path, "wb") as f:
                f.write(bytes(50_000))
            warm.PIECE = piece
            try:
                with mock.patch.object(warm, "cold", side_effect=cold):
                    return warm.warm(path, parts, free, said.append), said
            finally:
                warm.PIECE = old

    def test_it_reads_and_says_so(self):
        took, said = self.read([(10, 4001), (20_000, 1), (30_000, 20_000)], 10_000)
        self.assertGreaterEqual(took, 0)
        self.assertEqual(len(said), 2)
        self.assertIn("100% of the experts are in RAM now", said[1])

    def test_what_llama_cpp_has_read_already_needs_no_room(self):
        """With an expert cache it reads and pins them while loading. 0.2.0 wanted the same gigabytes again, and refused."""
        took, said = self.read([(0, 50_000)], 1, cold=(0.01,))
        self.assertIsNone(took)
        self.assertEqual(said, ["the 0.0 GB of experts are in RAM already"])
        self.assertIsNotNone(self.read([(0, 50_000)], 10_000, cold=(0.05, 0))[0])   # one in twenty is not "already"

    def test_only_what_is_missing_needs_room(self):
        """llama.cpp pins from the front of the file, until it reaches its own limit. Here the first 20,000 of 40,000 bytes are in RAM, and
        the room must go to the others. Without an expert cache nothing is pinned, and what is in RAM is part of the free RAM, too."""
        parts, everything = [(0, 30_000), (40_000, 10_000)], {*range(30_000), *range(40_000, 50_000)}
        back = {*range(20_000, 30_000), *range(40_000, 50_000)}
        for pinned, free, wanted in ((True, 900, None), (True, 5000, {*range(20_000, 25_000)}), (True, 15_500, back - {*range(45_500, 50_000)}), (True, 20_000, everything),
                                     (False, 20_900, None), (False, 25_000, {*range(20_000, 25_000)}), (False, 39_999, back - {49_999}), (False, 40_000, everything)):
            seen, said = set(), []

            class Seen(io.FileIO):
                def readinto(self, into):
                    at, n = self.tell(), super().readinto(into)
                    seen.update(range(at, at + n))
                    return n
            with self.subTest(pinned=pinned, free=free), tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "x")
                with open(path, "wb") as f:
                    f.write(bytes(50_000))
                with mock.patch.object(warm, "PIECE", 1000), mock.patch.object(warm, "open", lambda path, *a, **k: Seen(path), create=True), \
                        mock.patch.object(warm, "slow", lambda f, start, size: start >= 20_000), mock.patch.object(warm, "cold", side_effect=(0.5, 0.3)) as look:
                    took = warm.warm(path, parts, warm.SPARE + free / 2**20, said.append, pinned)
                self.assertEqual(seen, wanted or set())
                self.assertEqual(took is None, wanted is None)
                self.assertEqual("there is room for about" in said[0], wanted != everything)
                if wanted:
                    self.assertEqual([c.args[1] for c in look.call_args_list], [parts, parts])
                    self.assertIn("70% of the experts are in RAM now", said[1])

    def test_the_first_bytes(self):
        parts = [(10, 100), (500, 50)]
        self.assertEqual([warm.first(parts, n) for n in (0, 30, 100, 120, 999)], [[], [(10, 30)], [(10, 100)], [(10, 100), (500, 20)], parts])

    def test_the_look(self):
        """Slow answers come from the disk. And it must not look at the same places twice: it would find what it has just read itself."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x")
            with open(path, "wb") as f:
                f.write(bytes(1 << 20))
            # microseconds for the first time and for the second: SSD, RAM, both on a weak core, and a network drive without a cache
            ssd, ram, weak_ssd, weak_ram, far = (58, 2), (25, 2), (115, 6), (50, 6), (500, 500)
            for looks, wanted in (((ssd,), 1), ((ram,), 0), ((ram, ram, ram, ssd), 0.25), ((weak_ssd,), 1), ((weak_ram,), 0), ((far,), 1)):
                ticks = iter(t for i in range(warm.LOOKS) for took in looks[i % len(looks)] for t in (0, took * 1e-6))
                with mock.patch("latarnik.warm.time.perf_counter", side_effect=lambda ticks=ticks: next(ticks)):
                    self.assertEqual(warm.cold(path, [(0, 1 << 20)]), wanted)
            places = []
            for _ in range(2):
                f = mock.MagicMock()
                f.__enter__.return_value = f
                with mock.patch.object(warm, "open", return_value=f, create=True):
                    warm.cold(path, [(5000, 10_000), (1 << 30, 1 << 30)])
                places.append([c.args[0] for c in f.seek.call_args_list])
            self.assertNotEqual(*places)
            self.assertTrue(all(5000 <= at <= 15_000 or 1 << 30 <= at <= (2 << 30) - 4096 for at in sum(places, [])))
            self.assertGreater(len({at >> 20 for at in places[0]}), 100)   # 200 looks, and nearly all in the large part

    def test_it_leaves_it_out_when_the_ram_is_too_small(self):
        for free in (0, 1000, warm.SPARE - 1):
            took, said = self.read([(0, 50_000)], free)
            self.assertIsNone(took)
            self.assertIn("not warming up", said[0])
            self.assertIn("there is room for about 0.0 GB more, because 2.1 GB must stay free", said[0])

    def test_nothing_to_do(self):
        self.assertEqual(self.read([], 10_000), (None, []))

    def test_a_file_that_ends_too_early(self):
        with self.assertRaisesRegex(OSError, "ends too early"):
            self.read([(0, 60_000)], 10_000)

    def test_ctrl_c_does_not_wait_for_a_slow_disk(self):
        """join() cannot be interrupted on Windows, so 20 GB once had to be read to the end first."""
        never, readers = threading.Event(), []

        def slow(*a, **k):
            readers.append(threading.current_thread())
            never.wait(20)
            raise OSError("the disk is gone")
        self.addCleanup(never.set)
        began = time.perf_counter()
        with mock.patch.object(warm, "cold", return_value=1), mock.patch.object(warm, "open", slow, create=True), mock.patch("latarnik.warm.time.sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            warm.warm("x", [(0, 10)], 10_000, lambda text: None)
        self.assertLess(time.perf_counter() - began, 5)
        self.assertTrue(all(r.daemon for r in readers))   # or the program says "stopped" and stays

    @unittest.skipUnless(os.name == "nt", "only Windows counts a file that is mapped as used RAM")
    def test_what_is_still_mapped_is_given_back(self):
        def resident():
            class Counters(C.Structure):
                _fields_ = [("size", C.c_ulong), ("faults", C.c_ulong)] + [(n, C.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")]
            counters = Counters(size=C.sizeof(Counters))
            ask = C.WinDLL("psapi").GetProcessMemoryInfo
            ask.argtypes = (C.c_void_p, C.POINTER(Counters), C.c_ulong)
            self.assertTrue(ask(C.c_void_p(-1), C.byref(counters), counters.size))
            return counters.now >> 20
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x")
            with open(path, "wb") as f:
                f.write(b"abcd" * (16 << 20))
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                self.assertEqual(sum(m[i] for i in range(0, len(m), 4096)), 97 * 16384)
                before = resident()
                warm.let_go()
                self.assertLess(resident(), before - 50)
                self.assertEqual(m[-4:], b"abcd")   # and it comes back by itself


if __name__ == "__main__":
    unittest.main()
