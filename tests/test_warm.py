"""The warm-up reads every expert that stays in RAM, and nothing else."""
import ctypes as C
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

    def read(self, parts, free, piece=1000):
        said, old = [], warm.PIECE
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x")
            with open(path, "wb") as f:
                f.write(bytes(50_000))
            warm.PIECE = piece
            try:
                return warm.warm(path, parts, free, said.append), said
            finally:
                warm.PIECE = old

    def test_it_reads_and_says_so(self):
        took, said = self.read([(10, 4001), (20_000, 1), (30_000, 20_000)], 10_000)
        self.assertGreaterEqual(took, 0)
        self.assertEqual(len(said), 2)

    def test_it_leaves_it_out_when_the_ram_is_too_small(self):
        took, said = self.read([(0, 50_000)], warm.SPARE - 1)
        self.assertIsNone(took)
        self.assertIn("not warming up", said[0])
        self.assertIn("2.1 GB must stay free, but only 2.1 GB are free", said[0])   # or the sentence contradicts itself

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
        with mock.patch.object(warm, "open", slow, create=True), mock.patch("latarnik.warm.time.sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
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
