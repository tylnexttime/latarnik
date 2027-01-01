"""Cut a tiny made-up model file and look at every byte of it."""
import math
import os
import random
import struct
import tempfile
import unittest
from unittest import mock

from latarnik import __main__ as program
from latarnik.gguf import Gguf, _encode, _head, can_cut, check_stage, cut, pattern, same_words, sizes, stage_bytes, stage_size


def write(path, blocks=5, arch="llama", words=(b"a", b"b", b"c"), extra=()):
    meta = [("general.architecture", 8, arch.encode()), (f"{arch}.block_count", 4, blocks), (f"{arch}.attention.head_count_kv", 9, (5, list(range(blocks)))),
            ("tokenizer.ggml.tokens", 9, (8, list(words))), *extra]
    names = ["token_embd.weight"] + [f"blk.{i}.x.weight" for i in range(blocks)] + ["output.weight"]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(names), len(meta)))
        for key, kind, value in meta:
            f.write(_encode(8, key.encode()) + struct.pack("<I", kind) + _encode(kind, value))
        for i, name in enumerate(names):
            f.write(_encode(8, name.encode()) + struct.pack("<IQIQ", 1, 10 + i, 0, i * 64))
        f.write(b"\0" * (-f.tell() % 32))
        for i in range(len(names)):
            f.write((bytes([i + 1]) * (40 + 4 * i)).ljust(64, b"\0"))


def write_rows(path, blocks=6, arch="llama", extra=(), expert=False):
    """A model with tables: blocks of two kinds, rows of 110 bytes (no multiple of 32) that are all different, and padding."""
    meta = [("general.architecture", 8, arch.encode()), (f"{arch}.block_count", 4, blocks), (f"{arch}.embedding_length", 4, 256),
            (f"{arch}.attention.head_count", 4, 8), (f"{arch}.attention.head_count_kv", 4, 2), ("tokenizer.ggml.tokens", 9, (8, [b"a", b"b"])), *extra]
    tensors = [("token_embd.weight", (256, 64), 11)]
    for i in range(blocks):
        tensors += [(f"blk.{i}.attn_norm.weight", (256,), 0), (f"blk.{i}.attn_q.weight", (256, 33 if i % 2 else 50), 11),
                    (f"blk.{i}.ffn_up{'_exps' if expert else ''}.weight", (256, 20, 4) if expert else (256, 80), 11)]
    tensors.append(("output.weight", (256, 65), 11))
    rnd, body, table = random.Random(1), b"", []
    for name, dims, kind in tensors:
        size = math.prod(dims) // 256 * 110 if kind else 1024
        table.append(_encode(8, name.encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, len(body)))
        body += rnd.randbytes(size)
        body += b"\0" * (-size % 32)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(table), len(meta)))
        f.write(b"".join(_encode(8, key.encode()) + struct.pack("<I", kind) + _encode(kind, value) for key, kind, value in meta) + b"".join(table))
        f.write(b"\0" * (-f.tell() % 32) + body)


def whole(g, name):
    t = next(t for t in g.tensors if t[0] == name)
    return g.at(t[3]).read(t[4])


def content(g, name):
    t = next(t for t in g.tensors if t[0] == name)
    return g.at(t[3]).read(40)


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "m.gguf")
        write(self.path)
        self.open = []

    def tearDown(self):
        for g in self.open:
            g.close()
        self.folder.cleanup()

    def read(self, path):
        self.open.append(Gguf(path))
        return self.open[-1]


class TestCut(Files):
    def test_every_block_lands_where_it_should(self):
        whole = self.read(self.path)
        for first, end in ((0, 2), (2, 4), (4, 5), (0, 5)):
            out = os.path.join(self.folder.name, f"{first}-{end}.gguf")
            self.assertEqual(stage_size(whole, first, end), cut(whole, out, first, end))
            part = self.read(out)
            kept = list(range(first, end)) + ([end] if end < 5 else [])
            self.assertEqual(part.blocks, len(kept))
            self.assertEqual(part.part(), (first, end, 5))
            self.assertEqual(part.meta["llama.attention.head_count_kv"][1], kept)
            self.assertEqual(part.fingerprint(), whole.fingerprint())
            for new, old in enumerate(kept):
                self.assertEqual(content(part, f"blk.{new}.x.weight"), content(whole, f"blk.{old}.x.weight"))
            for name in ("token_embd.weight", "output.weight"):
                self.assertEqual(content(part, name), content(whole, name))

    def test_a_damaged_file_is_noticed(self):
        with open(self.path, "rb") as f:
            whole = f.read()
        for missing in (1, 30, 64, 100, 200, 400):
            with open(self.path + ".cut", "wb") as f:
                f.write(whole[:-missing])
            with self.assertRaises((ValueError, struct.error), msg=f"{missing} bytes missing"):
                cut(self.read(self.path + ".cut"), self.path + ".out", 0, 2)
            self.assertFalse(os.path.exists(self.path + ".out"))

    def test_a_failed_cut_leaves_nothing_behind(self):
        whole = self.read(self.path)
        whole.tensors[-1][4] += 1000   # the last thing to be written is longer than the file
        with self.assertRaisesRegex(ValueError, "ends too early"):
            cut(whole, self.path + ".out", 0, 2)
        self.assertEqual(os.listdir(self.folder.name), ["m.gguf"])

    def test_a_full_disk_is_noticed_before_the_first_stage(self):
        whole, out = self.read(self.path), os.path.join(self.folder.name, "parts")
        need = stage_size(whole, 0, 2) + stage_size(whole, 2, 5)
        ask = ["slice", self.path, "--at", "2", "--out", out]
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=need - 1)), self.assertRaisesRegex(SystemExit, "are free in"):
            program.main(ask)
        self.assertEqual(os.listdir(out), [])
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=need)), mock.patch("builtins.print"):
            program.main(ask)
        self.assertEqual(sum(os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)), need)

    def test_a_fine_tuned_twin_has_another_fingerprint(self):
        with open(self.path, "rb") as f:
            data = bytearray(f.read())
        data[-60] ^= 1   # one bit in the last tensor
        with open(self.path + ".twin", "wb") as f:
            f.write(data)
        write(self.path + ".same")
        write(self.path + ".rope", extra=(("llama.rope.freq_base", 6, 1e6),))
        mine = self.read(self.path).fingerprint()
        self.assertEqual(self.read(self.path + ".same").fingerprint(), mine)
        self.assertNotEqual(self.read(self.path + ".twin").fingerprint(), mine)
        self.assertNotEqual(self.read(self.path + ".rope").fingerprint(), mine)

    def test_a_stage_is_not_cut_again(self):
        cut(self.read(self.path), self.path + ".1", 0, 3)
        self.assertFalse(can_cut(self.read(self.path + ".1"))[0])

    def test_gemma4_needs_a_block_with_full_attention(self):
        write(self.path + ".g", blocks=8, arch="gemma4", extra=(("gemma4.attention.sliding_window_pattern", 9, (7, [True, True, True, False] * 2)),))
        g = self.read(self.path + ".g")
        self.assertIsNone(check_stage(g, 0, 3))       # the probe is block 3, which has it
        self.assertIsNotNone(check_stage(g, 0, 2))
        self.assertIsNotNone(check_stage(g, 7, 8))    # one block only
        self.assertIsNone(check_stage(g, 4, 8))

    def test_it_refuses_a_cut_outside_the_model(self):
        for first, end in ((0, 6), (3, 3), (-1, 2)):
            with self.assertRaises(ValueError):
                cut(self.read(self.path), self.path + ".x", first, end)

    def test_it_refuses_models_that_it_would_cut_wrongly(self):
        for extra, arch, good in (((), "llama", True), ((("llama.hyper_connection.count", 4, 4),), "llama", False), ((("llama.nextn_predict_layers", 4, 1),), "llama", False),
                                  ((("gemma4.embedding_length_per_layer_input", 4, 256),), "gemma4", False), (((("general.tensor_extra.name"), 9, (8, [b"blk.7.x"])),), "llama", False), ((("gemma4.attention.shared_kv_layers", 4, 2),), "gemma4", False), ((), "gemma4", True),
                                  ((), "openai-moe", False), ((), "nanbeige", False), ((), "never-seen", False)):
            write(self.path + arch, arch=arch, extra=extra)
            self.assertEqual(can_cut(self.read(self.path + arch))[0], good, (arch, extra))

    def test_same_words(self):
        big, few, other = (self.path + x for x in ("big", "few", "other"))
        write(big, words=(b"a", b"b", b"c", b"[PAD3]", b"[PAD4]"))
        write(few, words=(b"a", b"b"))
        write(other, words=(b"a", b"x", b"c"))
        whole = self.read(self.path)
        self.assertTrue(same_words(self.read(big), whole)[0])       # the rest is padding
        self.assertTrue(same_words(whole, whole)[0])
        self.assertFalse(same_words(whole, self.read(few))[0])      # a real word is missing
        self.assertFalse(same_words(whole, self.read(other))[0])    # another word
        self.assertFalse(same_words(whole, self.read(big))[0])      # the guesser knows more

    def test_sizes(self):
        path = self.path + ".rows"
        write_rows(path, extra=(("llama.expert_count", 4, 8), ("llama.expert_used_count", 4, 2)), expert=True)
        g = self.read(path)
        s = sizes(g)
        attention, experts = [1024 + 5504, 1024 + 3648], 8800   # 50 and 33 rows of 110 bytes and their padding; 80 rows fit without
        self.assertEqual(s["block"], [attention[i % 2] + experts for i in range(6)])
        self.assertEqual(s["probe"], [attention[i % 2] for i in range(6)])
        self.assertEqual((s["experts"], s["used"], s["full"], s["blocks"], s["width"]), ([experts] * 6, 0.25, None, 6, 256))
        self.assertEqual(s["kv"], [2 * 2 * (32 + 32)] * 6)   # 2 bytes, 2 heads, keys and values of 256 / 8 numbers
        self.assertEqual((s["output"], s["other"]), (7168, 7168 + 7040))   # 65 rows; and 64 of the word table
        for first, end in ((0, 2), (3, 6)):
            self.assertAlmostEqual(stage_bytes(s, first, end), cut(g, path + ".cut", first, end), delta=2000)   # the header

    def test_sizes_of_sliding_blocks(self):
        write_rows(self.path + ".g", arch="gemma4", extra=(("gemma4.attention.sliding_window_pattern", 9, (7, [True, True, False] * 2)), ("gemma4.attention.head_count_kv", 9, (5, [2, 2, 1] * 2)),
                                                         ("gemma4.attention.key_length", 4, 64), ("gemma4.attention.value_length", 4, 64), ("gemma4.attention.key_length_swa", 4, 16), ("gemma4.attention.value_length_swa", 4, 16)))
        s = sizes(self.read(self.path + ".g"))
        self.assertEqual(s["full"], [2, 5])
        self.assertEqual(s["kv"], [2 * 2 * 32, 2 * 2 * 32, 2 * 128] * 2)


class TestPattern(Files):
    def setUp(self):
        super().setUp()
        self.rows, self.small = self.path + ".rows", self.path + ".pattern"
        write_rows(self.rows)
        pattern(self.read(self.rows), self.small, piece=1000)

    def test_it_is_small_and_has_the_true_shape(self):
        real, small = self.read(self.rows), self.read(self.small)
        self.assertLess(os.path.getsize(self.small), os.path.getsize(self.rows) / 2)
        self.assertEqual([(*t[:3], t[4]) for t in small.tensors], [(*t[:3], t[4]) for t in real.tensors])
        self.assertEqual(small.fingerprint(), "pattern-" + real.fingerprint())
        self.assertEqual(sizes(small), sizes(real))

    def test_a_stage_from_a_pattern_has_the_same_table_as_a_real_one(self):
        real, small = self.read(self.rows), self.read(self.small)
        for first, end in ((0, 1), (2, 5), (5, 6), (0, 6)):
            cut(real, self.path + ".a", first, end)
            cut(small, self.path + ".b", first, end)
            a, b = Gguf(self.path + ".a"), Gguf(self.path + ".b")
            self.assertEqual(a.tensors, b.tensors)
            self.assertEqual(a.part(), b.part())
            self.assertEqual({k: v for k, v in a.meta.items() if k != "latarnik.source"}, {k: v for k, v in b.meta.items() if k != "latarnik.source"})
            self.assertLess(abs(os.path.getsize(self.path + ".a") - os.path.getsize(self.path + ".b")), 33)
            a.close()
            b.close()

    def test_rows_are_repeated_whole(self):
        """Quantised rows begin with their scale. A row that is shifted by a few bytes could be an infinite number."""
        cut(self.read(self.small), self.path + ".b", 0, 6)
        real, fake = self.read(self.rows), self.read(self.path + ".b")
        for name, rows in (("token_embd.weight", 64), ("blk.0.attn_q.weight", 50), ("blk.1.attn_q.weight", 33), ("blk.3.ffn_up.weight", 80), ("output.weight", 65)):
            a = whole(real, name if name[0] != "b" else f"blk.{int(name[4]) % 2 if 'attn' in name else 0}.{name[6:]}")
            b, repeated = whole(fake, name), 0
            for i in range(rows):
                same = b[i * 110:(i + 1) * 110] == a[i * 110:(i + 1) * 110]
                repeated += not same
                self.assertEqual(b[i * 110:(i + 1) * 110], a[(i % 16) * 110:(i % 16 + 1) * 110], f"{name}, row {i}")   # 16 rows are the fewest without padding
            self.assertEqual(repeated, rows - 16)

    def test_a_damaged_pattern_is_noticed(self):
        with open(self.small, "rb") as f:
            data = f.read()
        for missing in (1, 31, 100, 1500, 3000):
            with open(self.small + ".cut", "wb") as f:
                f.write(data[:-missing])
            with self.assertRaises((ValueError, struct.error), msg=f"{missing} bytes missing"):
                Gguf(self.small + ".cut")
        g = self.read(self.small)   # and one that does not say how large its last tensor is
        meta = {**g.meta, "latarnik.sizes": (10, g.meta["latarnik.sizes"][1][:-1])}
        with open(self.small + ".cut", "wb") as f:
            f.write(_head(g, meta, g.type, [t[:4] for t in g.tensors]) + data[g.files[0][1]:])
        with self.assertRaisesRegex(ValueError, "incomplete or damaged"):
            Gguf(self.small + ".cut")

    def test_no_pattern_of_a_stage_or_of_a_pattern(self):
        cut(self.read(self.rows), self.path + ".a", 0, 2)
        for path in (self.small, self.path + ".a"):
            with self.assertRaises(ValueError):
                pattern(self.read(path), self.path + ".x")


if __name__ == "__main__":
    unittest.main()
