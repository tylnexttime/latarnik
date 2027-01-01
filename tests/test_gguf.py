"""Cut a tiny made-up model file and look at every byte of it."""
import os
import struct
import tempfile
import unittest

from latarnik.gguf import Gguf, _encode, can_cut, check_stage, cut, same_words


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


def content(g, name):
    t = next(t for t in g.tensors if t[0] == name)
    g.file.seek(g.data + t[3])
    return g.file.read(40)


class TestCut(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "m.gguf")
        write(self.path)
        self.open = []

    def tearDown(self):
        for g in self.open:
            g.file.close()
        self.folder.cleanup()

    def read(self, path):
        self.open.append(Gguf(path))
        return self.open[-1]

    def test_every_block_lands_where_it_should(self):
        whole = self.read(self.path)
        for first, end in ((0, 2), (2, 4), (4, 5), (0, 5)):
            out = os.path.join(self.folder.name, f"{first}-{end}.gguf")
            cut(whole, out, first, end)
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
        for extra, arch, good in (((), "llama", True), ((("llama.hyper_connection.count", 4, 4),), "llama", False), ((("split.count", 2, 2),), "llama", False),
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


if __name__ == "__main__":
    unittest.main()
