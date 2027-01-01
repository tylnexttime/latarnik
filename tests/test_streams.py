"""Models that pass several streams from block to block (qwen4exp), shown on a toy model with random weights.

The first half needs no library. The second half runs the toy on the processor, with llama.cpp b13880:

    LATARNIK_ENGINE=FOLDER python -m unittest tests.test_streams

On the official library a later stage cannot take its rows, and Latarnik must say so. To look at the later stages all the same, the
test reaches into the running library: llama.cpp can call us after every step of its computation, and when it has copied the (wrong)
input into all streams, we put the right rows there. With the patched library the same tests use the library as it is, and the first
line they print says which of the two it was.
"""
import argparse
import ctypes as C
import filecmp
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_qwen4exp as toy
from latarnik import __main__ as program
from latarnik.engine import _LOG, BOOL, Library, Model, P, WrongLibrary
from latarnik.gguf import Gguf, _plan, can_cut, check_stage, cut, pattern, sizes, stage_bytes, stage_problem, stage_size
from latarnik.measure import Trial
from latarnik.plan import held

ENGINE = os.environ.get("LATARNIK_ENGINE")
BLOCKS = 12
MARK = "qwen4exp.hyper_connection.stage_input"   # tells the patched library to take all streams


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.whole = cls.path("whole.gguf")
        toy.write(cls.whole, BLOCKS)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def path(cls, name):
        return os.path.join(cls.folder.name, name).replace("\\", "/")

    def read(self, name):
        g = Gguf(name if os.path.isabs(name) else self.path(name))
        self.addCleanup(g.close)
        return g

    def cut(self, *at):
        g, at = self.read(self.whole), [0, *at, BLOCKS]
        parts = [self.path(f"{first}-{end}.gguf") for first, end in zip(at, at[1:])]
        for path, first, end in zip(parts, at, at[1:]):
            cut(g, path, first, end)
        return parts

    def without_mark(self, path):
        """The same stage, but the patched library too sees a model that takes words: nobody knows this setting under another name."""
        with open(path, "rb") as f:
            data = f.read()
        self.assertEqual(data.count(MARK.encode()), 1)
        with open(path + ".words", "wb") as f:
            f.write(data.replace(MARK.encode(), MARK[:-1].encode() + b"X"))
        return path + ".words"


class TestCut(Folder):
    def test_every_stage_gets_what_it_needs_and_no_more(self):
        whole = self.read(self.whole)
        self.assertEqual(whole.linear(), [i % 4 != 3 for i in range(BLOCKS)])
        for first, end in ((0, 5), (5, 10), (5, 12)):
            path = self.path("part.gguf")
            cut(whole, path, first, end)
            part = Gguf(path)
            names = {t[0] for t in part.tensors}
            self.assertEqual((part.blocks, part.part(), part.probe(), part.streams()), (end - first, (first, end, BLOCKS), None, 4))
            self.assertEqual(part.linear(), whole.linear()[first:end])
            self.assertEqual((part.meta.get(MARK), part.type.get(MARK), part.takes_streams()), (True, 7, True) if first else (None, None, False))
            self.assertEqual(part.meta["qwen4exp.attention.compress_ratios"][1], [0 if x else toy.POOL for x in whole.linear()[first:end]])
            self.assertEqual("output.weight" in names, end == BLOCKS)
            self.assertEqual("per_layer_token_embd.weight" in names, first == 0)
            self.assertEqual(any(".ple." in key or "per_layer" in key for key in part.meta), first == 0)
            self.assertTrue({"token_embd.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"} <= names)
            for name, *_, offset, size in part.tensors:
                old = name if not name.startswith("blk.") else "blk.%d.%s" % (int(name.split(".")[1]) + first, name.split(".", 2)[2])
                source = next(t for t in whole.tensors if t[0] == old)
                self.assertEqual(part.at(offset).read(size), whole.at(source[3]).read(source[4]), name)
            part.close()

    def test_a_block_that_only_guesses_ahead_is_left_out(self):
        toy.write(self.path("mtp.gguf"), BLOCKS, mtp=True)
        g = self.read("mtp.gguf")
        self.assertEqual((g.blocks, can_cut(g)[0], any(t[0].startswith("blk.12.nextn") for t in g.tensors)), (BLOCKS, True, True))
        for path, first, end in zip(self.cut(5), (0, 5), (5, 12)):
            cut(g, self.path("rest.gguf"), first, end)
            rest, same = Gguf(self.path("rest.gguf")), Gguf(path)
            self.assertEqual([t[:3] for t in rest.tensors], [t[:3] for t in same.tensors])
            self.assertEqual({k: v for k, v in rest.meta.items() if k != "latarnik.source"}, {k: v for k, v in same.meta.items() if k != "latarnik.source"})
            self.assertEqual(*(g.at(0).read() for g in (rest, same)))
            rest.close()
            same.close()

    def test_a_list_that_has_the_right_length_by_chance(self):
        toy.write(self.path("8.gguf"), 8, extra=(("qwen4exp.ple.head_offsets", 9, (10, list(range(8)))),))
        cut(self.read("8.gguf"), self.path("8.part"), 0, 4)
        self.assertEqual(self.read("8.part").meta["qwen4exp.ple.head_offsets"][1], list(range(8)))

    def test_it_refuses_stages_that_cannot_work(self):
        g = self.read(self.whole)
        self.assertEqual(can_cut(g)[0], True)
        for first, end, word in ((0, 3, "each kind"), (3, 4, "each kind"), (8, 11, "each kind"), (1, 5, "looks up")):
            self.assertIn(word, check_stage(g, first, end))
            with self.assertRaises(ValueError):
                cut(g, self.path("no.gguf"), first, end)
        toy.write(self.path("late.gguf"), BLOCKS, ple=6)
        late = self.read("late.gguf")
        self.assertIn("block 6", check_stage(late, 4, 12))
        self.assertIsNone(check_stage(late, 0, 8))

    def test_it_refuses_settings_that_a_stage_would_read_differently(self):
        a, used = "qwen4exp.", lambda *x: ("qwen4exp.expert_used_count", 9, (4, list(x)))
        for extra, mtp, good in (((a + "rope.section_order", 8, b"zyxt"), False, False), ((a + "rope.section_order", 8, b"tyxz"), False, True),
                                 (used(*[2] * 5, *[1] * 7), False, False), (used(*[2] * 12), False, True), (used(*[2] * 12, 1), True, True),
                                 ((a + "attention.head_count", 9, (4, [4] * 11 + [2])), False, False)):
            toy.write(self.path("odd.gguf"), BLOCKS, mtp=mtp, extra=(extra,))
            g = Gguf(self.path("odd.gguf"))
            self.assertEqual(can_cut(g)[0], good, extra)
            g.close()

    def test_what_planning_has_to_know(self):
        size = sizes(self.read(self.whole))
        self.assertEqual((size["streams"], size["width"], size["full"], size["lookup"], size["used"]), (4, 4 * toy.WIDTH, [3, 7, 11], 1, toy.USED / toy.EXPERTS))
        self.assertEqual(size["probe"], [0] * BLOCKS)   # no stage has a probe
        row = 2 * (toy.HEADS_KV * 2 * toy.HEAD + 2 * toy.HEAD)   # two bytes per number: keys and values, and the two short keys of the sparse attention
        self.assertEqual(size["kv"], [0, 0, 0, row] * 3)
        g = self.read(self.whole)
        for first in range(BLOCKS):
            for end in range(first + 1, BLOCKS + 1):
                self.assertEqual(stage_problem(size, first, end), check_stage(g, first, end))
                if not check_stage(g, first, end):
                    self.assertEqual(stage_bytes(size, first, end) + len(_plan(g, first, end)[0]), stage_size(g, first, end))   # all but the header
        for path, first, end in zip(self.cut(7), (0, 7), (7, BLOCKS)):   # the file of a stage says the same about itself, and nobody pays for block 7 twice
            part, far = self.read(path), end < BLOCKS
            inside = sum(size["block"][first:end]) + sum(size["kv"][first:end]) * 1024 + (0 if far else size["output"])
            self.assertEqual([held(size, first, end, 0, 1024), held(sizes(part), 0, part.blocks, 0, 1024, far)], [inside / 2**20] * 2)
        toy.write(self.path("mtp.gguf"), BLOCKS, mtp=True)   # the block that only guesses ahead does not count
        more = sizes(self.read("mtp.gguf"))
        self.assertEqual({k: v for k, v in more.items() if k != "source"}, {k: v for k, v in size.items() if k != "source"})

    def test_a_pattern_of_a_model_in_several_files(self):
        toy.write(self.path("two.gguf"), BLOCKS, files=2, mtp=True)
        two = self.read("two-00001-of-00002.gguf")
        pattern(two, self.path("two.pattern.gguf"), piece=3000)
        small = self.read("two.pattern.gguf")
        self.assertLess(small.bytes, two.bytes / 2)
        self.assertEqual((sizes(small), small.fingerprint(), can_cut(small)[0], len(small.files)), (sizes(two), "pattern-" + two.fingerprint(), True, 1))
        for first, end in ((0, 5), (5, 9), (5, 12)):
            for g, name in ((two, "real.gguf"), (small, "fake.gguf")):
                cut(g, self.path(name), first, end)
            real, fake = Gguf(self.path("real.gguf")), Gguf(self.path("fake.gguf"))
            self.assertEqual((real.tensors, real.part(), real.linear(), real.takes_streams()), (fake.tensors, fake.part(), fake.linear(), fake.takes_streams()))
            self.assertEqual({k: v for k, v in real.meta.items() if k != "latarnik.source"}, {k: v for k, v in fake.meta.items() if k != "latarnik.source"})
            real.close()
            fake.close()

    def test_a_later_stage_without_its_mark_must_be_cut_again(self):
        with self.assertRaisesRegex(RuntimeError, "Cut the model again"):
            program.load(None, None, self.without_mark(self.cut(5)[1]), "rows", "scores", experts=False)

    def test_a_model_in_several_files_gives_the_same_stages(self):
        one = self.cut(5, 9)
        for files in (2, 3):
            toy.write(self.path("split.gguf"), BLOCKS, files=files)
            several = self.read(f"split-00001-of-0000{files}.gguf")
            self.assertEqual(several.fingerprint(), self.read(self.whole).fingerprint())
            self.assertEqual(several.bytes, sum(os.path.getsize(self.path(f"split-{i + 1:05}-of-0000{files}.gguf")) for i in range(files)))
            for path, first, end in zip(one, (0, 5, 9), (5, 9, 12)):
                cut(several, self.path("same.gguf"), first, end)
                self.assertTrue(filecmp.cmp(path, self.path("same.gguf"), shallow=False))

    def test_files_that_do_not_belong_together(self):
        name = lambda i: self.path(f"s-0000{i}-of-00002.gguf")
        says = lambda path, word: self.assertRaisesRegex(ValueError, word, Gguf, path)
        toy.write(self.path("s.gguf"), BLOCKS, files=2)
        says(name(2), "give me the first")
        os.replace(name(1), self.path("other.gguf"))
        says(self.path("other.gguf"), "give me the first")
        os.replace(self.path("other.gguf"), name(1))
        os.replace(name(2), self.path("away"))
        says(name(1), "is missing")
        toy.write(self.path("t.gguf"), 8, files=2)   # a file of another model, under this model's name
        os.replace(self.path("t-00002-of-00002.gguf"), name(2))
        says(name(1), "is not part 2")
        meta, parts = [("split.no", 2, 1), ("split.count", 2, 2), ("split.tensors.count", 5, len(toy.tensors(BLOCKS, 1, 1)))], toy.tensors(BLOCKS, 1, 1)
        toy.store(name(2), meta, parts[:len(parts) - len(parts) // 2])   # the first half twice
        says(name(1), "do not belong together")

    def test_no_guessing_on_a_model_that_cannot_take_back_words(self):
        last = self.cut(8)[1]
        ask = lambda **more: argparse.Namespace(**{**dict(model=last, guesser=None, far_guesser=None, copy=None, stage=[], context=64), **more})
        with mock.patch.object(program, "open_library"), mock.patch.object(program, "load", return_value=types.SimpleNamespace(goes_back=False)):
            for more in (dict(guesser="small.gguf"), dict(far_guesser=("192.0.2.1", 1)), dict(copy=24)):
                with self.assertRaisesRegex(SystemExit, "cannot take back words"):
                    program.connect(ask(**more))
            plain = ask()
            with self.assertRaisesRegex(SystemExit, "far stages end at block 0"):   # so it came past the question
                program.connect(plain)
            self.assertEqual(plain.copy, 0)


CALL = C.CFUNCTYPE(BOOL, P, BOOL, P)


@unittest.skipUnless(ENGINE, "LATARNIK_ENGINE is not set: a folder with llama.cpp b13880")
class TestLibrary(Folder):
    @classmethod
    def setUpClass(cls):
        cls.library = Library(ENGINE)
        if not cls.library.new:
            raise unittest.SkipTest("these tests need llama.cpp b13880")
        super().setUpClass()
        cls.base = C.CDLL(os.path.join(os.path.abspath(ENGINE), "ggml-base.dll" if os.name == "nt" else "libggml-base.so"))
        for name, result, arguments in (("ggml_get_name", C.c_char_p, [P]), ("ggml_nbytes", C.c_size_t, [P]),
                                        ("ggml_backend_tensor_get", None, [P, P, C.c_size_t, C.c_size_t]), ("ggml_backend_tensor_set", None, [P, P, C.c_size_t, C.c_size_t])):
            f = getattr(cls.base, name)
            f.restype, f.argtypes = result, arguments
        g, later, llama = Gguf(cls.whole), cls.path("later.gguf"), cls.library.llama
        cut(g, later, 5, 12)
        g.close()
        model = llama.llama_model_load_from_file(later.encode(), llama.llama_model_default_params())
        cls.patched = llama.llama_model_n_embd_inp(model) == toy.STREAMS * toy.WIDTH   # only a later stage shows the patch
        llama.llama_model_free(model)
        print("later stages take their rows", "by themselves: patched library" if cls.patched else "from a callback: official library", file=sys.stderr)
        cls.text = [259] + np.random.default_rng(5).integers(3, 259, 299).tolist()   # long enough for the sparse attention to leave words out

    def model(self, kind, path, *a, names=(), then=None, **more):
        """A model that calls `then(tensor, name, size)` whenever llama.cpp has computed one of these."""
        def look(tensor, asking, _):
            name = self.base.ggml_get_name(tensor).decode()
            return name in names if asking else bool(then(tensor, name, self.base.ggml_nbytes(tensor))) or True
        call, llama = CALL(look), self.library.llama
        real = llama.llama_context_default_params

        def settings():
            p = real()
            p.cb_eval = C.cast(call, P) if names else None
            return p
        with mock.patch.object(llama, "llama_context_default_params", settings):
            model = kind(self.library, path, *a, context=1024, **more)
        model.keep = call
        self.addCleanup(model.close)
        return model

    def first(self, path):
        return self.model(Model, path, "tokens", "rows", streams=toy.STREAMS)

    def later(self, path, gives, **more):
        if self.patched:
            return self.model(Model, path, "rows", gives, streams=toy.STREAMS, **more)

        def fill(tensor, _, size):
            self.assertEqual(size, model.rows.nbytes)
            self.base.ggml_backend_tensor_set(tensor, model.rows.ctypes.data, 0, size)
        model = self.model(Filled, path, "rows", gives, streams=toy.STREAMS, names=("hc_init",), then=fill, **more)
        return model

    def read_all(self, stages, text=None):
        """The results for every word of the text, which arrives in pieces of different sizes."""
        out, at, text = [], 0, self.text if text is None else text
        for n in (200, 1, 1, 7, 40, 1, 50):
            x = text[at:at + n]
            for stage in stages:
                x = stage.run(x, at)
            out.append(x.copy())
            at += n
        return np.concatenate(out)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(float(np.abs(a - b).max()), 0.0)

    def test_a_first_stage_gives_the_rows_that_the_whole_model_has_there(self):
        seen = {f"l_last-{i}": [] for i in range(BLOCKS)}   # what comes out of every block of the whole model

        def note(tensor, name, size):
            rows = np.zeros(size // 4, np.float32)
            self.base.ggml_backend_tensor_get(tensor, rows.ctypes.data, 0, size)
            seen[name].append(rows.reshape(-1, toy.STREAMS * toy.WIDTH))
        self.read_all([self.model(Model, self.whole, names=seen, then=note)])
        whole = [np.concatenate(seen[f"l_last-{i}"]) for i in range(BLOCKS)]
        streams = whole[6].reshape(-1, toy.STREAMS, toy.WIDTH)
        self.assertGreater(np.abs(streams - streams.mean(1, keepdims=True)).max(), 0.1)   # the streams are not all the same
        for end in range(4, BLOCKS):
            part, short = self.path(f"first{end}.gguf"), self.path(f"short{end}.gguf")
            cut(self.read(self.whole), part, 0, end)
            rows = self.read_all([self.first(part)])
            self.same(rows, whole[end - 1])
            self.assertGreater(np.abs(rows - whole[end - 2]).max(), 0.1)
            toy.write(short, end)   # the same model, made with fewer blocks
            self.same(rows, self.read_all([self.first(short)]))

    def test_later_stages(self):
        whole = self.read_all([self.model(Model, self.whole)])
        for at in ((4,), (5,), (6,), (7,), (8,), (10,), (4, 8), (5, 9), (6, 10)):
            parts = self.cut(*at)
            stages = [self.first(parts[0])] + [self.later(p, "rows" if p != parts[-1] else "scores") for p in parts[1:]]
            for _ in range(2):   # the second time nothing of the first may be left
                self.same(self.read_all(stages), whole)

    def test_the_whole_model_writes_the_same_with_a_block_that_guesses_ahead(self):
        """So stages cut from a file with that block, which are the same as others, are right too."""
        toy.write(self.path("more.gguf"), BLOCKS, mtp=True)
        self.same(self.read_all([self.model(Model, self.path("more.gguf"))]), self.read_all([self.model(Model, self.whole)]))

    def test_a_later_stage_is_the_model_of_its_blocks(self):
        """Fed with words, blocks 4 to 11 are the same model as one that was made with these blocks only, and without a list of kinds."""
        part = self.without_mark(self.cut(4)[1])
        toy.write(self.path("end.gguf"), BLOCKS, ple=None, first=4)
        self.assertNotIn("qwen4exp.attention.recurrent_layers", self.read("end.gguf").meta)
        self.same(self.read_all([self.model(Model, part)]), self.read_all([self.model(Model, self.path("end.gguf"))]))

    def test_rows_get_the_positions_that_words_have(self):
        """The rows of the word table must do the same as the words. This file has no mark, so any library copies them into all streams."""
        toy.write(self.path("plain.gguf"), 8, ple=None)
        g = self.read("plain.gguf")
        offset, size = next(t[3:] for t in g.tensors if t[0] == "token_embd.weight")
        table = np.frombuffer(g.at(offset).read(size), np.float32).reshape(-1, toy.WIDTH)
        words = self.read_all([self.model(Model, self.path("plain.gguf"))])
        rows = self.model(Model, self.path("plain.gguf"), "rows", "scores")
        self.same(self.read_all([rows], table[self.text]), words)
        rows._wide_pos = False   # and it does matter
        self.assertGreater(np.abs(self.read_all([rows], table[self.text]) - words).max(), 0.1)

    def test_memory_is_kept_free_only_for_the_scores_that_are_wanted(self):
        llama, seen = self.library.llama, []
        real = llama.llama_init_from_model
        with mock.patch.object(llama, "llama_init_from_model", lambda model, settings: seen.append(settings.n_outputs_max) or real(model, settings)):
            self.first(self.cut(5)[0])
            self.model(Model, self.whole)
            model = self.model(Model, self.whole, most_scores=1)
        self.assertEqual(seen, [1, 512, 1])
        want = self.model(Model, self.whole).run(self.text[:30], 0, last_only=True).copy()
        self.same(model.run(self.text[:30], 0, last_only=True), want)
        with self.assertRaisesRegex(ValueError, "scores of 1 words at a time, not of 2"):
            model.run(self.text[30:32], 30)
        self.assertEqual(model.run(self.text[30:31], 30).shape, want.shape)

    def test_the_memory_for_the_context_is_what_planning_says(self):
        said, context = [], 65536
        listen = _LOG(lambda level, text, _: said.append(text.decode(errors="replace")))
        self.library.llama.llama_log_set(listen, None)
        try:
            Model(self.library, self.whole, context=context, most_scores=1).close()
        finally:
            self.library.llama.llama_log_set(self.library._log, None)
        mib = [float(x) for line in said for x in re.findall(r"KV buffer size = +([\d.]+) MiB", line)]
        self.assertEqual((len(mib), sum(mib)), (2, sum(sizes(self.read(self.whole))["kv"]) * context / 2**20))

    def test_trial_stages_from_a_pattern(self):
        """As `measure` does it. A first stage runs on the official library, and for a later one somebody must hear what is missing."""
        pattern(self.read(self.whole), self.path("toy.pattern.gguf"))
        g, folder = self.read("toy.pattern.gguf"), self.path("trial")
        os.mkdir(folder)
        a = argparse.Namespace(context=1024, threads=4, experts_in_ram=0, expert_cache=0)
        load = lambda path, takes, gives, in_ram: program.load(a, self.library, path, takes, gives, trial=True)
        for role, first, end in (("far", 0, 5), ("last", 5, 12), ("last", 0, 12)):
            with Trial(g, sizes(g), role, load, lambda: 0, 1000, folder, 0.6, say=lambda *_: None) as attempt:
                if first and not self.patched:
                    with self.assertRaisesRegex(WrongLibrary, "so it is not the patched one"):
                        attempt(first, end, 0)
                else:
                    point = attempt(first, end, 0)
                    self.assertTrue(point["ms"] > 0 and point["finite"], point)
            self.assertEqual(os.listdir(folder), [])

    def test_it_says_why_a_library_does_not_fit(self):
        later, llama = self.cut(5)[1], self.library.llama
        with mock.patch.object(llama, "llama_model_n_embd_inp", lambda _: toy.WIDTH):
            with self.assertRaisesRegex(RuntimeError, "must take 4 rows of 64 numbers per word, and this llama.cpp takes 64 numbers, so it is not the patched one"):
                Model(self.library, later, "rows", "scores", context=64, streams=toy.STREAMS)
        with mock.patch.object(llama, "llama_model_n_embd_inp", lambda _: toy.STREAMS * toy.WIDTH):
            Model(self.library, later, "rows", "scores", context=64, streams=toy.STREAMS).close()

    def test_writing_over_connections(self):
        from latarnik.keeper import Chain, generate
        from latarnik.stage import serve
        whole, prompt, want = self.model(Model, self.whole), self.text[:50], []
        for i in range(40):
            want.append(int(whole.run(prompt if not i else want[-1:], 50 + i - 1 if i else 0, last_only=True)[0].argmax()))
        parts, where = self.cut(5, 9), []
        for stage in (self.first(parts[0]), self.later(parts[1], "rows")):
            ready = threading.Event()
            done = threading.Thread(target=serve, args=(stage, ("127.0.0.1", 0), "127.0.0.1", 4), daemon=True,
                                    kwargs=dict(say=lambda *_: None, ready=lambda a: (where.append(a), ready.set())))
            done.start()
            self.addCleanup(done.join)   # before the model is closed
            ready.wait(5)
        chain = Chain(where, self.later(parts[2], "scores", most_scores=1), 1024)   # as `run` does it
        for _ in range(2):
            self.assertEqual(generate(chain, prompt, 40, copy=0)[0], want)
        chain.close()

    def test_it_does_not_take_back_words(self):
        model = self.first(self.cut(5)[0])
        self.assertFalse(model.goes_back)
        model.run(self.text[:20], 0)
        with self.assertRaisesRegex(RuntimeError, "cannot take back words"):
            model.run(self.text[:1], 10)
        model.run(self.text[:20], 0)   # but a new text is fine

    def program(self, *a):
        p = subprocess.run([sys.executable, "-m", "latarnik", *a], capture_output=True, text=True, encoding="utf-8", timeout=60,
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return p.returncode, p.stdout + p.stderr

    def test_the_program(self):
        machine = ("--engine", ENGINE, "--processor", "--context", "512")
        toy.write(self.path("cli.gguf"), BLOCKS, files=2)
        name = self.path("cli-00001-of-00002.gguf")
        code, text = self.program("info", name)
        self.assertEqual(code, 0, text)
        self.assertIn("in 2 files", text)
        self.assertIn("3, 7, 11", text)
        code, text = self.program("slice", name, "--at", "5", "--out", self.path("parts"))
        self.assertEqual(code, 0, text)
        parts = [self.path(f"parts/cli-00001-of-00002.stage{i}of2.gguf") for i in (1, 2)]
        code, text = self.program("verify", name, *parts, *machine)
        if self.patched:
            self.assertIn("same words: 48 of 48; largest difference of any score: 0.0", text)
            self.assertEqual(code, 0, text)
        else:
            self.assertEqual(code, 1, text)
            self.assertIn("must take 4 rows of 64 numbers per word, and this llama.cpp takes 64 numbers", text)
        with open(self.path("long.txt"), "w") as f:
            f.write("The sea was calm. " * 45)   # 811 tokens, more than one batch
        long = ("--prompt-file", self.path("long.txt"), "--words", "5", *machine[:-1])
        code, text = self.program("verify", name, *(parts if self.patched else [name]), *long, "1024")   # official: at least against itself
        self.assertEqual(code, 0, text)
        self.assertIn("same words: 5 of 5; largest difference of any score: 0.0", text)
        code, text = self.program("verify", name, name, *long, "512")
        self.assertEqual(code, 1, text)
        self.assertIn("do not fit into --context 512", text)
        code, text = self.program("guesser", self.whole, "--listen", "127.0.0.1:0", "--allow", "127.0.0.1", *machine)
        self.assertEqual(code, 1, text)
        self.assertIn("cannot take back words", text)


class Filled(Model):
    """A later stage on the official library: it reads some numbers as if they were words' rows, and the test replaces what becomes of them."""

    def _wrong_streams(self, streams):
        return None

    def run(self, x, position, last_only=False):
        self.rows = np.ascontiguousarray(x, np.float32)
        return super().run(self.rows, position, last_only)


if __name__ == "__main__":
    unittest.main()
