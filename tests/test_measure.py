"""Which stages does a machine try, and is the clock right? With toy cards and toy models."""
import os
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

from latarnik.gguf import Gguf, sizes
from latarnik.guess import SmallModel
from latarnik.measure import _timed, START, Trial, card_mib, nvidia_smi, ram_mib, time_guesses, time_words, walk
from latarnik.plan import Card, held, spread
from recorded import A, B, B_RAM, C, DENSE_31B, DENSE_33B, DENSE_4B, EXPERTS_26B, ToyCard
from test_gguf import write_rows


def tried(toy):
    points, free = walk(toy.size, toy.role, toy.free, toy.ram, toy.context, toy.attempt)
    return [(end - first, in_ram) for first, end, in_ram in toy.tried], points, free


class TestWalk(unittest.TestCase):
    def test_three_loads_for_a_dense_model(self):
        guesser = dict(source="2" * 16, ms=19.3, mib=2900)
        for toy, sizes_tried in ((ToyCard(DENSE_33B, "far", 15000, A, 2048), [1, 13, 51]), (ToyCard(DENSE_33B, "last", 7900, B, 2048, guesser=guesser), [1, 3, 11]),
                                 (ToyCard(DENSE_4B, "last", 7900, B, 4096), [1, 9, 36])):
            lengths, points, free = tried(toy)
            self.assertEqual(lengths, [(n, 0) for n in sizes_tried])
            self.assertTrue(all(p["ok"] for p in points))
            self.assertEqual(free, toy.free)
            self.assertTrue(all((first == 0) if toy.role == "far" else (end == toy.size["blocks"]) for first, end, _ in toy.tried))

    def test_five_with_experts(self):
        lengths, points, _ = tried(ToyCard(EXPERTS_26B, "last", 7900, B, 4096, ram_rate=B_RAM))
        self.assertEqual(lengths, [(2, 0), (4, 0), (16, 0), (30, 22), (30, 18)])
        self.assertTrue(all(p["ok"] for p in points))

    def test_experts_leave_room_in_ram(self):
        """The experts of 18 blocks must go to RAM, so that is planned whenever there is room for them, and not only if there is room for 22."""
        for ram, last_two in ((20000, [(30, 22), (30, 18)]), (4096 + 20 * 292, [(30, 20), (30, 18)]), (4096 + 18 * 292, [(28, 18), (30, 18)])):
            toy = ToyCard(EXPERTS_26B, "last", 7900, B, 4096, ram=ram, ram_rate=B_RAM)
            lengths, points, _ = tried(toy)
            self.assertEqual(lengths[-2:], last_two)
            self.assertTrue(all(p["ok"] for p in points))
            self.assertEqual(Card(EXPERTS_26B, dict(toy.measured("B"))).stage(0, 30)["in_ram"], 18)
            for first, _, k in toy.tried:
                self.assertLessEqual(sum(EXPERTS_26B["experts"][first:first + k]) / 2**20, ram - 4096)
        self.assertEqual([k for _, k in tried(ToyCard(EXPERTS_26B, "last", 7900, B, 4096, ram=4096 + 200, ram_rate=B_RAM))[0]], [0, 0, 0])

    def test_ram_is_the_limit(self):
        """One block fewer needs the experts of fewer blocks in RAM. And the person hears what is missing."""
        said, toy = [], ToyCard(EXPERTS_26B, "last", 7900, B, 4096, ram=4096 + 17 * 292, ram_rate=B_RAM)
        points, _ = walk(toy.size, "last", toy.free, toy.ram, toy.context, toy.attempt, say=said.append)
        longest = max(p["end"] - p["first"] for p in points if p["ok"])
        self.assertTrue(16 < longest < 30)
        self.assertEqual(said, [f"RAM is the limit here: {toy.ram:,} MiB are free. With 9,337 MiB this card could hold 30 blocks instead of {longest}"])

        size = dict(EXPERTS_26B, blocks=48, block=[950 << 20] * 48, experts=[900 << 20] * 48, probe=[40 << 20] * 48, kv=[8192] * 48)   # a larger one
        toy = ToyCard(size, "far", 15000, A, 4096, ram=40000, ram_rate=B_RAM)
        lengths, points, _ = tried(toy)
        self.assertEqual(lengths[-1], (47, 36))
        self.assertTrue(points[-1]["ok"])

    def test_a_card_that_lies_while_the_ram_is_full(self):
        """The second stage with experts in RAM is compared with the first one, also when only two blocks fewer make it smaller."""
        second = 0
        for free in range(7000, 9000, 100):
            for lie in range(0, 2000, 50):
                for more in (0, 0.5, 12):   # room for the experts that must go to RAM, and for a few more
                    k = next(k for k in range(31) if held(EXPERTS_26B, 0, 30, k, 4096) + 600 + 500 <= free)
                    toy = ToyCard(EXPERTS_26B, "last", free, B, 4096, ram=4097 + (k + more) * 291.16, ram_rate=B_RAM, lie=lie)
                    points, _ = walk(toy.size, toy.role, toy.free, toy.ram, toy.context, toy.attempt)
                    for p in points:
                        self.assertEqual(p["ok"], toy.need(p["first"], p["end"], p["in_ram"]) <= toy.free - lie, (free, lie, more, p))
                    second += more < 1 and points[-1]["in_ram"] > 0 and not points[-1]["ok"]
        self.assertGreater(second, 0)   # so this did happen

    def test_gemma4_only_tries_what_llama_cpp_can_run(self):
        for toy in (ToyCard(DENSE_31B, "far", 10500, A, 4096), ToyCard(DENSE_31B, "last", 7900, B, 4096)):
            tried(toy)
            for first, end, _ in toy.tried:
                self.assertTrue(any(first <= i <= end for i in DENSE_31B["full"]), (first, end))
                self.assertGreaterEqual(end - first + (end < 60), 2)

    def test_a_card_that_holds_less_than_it_says(self):
        for lie in (600, 1200, 2500, 4000):
            toy = ToyCard(DENSE_33B, "far", 15000, A, 2048, lie=lie)
            lengths, points, free = tried(toy)
            self.assertFalse(all(p["ok"] for p in points))
            self.assertLessEqual(len(lengths), 6)
            held_at_most = max(p["used"] for p in points if p["ok"])
            self.assertEqual(free, held_at_most + 500)
            self.assertLessEqual(held_at_most, 15000 - lie)
            for end in range(1, 52):   # nothing that is planned from these points is over the real limit
                stage = Card(DENSE_33B, dict(toy.measured("A"))).stage(0, end)
                self.assertTrue(stage is None or toy.need(0, end, 0) <= 15000 - lie)

    def test_a_card_that_is_almost_full_is_too_full(self):
        """It was still fast, but only 150 MiB are left: the next browser window would take them."""
        toy = ToyCard(DENSE_33B, "far", 15000, A, 2048)
        good = toy.attempt
        toy.attempt = lambda first, end, k: dict(good(first, end, k), **(dict(used=14850) if end > 45 else {}))
        _, points, free = tried(toy)
        self.assertEqual([p["ok"] for p in points], [p["end"] <= 45 for p in points])
        self.assertLess(free, 15000)

    def test_a_stage_that_does_not_load(self):
        toy = ToyCard(DENSE_33B, "far", 15000, A, 2048)
        good = toy.attempt

        def attempt(first, end, in_ram):
            return good(first, end, in_ram) if end <= 40 else dict(first=first, end=end, in_ram=in_ram, ms=0.0, windows=[], used=15000, finite=True)
        toy.attempt = attempt
        _, points, free = tried(toy)
        self.assertEqual([p["ok"] for p in points], [p["end"] <= 40 for p in points])
        self.assertLess(free, 15000)

    def test_nothing_loads(self):
        points, free = walk(DENSE_33B, "far", 800, 20000, 2048, lambda first, end, k: dict(first=first, end=end, in_ram=k, ms=0.0, windows=[], used=800, finite=True))
        self.assertEqual(([p["ok"] for p in points], free), ([False], 800))

    def test_every_step_is_kept(self):
        seen, toy = [], ToyCard(DENSE_33B, "far", 15000, A, 2048, lie=1200)
        points, free = walk(toy.size, "far", toy.free, toy.ram, 2048, toy.attempt, lambda p, f: seen.append((len(p), f)))
        self.assertEqual([n for n, _ in seen], list(range(1, len(points) + 1)))
        self.assertEqual(seen[-1][1], free)


class Slow:
    """Needs `ms` for every run, and looks at what it gets."""
    width, batch, context, goes_back = 8, 512, 1024, True

    def __init__(self, ms, takes="tokens", gives="rows", bad=False, words=50):
        self.ms, self.takes, self.gives, self.bad, self.words, self.length, self.places = ms, takes, gives, bad, words, 0, []

    def close(self):
        pass

    def run(self, x, position, last_only=False):
        end = time.perf_counter() + (self.ms(len(self.places)) if callable(self.ms) else self.ms) / 1e3
        assert position <= self.length and position + len(x) <= self.context
        assert np.asarray(x).ndim == (1 if self.takes == "tokens" else 2)
        if self.takes == "tokens":
            assert 0 <= min(x) and max(x) < self.words
        self.length = position + len(x)
        self.places.append((position, len(x)))
        self.scored = getattr(self, "scored", 0) + (1 if last_only else len(x)) * (self.gives == "scores")
        out = np.zeros((1 if last_only else len(x), self.width if self.gives == "rows" else self.words), np.float32)
        out[-1, 0] = np.inf if self.bad else 1
        while time.perf_counter() < end:
            pass
        return out


class Running(Slow):
    """It has a running state: it can go on, or forget everything. Reading is slow."""
    goes_back = False

    def run(self, x, position, last_only=False):
        assert position in (0, self.length), "this model cannot take back words"
        self.ms = 30 if len(x) == START else 0.5
        return super().run(x, position, last_only)


class TestClock(unittest.TestCase):
    def test_a_model_that_cannot_take_back_words(self):
        """It reads its text again before it starts over, and that is not counted."""
        model = Running(0)
        got = time_words(model, 0.5)
        reads = [i for i, place in enumerate(model.places) if place == (0, START)]
        self.assertGreaterEqual(len(reads), 4)   # before the first words, before the clock, in between, and for the last look
        self.assertEqual(reads[1], 17)
        self.assertEqual(reads[3] - reads[2], START + 1)
        self.assertAlmostEqual(got["ms"], 0.5, delta=0.3)
        self.assertTrue(got["finite"])

    def test_one_word_at_a_time(self):
        for takes, gives in (("tokens", "rows"), ("rows", "rows"), ("rows", "scores"), ("tokens", "scores")):
            model = Slow(1, takes, gives)
            got = time_words(model, 0.4)
            self.assertAlmostEqual(got["ms"], 1, delta=0.3)
            self.assertEqual(len(got["windows"]), 4)
            self.assertTrue(got["finite"])
            self.assertEqual(model.places[0], (0, START))
            self.assertEqual(model.scored, len(model.places) if gives == "scores" else 0)   # never the scores of a whole prompt
            self.assertEqual({n for _, n in model.places[1:]}, {1})
            self.assertTrue(all(START <= p < 2 * START for p, _ in model.places[1:]))
            self.assertGreater(len(model.places), START + 17)   # so it went round at least once

    def test_a_card_that_gets_warm(self):
        """Every word takes a little longer than the one before. The second half counts. The clock is a toy, so a busy computer changes nothing."""
        now = [0.0]

        def one(i):
            now[0] += (1 + i / 100) / 1e3
        ms, windows = _timed(one, 0.6, clock=lambda: now[0])
        got, (a, b, c, d) = dict(ms=ms, windows=windows), windows
        self.assertLess(b + 0.2, c)
        self.assertAlmostEqual(got["ms"], (c + d) / 2, delta=0.1)
        self.assertGreater(spread(got), 0.5)

    def test_infinite_numbers(self):
        self.assertFalse(time_words(Slow(0, bad=True), 0)["finite"])

    def test_the_guesser(self):
        model = Slow(0.5, "tokens", "scores")
        self.assertAlmostEqual(time_guesses(SmallModel(model), 0.5), 0.5, delta=0.3)
        self.assertEqual({n for _, n in model.places[1:]}, {1})   # every word is read once
        self.assertLessEqual(model.length, 2 * START)


class TestTrial(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "m.gguf")
        write_rows(self.path)
        self.model = Gguf(self.path)
        self.loaded, self.closed = [], []

    def tearDown(self):
        self.model.close()
        self.folder.cleanup()

    def trial(self, role="far", load=None, **more):
        def usual(path, takes, gives, in_ram):
            g = Gguf(path)
            self.loaded.append((g.part(), takes, gives, in_ram, os.stat(path).st_mtime_ns))
            g.close()
            slow = Slow(0.1, takes, gives)
            slow.close = lambda: self.closed.append(1)
            return slow
        return Trial(self.model, sizes(self.model), role, load or usual, lambda: 700, 1000, self.folder.name, 0.01, say=lambda *_: None, **more)

    def test_roles_and_files(self):
        for role, stages in (("far", ((0, 1), (0, 4))), ("last", ((5, 6), (0, 6)))):
            self.loaded.clear()
            with self.trial(role) as attempt:
                points = [attempt(*stage, 0) for stage in stages]
                self.assertEqual(len([f for f in os.listdir(self.folder.name) if "trial" in f]), 1)
            self.assertEqual([x[:3] for x in self.loaded], [((*s, 6), "rows" if s[0] else "tokens", "rows" if role == "far" else "scores") for s in stages])
            self.assertEqual([p["used"] for p in points], [300, 300])
            self.assertEqual(os.listdir(self.folder.name), ["m.gguf"])
        self.assertEqual(len(self.closed), 4)

    def test_the_file_stays_when_only_the_experts_move(self):
        with mock.patch("latarnik.measure.cut", side_effect=lambda g, path, first, end: open(path, "wb").close()) as cut, self.trial(load=lambda *_: Slow(0)) as attempt:
            for stage in ((0, 4, 3), (0, 4, 1), (0, 5, 1)):
                attempt(*stage)
            self.assertEqual(cut.call_count, 2)
        self.assertEqual(os.listdir(self.folder.name), ["m.gguf"])

    def test_trouble(self):
        """Not loaded, and loaded but no room to compute: both are an answer. In both cases nothing stays behind."""
        def no(*_, **__):
            raise RuntimeError("could not create a context")
        with self.trial(load=no) as attempt:
            self.assertEqual((attempt(0, 3, 0)["ms"], attempt(0, 3, 0)["used"]), (0.0, 1000))
        broken = types.SimpleNamespace(takes="tokens", gives="rows", batch=512, words=9, run=no, close=lambda: self.closed.append(1))
        with self.trial(load=lambda *_: broken) as attempt:
            self.assertEqual(attempt(0, 3, 0)["ms"], 0.0)
        self.assertEqual(len(self.closed), 1)
        self.assertEqual(os.listdir(self.folder.name), ["m.gguf"])


class TestMachine(unittest.TestCase):
    def test_free_memory_is_the_smaller_answer(self):
        library = types.SimpleNamespace(find_cards=lambda: [("x", 7000, 8000)])
        for said, want in ((["6500"], 6500), (["7500"], 7000), (["100", "200"], 7000), ([], 7000), (["[N/A]"], 7000)):   # two cards: which one is ours?
            with mock.patch("latarnik.measure.nvidia_smi", lambda query: [[x] for x in said]):
                self.assertEqual(card_mib(library), want)

    def test_nvidia_smi(self):
        answer = types.SimpleNamespace(stdout="15000, RTX\n\n")
        with mock.patch("latarnik.measure.shutil.which", lambda name: name), mock.patch("latarnik.measure.subprocess.run", lambda *a, **k: answer):
            self.assertEqual(nvidia_smi("memory.free,name"), [["15000", "RTX"]])
        with mock.patch("latarnik.measure.shutil.which", lambda name: None):
            self.assertEqual(nvidia_smi("memory.free"), [])

    def test_ram(self):
        self.assertTrue(100 < ram_mib() < 1 << 24)


if __name__ == "__main__":
    unittest.main()
