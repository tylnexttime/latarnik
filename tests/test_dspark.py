"""The draft model DSpark on toys: what goes into it, guessing, taking back, and the line between two machines.

    LATARNIK_ENGINE=FOLDER python -m unittest tests.test_dspark
"""
import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_parts   # the module, not its classes: unittest would run their tests here again
import toy_dspark
from latarnik import wire
from test_parts import ENGINE

BLOCKS = toy_dspark.INPUTS_OF
# The answers of the official llama-server b13880 for the same toys (tests/official_draft.py writes them). After so many words of the text, and the word that
# the big model puts behind them: the three best words for the next place with their shares among the best ten, and how sure the draft model was.
# That last number is known in steps of 0.05 only, and it is the lower end: the server never prints it, but it keeps silent if it is less sure than it must be.
OFFICIAL = {5: (107, [(125, 0.137), (68, 0.125), (103, 0.121)], 0.85),
            62: (77, [(82, 0.181), (15, 0.131), (215, 0.128)], 0.4),
            128: (215, [(147, 0.206), (19, 0.184), (218, 0.114)], 0.55),
            129: (77, [(82, 0.175), (15, 0.149), (215, 0.107)], 0.55),
            300: (263, [(86, 0.169), (228, 0.138), (215, 0.102)], 0.65)}


class Drafting(test_parts.Running):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        toy_dspark.write(cls.path("draft.gguf"))
        cls.files = [cls.path("draft.gguf"), cls.blocks.file("words"), cls.blocks.file("output")]
        whole = cls.load(0, 40, inputs_of=BLOCKS)
        rows, at = [], 0
        for n in [31] * 10 + [20]:
            rows.append(whole.run(cls.text[at:at + n], at)["inputs"])
            at += n
        whole.close()
        cls.rows = np.concatenate(rows)

    def drafter(self, **more):
        from latarnik.dspark import Drafter
        d = Drafter(self.library, self.files, **{**dict(context=512, threads=2), **more})
        self.addCleanup(d.close)
        return d

    def feed(self, d, first, end, size=1000):
        for at in range(first, end, size):
            stop = min(at + size, end)
            d.feed(at, self.text[at:stop], self.rows[at:stop])


@unittest.skipUnless(ENGINE, "needs LATARNIK_ENGINE, the folder with llama.cpp b13880")
class TestInputs(Drafting):
    def test_the_scores_stay_the_same(self):
        for cuts in ((), (20,), (27,)):
            models = self.chain(*cuts)
            last = self.load(models[-1].part.first, 40, inputs_of=BLOCKS)
            self.addCleanup(last.close)
            self.same(self.through(models[:-1] + [last]), self.want)

    def test_they_are_the_mean_of_the_streams(self):
        """What the part before hands on is the truth here, for every word of a batch and not only for the one whose scores are wanted."""
        for cut in BLOCKS:
            a, b = self.chain(cut)
            b.close()
            b = self.load(cut, 40, inputs_of=(cut,))
            self.addCleanup(b.close)
            for at, n in (0, 31), (31, 7), (38, 1), (39, 31), (70, 1):
                out = a.run(self.text[at:at + n], at)
                got, mean = b.run(self.text[at:at + n], at, out)["inputs"], out["rows"].reshape(n, 4, 64).mean(1)
                self.assertLess(np.abs(got - mean).max(), 1e-5)
                self.assertGreater(np.abs(got).max(1).min(), 0.01)
                self.assertGreater(np.abs(out["rows"].reshape(n, 4, 64)[:, 0] - mean).max(), 0.01)   # the control: one stream alone is something else

    def test_one_block_behind_the_other(self):
        alone = []
        for i in BLOCKS:
            whole = self.load(0, 40, inputs_of=(i,))
            alone.append(whole.run(self.text[:31], 0)["inputs"])
            whole.close()
        self.same(self.rows[:31], np.concatenate(alone, axis=1))

    def test_only_the_last_part_shows_them(self):
        for first, end, blocks in (0, 27, (20,)), (27, 40, (26, 38)), (27, 40, (40,)):
            with self.assertRaisesRegex(ValueError, "only the last part"):
                self.load(first, end, inputs_of=blocks)


@unittest.skipUnless(ENGINE, "needs LATARNIK_ENGINE, the folder with llama.cpp b13880")
class TestDrafter(Drafting):
    def scores(self, d, n):
        guess = d.guess(self.text[n])
        self.assertEqual(guess[0], int(d.scores.argmax()))
        self.assertTrue(0 < guess[1] < 1)
        return d.scores

    @staticmethod
    def shares(scores):
        """The three best words, and their shares among the ten best, as llama-server writes them in its log."""
        best = np.argsort(-scores)[:10]
        shares = np.exp(scores[best] - scores[best[0]])
        return list(zip(best[:3], shares / shares.sum()))

    def test_the_official_program_guesses_the_same(self):
        """All the other tests compare the drafter with itself, and they would also pass if it guessed nonsense."""
        d = self.drafter()
        for n, (newest, best, sure) in OFFICIAL.items():
            d.begin()
            self.feed(d, 0, n)
            word, ours = d.guess(newest)
            self.assertEqual((word, [i for i, _ in self.shares(d.scores)]), (best[0][0], [i for i, _ in best]), n)
            for (_, share), (_, official) in zip(self.shares(d.scores), best):
                self.assertAlmostEqual(share, official, delta=0.002)
            self.assertTrue(sure <= ours < sure + 0.05, (n, ours))

    def test_a_guess_that_is_no_number(self):
        d = self.drafter()
        self.feed(d, 0, 40)
        want, view = self.scores(d, 40), d._view
        for dimensions in 2, 1:   # the scores, and how sure it is
            def spoiled(pointer, shape):
                x = view(pointer, shape).copy()
                if len(shape) == dimensions:
                    x.flat[0] = np.nan
                return x
            with mock.patch.object(d, "_view", spoiled), self.assertRaisesRegex(RuntimeError, "not a number"):
                d.guess(self.text[40])
        self.same(self.scores(d, 40), want)

    def test_a_guess_leaves_nothing_behind(self):
        for draft in (None, 1, 3):
            plain, busy = self.drafter(draft=draft), self.drafter(draft=draft)
            for d in plain, busy:
                self.feed(d, 0, 40)
            for n in range(40, 300):   # beyond the window of 128 and the first 256 places
                once = self.scores(busy, n).copy()
                self.same(self.scores(busy, n), once)
                for d in plain, busy:
                    self.feed(d, n, n + 1)
            self.same(self.scores(plain, 300), self.scores(busy, 300))

    def test_the_size_of_the_pieces(self):
        d, want = self.drafter(), None
        for size in 1, 7, 64, 300:
            d.begin()
            self.feed(d, 0, 300, size)
            got = self.scores(d, 300)
            want = got if want is None else want
            self.assertLess(np.abs(got - want).max(), 1e-4)

    def test_it_sees_128_words(self):
        d = self.drafter()
        self.feed(d, 0, 300)
        want = self.scores(d, 300)
        for first, same in (172, True), (173, False):
            self.feed(d, 0, 10)          # an old text. After a gap the drafter begins anew
            self.feed(d, first, 300)
            self.assertEqual(bool(np.abs(self.scores(d, 300) - want).max() < 1e-4), same)

    def test_going_back(self):
        d = self.drafter()
        self.feed(d, 0, 100)
        want = self.scores(d, 100)
        self.feed(d, 100, 150)
        self.feed(d, 90, 100)
        self.assertEqual(d.length, 100)
        self.assertLess(np.abs(self.scores(d, 100) - want).max(), 1e-4)

    def test_after_a_failure_a_new_text_is_clean(self):
        d, plain = self.drafter(batch=16), self.drafter(batch=16)
        self.feed(plain, 0, 100)
        decode, left = d._decode, [3]

        def fail(*x):
            left[0] -= 1
            if not left[0]:
                raise RuntimeError("no more memory")
            decode(*x)
        d._decode = fail
        with self.assertRaisesRegex(RuntimeError, "no more memory"):
            self.feed(d, 0, 64)
        d.begin()
        self.feed(d, 0, 100)
        self.same(self.scores(d, 100), self.scores(plain, 100))

    def test_everything_matters(self):
        """The controls: every input in the wrong order or place gives other scores."""
        d = self.drafter()
        self.feed(d, 0, 100)
        want, rows = self.scores(d, 100), self.rows[:100]
        self.assertNotEqual(d.guess(self.text[100])[1], d.guess(self.text[101] ^ 1)[1])
        for change in (rows.reshape(100, 3, 64)[:, [1, 2, 0]].reshape(100, -1), rows[::-1], np.roll(rows, 1, 0)):
            d.begin()
            d.feed(0, self.text[:100], change)
            self.assertGreater(np.abs(self.scores(d, 100) - want).max(), 0.01)
        d.begin()
        d.feed(1, self.text[:100], rows)   # the same words one place further: only the distances count, so this changes almost nothing
        self.assertLess(np.abs(self.scores(d, 100) - want).max(), 1e-3)

    def test_it_refuses_what_makes_no_sense(self):
        d = self.drafter(context=64)
        bad = self.rows[:2].copy()
        bad[1, 5] = np.nan
        for at, words, rows, why in ((0, [3, 4], bad, "not a number"), (0, [3], self.rows[:2], "expected"), (0, [3], self.rows[:1, :64], "expected"),
                                     (-1, [3], self.rows[:1], "expected"), (64, [3], self.rows[:1], "64 words fit"), (0, [], self.rows[:0], "expected")):
            with self.assertRaisesRegex(ValueError, why):
                d.feed(at, words, rows)
        for word in -1, 264:
            with self.assertRaisesRegex(ValueError, "does not know"):
                d.guess(word)
        self.feed(d, 0, 63)
        self.scores(d, 63)
        self.feed(d, 63, 64)
        with self.assertRaisesRegex(ValueError, "is full"):
            d.guess(3)
        from latarnik.dspark import Drafter
        for files, why in ((self.files[:2], "one of the two tables"), (self.files[::2], "one of the two tables"), ([self.path("no.gguf")], "could not load"),
                           ([self.path("toy-00001-of-00006.gguf")], "could not load|not a DSpark")):
            with self.assertRaisesRegex(RuntimeError, why):
                Drafter(self.library, files)
        with self.assertRaisesRegex(ValueError, "1 to 5"):
            self.drafter(draft=6)


@unittest.skipUnless(ENGINE, "needs LATARNIK_ENGINE, the folder with llama.cpp b13880")
class TestFar(Drafting):
    """The drafter behind a real connection."""

    def serve(self, d, allow="127.0.0.1", seconds=20):
        from latarnik.dspark import describe, drafting_session
        from latarnik.stage import serve
        ready, where, self.said, self.stop = threading.Event(), [], [], time.time() + seconds
        done = threading.Thread(target=serve, args=(d, ("127.0.0.1", 0), allow, seconds), daemon=True,
                                kwargs=dict(about=describe(d), session=drafting_session, say=lambda *x: self.said.append(" ".join(map(str, x))),
                                            ready=lambda a: (where.append(a), ready.set())))
        done.start()
        self.addCleanup(done.join)   # before the model is closed
        ready.wait(5)
        return where[0]

    def far(self, where, **more):
        from latarnik.dspark import FarDrafter
        f = FarDrafter(where, **more)
        self.addCleanup(f.close)
        return f

    def wait(self, what, seconds=5):
        end = time.time() + seconds
        while not what() and time.time() < end:
            time.sleep(0.01)
        self.assertTrue(what())

    def test_the_same_guesses_as_here(self):
        near, f = self.drafter(), self.far(self.serve(self.drafter(), seconds=4), words=264)
        self.assertEqual((f.inputs_of, f.width, f.context, f.ready(), f.take()), (BLOCKS, 192, 512, False, None))
        for text in range(2):   # the second text begins anew
            for at in range(0, 200, 31):
                stop = min(at + 31, 200)
                f.tell(at, self.text[at:stop], self.rows[at:stop], self.text[200] if stop == 200 else None)
                self.assertEqual(f.asked, text * 21 + (stop == 200))   # nothing leaves before the whole prompt is read, and then only the end of it
            near.begin()
            self.feed(near, 72, 200)
            for n in range(200, 220):
                self.assertEqual(f.take(5), near.guess(self.text[n]))
                self.assertTrue(f.ready())
                f.tell(n, [self.text[n]], self.rows[n:n + 1], self.text[n + 1])
                self.feed(near, n, n + 1)
            self.assertEqual(f.take(5)[0], near.guess(self.text[220])[0])
        self.assertEqual((f.asked, f.answered, len(f.trips)), (42, 42, 42))

    def test_any_order_of_telling(self):
        """New texts, longer and shorter ones, gaps, and back to an earlier word: always the same guess as from a drafter beside us with the same words."""
        near, f = self.drafter(), self.far(self.serve(self.drafter(), seconds=6))
        rnd, versions = np.random.default_rng(1), ((self.text, self.rows), (self.text[::-1], self.rows[::-1]))   # what is left of the other text would be wrong rows
        for turn in range(150):
            what = rnd.integers(5) if turn else 0
            if what == 0:     # a new text. Of a long one only the end is sent
                (text, rows), at, n = versions[rnd.integers(2)], 0, rnd.integers(1, 250)
            elif what == 1:   # back, while some of the words were perhaps not sent yet
                at, n = max(at - rnd.integers(1, 30), 0), rnd.integers(1, 40)
            elif what == 2:   # a gap
                text, rows = versions[rnd.integers(2)]
                at, n = at + rnd.integers(1, 20), rnd.integers(1, 40)
            else:
                n = 1
            n = min(n, 320 - at)
            if n < 1:
                at, n = 0, 60
            if what == 2 or n > 128:
                near.begin()
            first = max(at, at + n - 128)
            near.feed(first, text[first:at + n], rows[first:at + n])
            asked = turn % 3 > 0 or n > 60   # no more than the 128 words that are kept until the next question
            f.tell(at, text[at:at + n], rows[at:at + n], text[at + n] if asked else None)
            at += n
            if asked:
                want, got = near.guess(text[at]), f.take(5)
                self.assertEqual(got[0], want[0], turn)
                self.assertAlmostEqual(got[1], want[1], delta=1e-4)
        self.assertFalse(f.gone)

    def test_back_in_a_prompt_that_was_never_sent(self):
        """The drafter may then know fewer words than one beside us, but never the words of another text."""
        near, f = self.drafter(), self.far(self.serve(self.drafter(), seconds=3))
        f.tell(0, self.text[::-1][:300], self.rows[::-1][:300], 3)
        self.assertTrue(f.take(5))
        f.tell(0, self.text[:200], self.rows[:200])
        f.tell(190, self.text[190:191], self.rows[190:191], self.text[191])   # kept were the words 72 to 199
        self.feed(near, 72, 191)
        self.assertEqual(f.take(5), near.guess(self.text[191]))
        f.tell(10, self.text[::-1][:200], self.rows[::-1][:200])              # the same once more, but the drafter still has the words before the 128 that were kept
        f.tell(200, self.text[200:201], self.rows[200:201], self.text[201])   # kept were the words 82 to 209
        near.begin()
        near.feed(82, self.text[::-1][72:190], self.rows[::-1][72:190])
        near.feed(200, self.text[200:201], self.rows[200:201])
        got, want = f.take(5), near.guess(self.text[201])
        self.assertEqual(got[0], want[0])
        self.assertAlmostEqual(got[1], want[1], delta=1e-4)

    def test_an_answer_about_the_text_before(self):
        d, near, texts = self.drafter(), self.drafter(), ((self.text[:41], self.rows[:40]), (self.text[41:82], self.rows[41:81]))
        guess, slow, want = d.guess, threading.Event(), []
        d.guess = lambda word: (slow.wait(5), guess(word))[1]
        f = self.far(self.serve(d, seconds=3))
        for text, rows in texts:   # the same place in two texts, and the first answer comes only after the second question
            near.begin()
            near.feed(0, text[:40], rows)
            want.append(near.guess(text[40]))
            f.tell(0, text[:40], rows, text[40])
            time.sleep(0.1)
        slow.set()
        self.assertNotEqual(want[0][0], want[1][0])
        self.assertEqual(f.take(5), want[1])
        self.assertEqual((f.asked, f.answered), (2, 1))

    def test_an_overtaken_question_gets_an_answer(self):
        """Somebody may wait for it without a limit."""
        d = self.drafter()
        guess, slow = d.guess, threading.Event()
        d.guess = lambda word: (slow.wait(5), guess(word))[1]
        f = self.far(self.serve(d, seconds=3))
        self.addCleanup(slow.set)
        found = [f.guess(self.text[:n + 1], {"inputs": self.rows[0 if n == 40 else n - 1:n]}) for n in (40, 41, 42)]
        self.assertEqual([x.done() for x in found], [True, True, False])
        self.assertEqual([x.result(0) for x in found[:2]], [None, None])
        slow.set()
        self.assertIsNotNone(found[2].result(5))
        found = f.guess(self.text[:44], {"inputs": self.rows[42:43]})
        f.close()
        found.result(1)

    def test_a_text_of_one_word(self):
        """Nothing was computed yet, so there are no rows. That is no reason for the drafter to hang up."""
        f = self.far(self.serve(self.drafter(), seconds=3))
        self.assertIsNone(f.guess(self.text[:1], {"inputs": self.rows[:0]}).result(1))
        f.tell(0, [], self.rows[:0], self.text[0])
        self.assertEqual((f.take(0.5), f.gone, f.asked), (None, False, 0))
        self.assertIsNotNone(f.guess(self.text[:2], {"inputs": self.rows[:1]}).result(5))

    def test_a_busy_visit_ends_on_time(self):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            f, started, n = self.far(self.serve(self.drafter(), seconds=2)), time.time(), 0
            while not f.gone and time.time() - started < 6:
                f.tell(n, self.text[n:n + 1], self.rows[n:n + 1], self.text[n + 1])
                f.take(1)
                n += 1
                time.sleep(0.05)
        self.assertLess(time.time() - started, 4)
        self.assertIn("its time is over (--hours)", said.getvalue())
        self.wait(lambda: any("out of time" in x for x in self.said) and any("guesses," in x for x in self.said))

    def test_a_quiet_visit_ends_for_a_newer_call(self):
        from latarnik import dspark
        with mock.patch.object(dspark, "SILENT", 0.5), contextlib.redirect_stderr(io.StringIO()):
            where = self.serve(self.drafter(), seconds=6)
            old = self.far(where)
            time.sleep(1.5)
            self.assertFalse(old.gone)   # silence alone ends nothing
            started, new = time.time(), self.far(where)
            self.assertLess(time.time() - started, 3)
            new.tell(0, self.text[:40], self.rows[:40], self.text[40])
            self.assertIsNotNone(new.take(5))
            self.wait(lambda: old.gone)
            self.assertTrue(any("a newer call" in x for x in self.said))

    def test_the_report(self):
        """It counts from the last one on, and says when the drafter is gone."""
        f = self.far(self.serve(self.drafter(context=64), seconds=3))
        with contextlib.redirect_stderr(io.StringIO()):
            for length, questions, beyond in (40, 10, 0), (50, 20, 6), (70, 5, 5), (20, 3, 0):
                f.tell(0, self.text[:length], self.rows[:length], self.text[length])
                for n in range(length, length + questions - 1):
                    f.take(5)
                    f.tell(n, self.text[n:n + 1], self.rows[n:n + 1], self.text[n + 1])
                f.take(5)
                asked = questions - beyond
                want = f"the drafter answered {asked} of {asked} questions in time"
                want += ", [0-9]+ ms .middle. after the question" * (asked > 0) + f"; {beyond} more were beyond its --context 64" * (beyond > 0)
                self.assertRegex(f.report(), f"^{want}$")
                self.assertIsNone(f.take())
            f.tell(0, self.text[:20], self.rows[:20], self.text[20])
            f.take(5)
            f._leave("somebody fell over the cable")
        self.assertRegex(f.report(), "^the drafter answered 1 of 1 questions in time, .*; it is gone .somebody fell")
        self.assertRegex(f.report(), "^the drafter answered 0 of 0 questions in time; it is gone .somebody fell")

    def test_the_hook_of_write(self):
        """It is asked with all true words and the rows of those since the last question, and the answer comes later."""
        near, where = self.drafter(), self.serve(self.drafter(), seconds=3)
        f = self.far(where)
        for text in range(2):
            near.begin()
            self.feed(near, 0, 150)
            found = f.guess(self.text[:151], {"inputs": self.rows[:150]})
            for n in range(150, 160):
                self.assertEqual(found.result(5), near.guess(self.text[n])[0])
                found = f.guess(self.text[:n + 2], {"inputs": self.rows[n:n + 1]})
                self.feed(near, n, n + 1)
        f.take(5)
        f.least = 1.1   # so sure is nobody
        self.assertIsNone(f.guess(self.text[:162], {"inputs": self.rows[160:161]}).result(5))
        self.assertIsNotNone(f.take())
        f.close()
        self.assertIsNone(f.guess(self.text[:163], {"inputs": self.rows[161:162]}).result(0))

    def test_a_late_guess_is_thrown_away(self):
        """Nobody takes a guess for a word that is known already."""
        d = self.drafter()
        slow, guess, made = threading.Event(), d.guess, []
        d.guess = lambda word: (made.append(word), slow.wait(5), guess(word))[2]
        f = self.far(self.serve(d, seconds=3))
        f.tell(0, self.text[:40], self.rows[:40], self.text[40])
        self.assertIsNone(f.take(0.1))
        started = time.perf_counter()
        for n in range(40, 50):
            f.tell(n, [self.text[n]], self.rows[n:n + 1], self.text[n + 1])
        self.assertLess(time.perf_counter() - started, 0.5)   # it does not wait for the other side
        time.sleep(0.3)
        slow.set()
        near = self.drafter()
        self.feed(near, 0, 50)
        self.assertEqual(f.take(5)[0], near.guess(self.text[50])[0])
        self.assertLess(f.answered, f.asked)
        self.assertLess(len(made), 6)   # of 11: the drafter does not work on what nobody wants any more
        f.tell(50, self.text[50:51], self.rows[50:51])   # a batch of a prompt: no guess is asked for
        self.assertIsNone(f.take(1))

    def test_the_end_of_the_context(self):
        """The drafter may have been started with less room than this machine has. Then the guesses end, and somebody must say why."""
        f = self.far(self.serve(self.drafter(context=64), seconds=2))
        with contextlib.redirect_stderr(io.StringIO()) as said:
            f.tell(0, self.text[:60], self.rows[:60], self.text[60])
            for n in range(60, 64):
                self.assertIsNotNone(f.take(5), n)
                self.assertEqual(said.getvalue(), "")
                f.tell(n, [self.text[n]], self.rows[n:n + 1], self.text[n + 1])
            self.assertEqual((f.take(0.2), f.gone), (None, False))
            self.assertRegex(said.getvalue(), "room for 64 words only.*larger --context")
            for n in range(64, 80):
                f.tell(n, [self.text[n]], self.rows[n:n + 1], self.text[n + 1])
            f.tell(0, self.text[:40], self.rows[:40], self.text[40])   # a short text fits again
            self.assertIsNotNone(f.take(5))
        self.assertEqual(said.getvalue().count("\n"), 1)

    def test_writing_goes_on_without_it(self):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            f = self.far(self.serve(self.drafter(), seconds=3))
            bad = self.rows[:40].copy()
            bad[3, 3] = np.inf
            f.tell(0, self.text[:40], bad, self.text[40])
            self.assertEqual((f.gone, f.take(5)), (True, None))
            f.tell(40, self.text[40:41], self.rows[40:41], self.text[41])
            door = socket.create_server(("127.0.0.1", 0))
            self.addCleanup(door.close)

            def greet(then):
                def there():
                    guest, _ = door.accept()
                    wire.send(guest, wire.HELLO, 4, 192, 512, self.about.encode().ljust(128, b"\0"))
                    then(guest)
                from latarnik.dspark import describe
                self.about = describe(self.drafter())
                threading.Thread(target=there, daemon=True).start()
                return self.far(door.getsockname())
            f = greet(lambda guest: guest.close())
            f.tell(0, self.text[:40], self.rows[:40], self.text[40])
            self.assertIsNone(f.take(5))
            self.wait(lambda: f.gone)
            f = greet(lambda guest: wire.send(guest, wire.SORRY, payload=b"no more memory".ljust(128, b"\0")))
            self.wait(lambda: f.gone)
            self.assertEqual(f.why, "no more memory")
            keep = []
            self.addCleanup(lambda: [guest.close() for guest in keep])
            f = greet(keep.append)   # it takes the call and then never reads: that must not stop us either
            started = time.perf_counter()
            for _ in range(300):
                f.tell(0, self.text[:128], self.rows[:128], self.text[128])
            self.assertLess(time.perf_counter() - started, 2)
            self.assertEqual((f.gone, f.why), (True, "it does not keep up"))
        self.assertEqual(said.getvalue().count("writing goes on without its guesses"), 4)

    def test_the_wrong_neighbour(self):
        where = self.serve(self.drafter(), seconds=3)
        with self.assertRaisesRegex(RuntimeError, "made for another one"):
            self.far(where, words=129280)
        door = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(door.close)
        for hello in ((wire.HELLO, 3, 31, 512, b"latarnik 0|x|0|20|40"), (wire.BYE, 0, 0, 0, b""), (wire.HELLO, 4, 192, 512, b"latarnik 0.0|drafter|37|264|x")):
            def there():
                with door.accept()[0] as guest:
                    wire.send(guest, *hello[:4], hello[4].ljust(128, b"\0"))
            threading.Thread(target=there, daemon=True).start()
            with self.assertRaisesRegex(RuntimeError, "is no drafter"):
                self.far(door.getsockname())
        f = self.far(where)
        with self.assertRaisesRegex(ValueError, "192 numbers"):
            f.tell(0, [3], self.rows[:1, :64], 4)

    def test_bad_guests(self):
        """Whatever a guest sends, the visit ends and the next one is served."""
        where = self.serve(self.drafter(), seconds=8)

        def told(count=1, position=0, newest=3, op=wire.TELL, rows=None):
            return wire.HEADER.pack(op, 0, 1, position, count) + np.array([newest] + [3] * min(count, 200), np.int32).tobytes() + (self.rows[:1] if rows is None else rows).tobytes()
        nan = np.full((1, 192), np.nan, np.float32)
        for message, sorry in ((told(0), False), (told(129), False), (told(1 << 31), False), (told(position=511), False), (told(op=wire.PART), False), (b"GET / HTTP/1.1\r\n\r\n", False),
                               (told(newest=-1), True), (told(newest=264), True), (told(rows=nan), True)):
            with socket.create_connection(where, 5) as s:
                s.settimeout(5)
                self.assertEqual(wire.HEADER.unpack(wire.receive(s, 16))[:5], (wire.HELLO, 0, 4, 192, 512))
                wire.receive(s, 128)
                s.sendall(message)
                if sorry:
                    self.assertEqual(wire.HEADER.unpack(wire.receive(s, 16))[0], wire.SORRY)
                    self.assertIn(b"number", wire.receive(s, 128))
                try:
                    self.assertEqual(s.recv(1), b"")
                except ConnectionError:
                    pass
        f = self.far(where)
        f.tell(0, self.text[:40], self.rows[:40], self.text[40])
        self.assertIsNotNone(f.take(5))

    def test_the_program(self):
        from latarnik.dspark import FarDrafter
        with socket.socket() as s:   # a free port
            s.bind(("127.0.0.1", 0))
            where = s.getsockname()
        p = subprocess.Popen([sys.executable, "-m", "latarnik", "drafter", *self.files, "--engine", ENGINE, "--processor", "--context", "512", "--listen", f"127.0.0.1:{where[1]}",
                              "--allow", "127.0.0.1", "--hours", "0.02"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        try:
            line = p.stdout.readline()
            self.assertIn("ready on", line)
            f = FarDrafter(where)
            f.tell(0, self.text[:40], self.rows[:40], self.text[40])
            self.assertIsNotNone(f.take(5))
            f.close()
            self.assertIn("1 guesses", p.stdout.readline())
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


@unittest.skipUnless(ENGINE, "needs LATARNIK_ENGINE, the folder with llama.cpp b13880")
class TestWriting(Drafting):
    """Three machines: the first part, the last part, the drafter."""

    def test_the_scores_stay_the_same_and_the_guesses_are_right_ones(self):
        from latarnik.meter import Meter
        from latarnik.part_chain import Here, PartChain, There, write
        a, last = self.load(0, 27, batch=3), self.load(27, 40, batch=3, inputs_of=BLOCKS)
        self.addCleanup(a.close)
        self.addCleanup(last.close)
        far = There(test_parts.TestChain.serve(self, a, seconds=25)[0], self.blocks)
        chain = PartChain([far, Here(last, Meter(self.library, last.part.files))])
        f = TestFar.far(self, TestFar.serve(self, self.drafter(), seconds=25), words=last.words)
        plain, want, heard = [], [], []
        words, _ = write(chain, self.text[:50], 200, on_scores=plain.append)

        def guess(so_far, extra):
            found = f.guess(so_far, extra)
            heard.append((len(so_far), extra["inputs"], found))
            found.result(5)   # so that every guess is in time
            return found
        got, info = write(chain, self.text[:50], 200, on_scores=want.append, guess=guess)
        self.assertEqual(got, words)
        self.same(np.stack(plain), np.stack(want))
        self.assertEqual((info["guessed"], f.answered), (198, 198))
        self.assertGreater(info["taken_back"], 50)
        near, text = self.drafter(), self.text[:50] + words   # the same guesses as from a drafter beside us that is given the text in one piece per word
        for length, rows, found in heard:
            first = length - 1 - len(rows)
            near.feed(first, text[first:length - 1], rows)
            self.assertEqual(found.result(), near.guess(text[length - 1])[0])
        far.close()

    def test_the_program(self):
        ports = []
        for _ in range(2):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                ports.append(s.getsockname()[1])
        machine = ("--engine", ENGINE, "--processor", "--context", "512")
        guard = ("--allow", "127.0.0.1", "--hours", "0.03")
        run = lambda *x: subprocess.Popen([sys.executable, "-m", "latarnik", *map(str, x)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                          cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        there, saved, reports = [], [], []

        def start(*x):
            there.append(run(*x, *machine, *guard))
            lines = [""]
            while "ready on" not in lines[-1]:
                lines.append(there[-1].stdout.readline())
                self.assertTrue(lines[-1], "".join(lines))
        try:
            start("hold", self.path("all"), "0-26", "--engram", self.engram, "--listen", f"127.0.0.1:{ports[0]}")
            start("drafter", *self.files, "--listen", f"127.0.0.1:{ports[1]}")
            drafted = ("--ahead", "1", "--drafter", f"127.0.0.1:{ports[1]}")
            for more in (), drafted, (*drafted, "--least", "1"), drafted:
                if len(saved) == 3:   # the last time with a drafter that has too little room
                    there[-1].kill()
                    there[-1].wait()
                    guard += ("--context", "30")
                    start("drafter", *self.files, "--listen", f"127.0.0.1:{ports[1]}")
                p = run("write", self.path("all"), "--far", f"127.0.0.1:{ports[0]}", "--here", "27-39", "--engram", self.engram, *machine, "--prompt", "Hello", "Again and again",
                        "--words", "40", "--out", self.path("t.json"), *more)
                said = p.communicate(timeout=60)[0]
                self.assertEqual(p.returncode, 0, said)
                with open(self.path("t.json")) as file:
                    saved.append(json.load(file))
                self.assertEqual("CAREFUL: the drafter has room for 30 words only" in said, len(saved) == 4)
                reports.append([(int(got), int(asked), rest) for got, asked, rest in re.findall("the drafter answered ([0-9]+) of ([0-9]+) questions in time(.*)", said)])
            for texts in saved[1:]:
                self.assertEqual([t["checksums"] for t in texts], [t["checksums"] for t in saved[0]])
            self.assertGreater(saved[1][0]["guessed"], saved[2][0]["guessed"])
            self.assertEqual([len(x) for x in reports], [0, 2, 2, 2])
            for got, asked, rest in sum(reports, []):   # of one text each: 40 words have 38 questions
                self.assertTrue(0 <= got <= asked <= 38, reports)
            self.assertTrue(all("beyond" not in rest and asked for _, asked, rest in reports[1] + reports[2]), reports)
            self.assertTrue(all("more were beyond its --context 30" in rest for _, _, rest in reports[3]), reports)
        finally:
            for p in there:
                p.kill()
                p.wait()
                p.stdout.close()


if __name__ == "__main__":
    unittest.main()
