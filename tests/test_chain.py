"""Tests without a graphics card: toy stages whose next word depends on every word before it.

If a stage forgets too little, forgets too much, or mixes two versions of the truth, the text changes at once.
"""
import contextlib
import io
import random
import socket
import threading
import time
import unittest

import numpy as np

from latarnik.__main__ import Printer
from latarnik.far_guess import ABOUT, FarGuesser, guessing_session
from latarnik.guess import Copier
from latarnik.keeper import Chain, generate
from latarnik.stage import serve
from latarnik.wire import GUESS, HEADER, HELLO, HELLO_BYTES, PROTOCOL, ROWS, TELL, TOKENS, label, receive, send

P = 1_000_003


class Toy:
    """Rows carry a running number over all words so far. The last stage turns it into a next word."""
    width, batch, context, words = 4, 64, 4096, 23

    def __init__(self, takes, gives, delay=0.0, seed=0):
        self.takes, self.gives, self.delay, self.random = takes, gives, delay, random.Random(seed)
        self.state, self.length, self.rewinds = [7], 0, 0

    def rewind(self, position):
        if position < self.length:
            self.rewinds += 1
            self.length = position
            del self.state[position + 1:]

    def run(self, x, position, last_only=False):
        self.rewind(position)
        if position != self.length:
            raise ValueError(f"gap: {position} after {self.length}")
        if self.delay:
            time.sleep(self.random.random() * self.delay)
        out = []
        for i, item in enumerate(x):
            value = int(item) if self.takes == "tokens" else int(item[0])
            if self.takes == "rows" and int(item[1]) != position + i:
                raise ValueError("a row for another position")
            self.state.append((self.state[-1] * 31 + value + 1) % P)
            out.append(self.state[-1])
        self.length += len(x)
        if self.gives == "rows":
            return np.array([[s, position + i, 0, 0] for i, s in enumerate(out)], np.float32)
        scores = np.zeros((len(x), self.words), np.float32)
        scores[np.arange(len(x)), [self.word(s) for s in out]] = 1
        return scores[-1:] if last_only else scores

    def word(self, state):
        return state % 5 if state % 7 else state % self.words   # few words, so that text repeats and copying happens

    def ends(self, word):
        return False


class HalfRight:
    """Guesses what the chain will say, and is wrong now and then."""

    def __init__(self, truth, seed, rate):
        self.truth, self.random, self.rate = truth, random.Random(seed), rate

    def guess(self, words):
        right = self.truth(words)
        return (right if self.random.random() < self.rate else (right + 1) % 5), self.random.random() * 3


class SmallToy:
    """A whole toy model that is wrong now and then, for a guesser on another machine."""
    batch, context, words = 64, 4096, 23

    def __init__(self, stages, seed, rate, delay=0.0):
        self.toys, self.random, self.rate, self.delay = toys(stages), random.Random(seed), rate, delay

    def rewind(self, position):
        for toy in self.toys:
            toy.rewind(position)

    def run(self, x, position, last_only=False):
        time.sleep(self.random.random() * self.delay)
        for toy in self.toys[:-1]:
            x = toy.run(x, position)
        scores = self.toys[-1].run(x, position, last_only=True) * self.random.random() * 3
        return scores if self.random.random() < self.rate else np.roll(scores, 1, axis=1)


def start(model, session=None, say=lambda *_: None, seconds=60):
    got, known = threading.Event(), []
    threading.Thread(target=serve, args=(model, ("127.0.0.1", 0), "127.0.0.1", seconds), daemon=True,
                     kwargs=dict(about="toy", session=session, say=say, ready=lambda a: (known.append(a), got.set()))).start()
    got.wait(5)
    return known[0]


def plain(stages, prompt, count):
    """The same words, one at a time, without any network."""
    words = list(prompt)
    x = words
    for _ in range(count):
        at = len(words) - len(x)
        for s in stages:
            x = s.run(x, at, last_only=True) if s.gives == "scores" else s.run(x, at)
        words.append(int(x[0].argmax()))
        x = words[-1:]
    return words[len(prompt):]


def toys(stages, delay=0.0, seed=0):
    kinds = [("tokens", "rows")] + [("rows", "rows")] * (stages - 2) + [("rows", "scores")]
    return [Toy(a, b, delay, seed + i) for i, (a, b) in enumerate(kinds)]


class TestChain(unittest.TestCase):
    def check(self, stages, delay, seed, **settings):
        rnd = random.Random(seed)
        prompt = [rnd.randrange(23) for _ in range(rnd.choice((1, 5, 63, 64, 65, 200)))]
        want = plain(toys(stages), prompt, 150)
        far = toys(stages, delay, seed)
        last = far.pop()
        chain = Chain([start(m) for m in far], last, 4096)

        def truth(words):
            return plain(toys(stages), words, 1)[0]
        small = HalfRight(truth, seed, settings.pop("rate")) if "rate" in settings else None
        try:
            for _ in range(2):   # twice: nothing may survive from the first text
                got, info = generate(chain, prompt, 150, small=small, **settings)
                self.assertEqual(got, want)
        finally:
            chain.close()
        return info

    def test_plain(self):
        for stages in (2, 3, 4):
            self.check(stages, 0, stages, copy=0)

    def test_copying(self):
        info = self.check(2, 0.002, 1, copy=24, shortest=2, longest=4)
        self.assertGreater(info["copied"], 0)

    def test_guessing_right_and_wrong(self):
        for seed in range(12):
            stages = 2 + seed % 3
            self.check(stages, 0.002, seed, rate=(0.95, 0.6, 0.1)[seed % 3], ahead=1 + seed % 6, sure=seed % 2, copy=(0, 8, 24)[seed % 3], shortest=2, longest=4)

    def far(self, stages, seed, small, after=None, delay=0.002, turns=2, **settings):
        """Like check, with the guesser on a line of its own."""
        rnd = random.Random(seed)
        far = toys(stages, delay, seed)
        last = far.pop()
        chain, guesser = Chain([start(m) for m in far], last, 4096), FarGuesser(start(small, guessing_session))
        infos = []
        try:
            for turn in range(turns):   # nothing may survive from the text before
                prompt = [rnd.randrange(23) for _ in range(rnd.choice((1, 5, 63, 64, 65, 200)))]
                want = plain(toys(stages), prompt, 150)
                seen = []
                got, info = generate(chain, prompt, 150, small=guesser, on_word=lambda w: (seen.append(w), after and after(guesser, turn, len(seen))), **settings)
                self.assertEqual(got, want)
                infos.append(info)
        finally:
            chain.close()
            guesser.close()
        return infos

    def test_a_far_guesser(self):
        for seed in range(6):
            rate = (0.95, 0.6, 0.1)[seed % 3]
            infos = self.far(2 + seed % 3, seed, SmallToy(2 + seed % 3, seed, rate, (0, 0.002)[seed // 3]), ahead=1 + seed % 6, sure=seed % 2, copy=(0, 8, 24)[seed % 3], shortest=2, longest=4)
            self.assertTrue(all(i["guessed"] for i in infos), infos)
            self.assertTrue(rate < 0.9 or all(i["right"] for i in infos), infos)

    def test_a_good_far_guesser_is_used_nearly_always(self):
        for info in self.far(2, 3, SmallToy(2, 3, 1.0), delay=0.02, copy=0, ahead=4, sure=0):
            self.assertGreater(info["right"], 120)
            self.assertEqual(info["wrong"], 0)

    def test_the_text_goes_on_when_the_far_guesser_dies(self):
        def die(guesser, turn, seen):
            if turn == 1 and seen == 40:
                guesser.link.shutdown(socket.SHUT_RDWR)
        infos = self.far(2, 4, SmallToy(2, 4, 0.9), after=die, copy=0, turns=3)
        self.assertGreater(infos[0]["guessed"], 60)
        self.assertEqual(infos[2]["guessed"], 0)

    def test_a_far_guesser_does_not_remember_the_last_text(self):
        """The same question twice: the second time it must think again, word by word. It once handed over the whole old answer."""
        ask = lambda version, known, position, words: HEADER.pack(TELL, 3, version, position, len(words)) + ABOUT.pack(known, 0.0) + np.array(words, np.int32).tobytes()
        prompt = [5, 6, 7, 8]
        with socket.create_connection(start(SmallToy(2, 1, 1.0), guessing_session), timeout=5) as s:
            s.settimeout(5)
            receive(s, HEADER.size + HELLO_BYTES)
            for version in (1, 2):
                s.sendall(ask(version, 4, 0, prompt))
                for place in (4, 5, 6):
                    op, _, got, position, count = HEADER.unpack(receive(s, HEADER.size))
                    self.assertEqual((op, got, position, count), (GUESS, version, place, 1))
                    receive(s, 4)

    def test_a_far_guesser_reads_the_same_question_again(self):
        """Or it would look faster the second time than it is for anybody who asks once."""
        small, read = SmallToy(2, 1, 1.0), []
        run = small.run
        small.run = lambda x, position, last_only=False: (read.append((position, len(x))), run(x, position, last_only))[1]
        with socket.create_connection(start(small, guessing_session), timeout=5) as s:
            receive(s, HEADER.size + HELLO_BYTES)
            for version in (1, 2):
                s.sendall(HEADER.pack(TELL, 1, version, 0, 4) + ABOUT.pack(4, 0.0) + np.array([5, 6, 7, 8], np.int32).tobytes())
                receive(s, HEADER.size + 4)
        self.assertEqual(read, [(0, 4), (0, 4)])

    def test_a_text_without_words_ends_the_visit_and_not_the_guesser(self):
        """One such message, and the guesser once refused all its later visitors until somebody started it again."""
        door = start(SmallToy(2, 1, 1.0), guessing_session)
        for version in (0, 1):
            with socket.create_connection(door, timeout=5) as s:
                receive(s, HEADER.size + HELLO_BYTES)
                s.sendall(HEADER.pack(TELL, 3, version, 0, 0) + ABOUT.pack(0, 0.0))
                try:
                    self.assertEqual(s.recv(1), b"")
                except ConnectionResetError:
                    pass
            with socket.create_connection(door, timeout=5) as s:   # the next guest is served as if nothing had happened
                receive(s, HEADER.size + HELLO_BYTES)
                s.sendall(HEADER.pack(TELL, 3, 1, 0, 4) + ABOUT.pack(4, 0.0) + np.array([5, 6, 7, 8], np.int32).tobytes())
                self.assertEqual(HEADER.unpack(receive(s, HEADER.size)), (GUESS, 0, 1, 4, 1))

    def test_the_end_of_a_good_run_is_no_fault_in_the_guessers_window(self):
        window = []
        door = start(SmallToy(2, 1, 1.0, 0.004), guessing_session, window.append)
        for visit in range(8):
            guesser = FarGuesser(door)
            guesser.tell(4, 0, [5, 6, 7, 8], ahead=400, sure=0)
            time.sleep(0.01 + visit / 1000)   # it is in the middle of its guesses
            self.assertFalse(guesser.gone)
            guesser.close()
        self.assertEqual(len([line for line in window if line.startswith("visit: ")]), 8, window)
        self.assertEqual([line for line in window if "the visit ended" in line], [])

    def test_a_guesser_that_sends_words_that_do_not_exist(self):
        """It is dropped like one that went away. A real stage would stop over such a word, and the text with it."""
        for wrong in (1_000_000_000, 23, -1):
            door = socket.create_server(("127.0.0.1", 0))
            self.addCleanup(door.close)

            def session(wrong=wrong, door=door):
                guest, _ = door.accept()
                with guest:
                    send(guest, HELLO, PROTOCOL, 0, 0, b"toy".ljust(HELLO_BYTES, b"\0"))
                    _, _, version, _, count = HEADER.unpack(receive(guest, HEADER.size))
                    receive(guest, ABOUT.size + 4 * count)
                    send(guest, GUESS, version, count, 1, np.array([wrong], np.int32).tobytes())
                    try:
                        while guest.recv(4096):
                            pass
                    except OSError:
                        pass
            threading.Thread(target=session, daemon=True).start()
            guesser, far = FarGuesser(door.getsockname()), toys(2, 0.002)
            guesser.words, last = 23, far.pop()
            chain = Chain([start(far[0])], last, 4096)
            words, info = generate(chain, [1, 2, 3], 30, small=guesser, copy=0)
            self.assertEqual((words, info["guessed"], guesser.gone), (plain(toys(2), [1, 2, 3], 30), 0, True))
            chain.close()
            guesser.close()

    def test_a_far_machine_cannot_steer_the_terminal(self):
        one, two = socket.socketpair()
        with one, two:
            one.sendall(b"latarnik 9|\x1b]0;owned\x07\x1b[2J\n\xff|end".ljust(HELLO_BYTES, b"\0"))
            self.assertEqual(label(two), "latarnik 9|?]0;owned??[2J??|end")

    def test_a_far_guesser_hangs_up_on_nonsense(self):
        good = ABOUT.pack(1, 1.0) + b"\1\0\0\0"
        for op, position, count, payload in ((TELL, 0, 5000, b""), (TELL, 9, 1, good), (TOKENS, 0, 1, b"\0" * 4), (99, 0, 1, b""), (TELL, 0, 1, ABOUT.pack(50, 1.0) + b"\1\0\0\0")):
            with socket.create_connection(start(SmallToy(2, 1, 1.0), guessing_session), timeout=5) as s:
                receive(s, HEADER.size + HELLO_BYTES)
                s.sendall(HEADER.pack(op, 3, 1, position, count) + payload)
                s.settimeout(5)
                try:
                    self.assertEqual(s.recv(1), b"")
                except ConnectionResetError:
                    pass

    def test_strangers_cannot_keep_the_owner_waiting(self):
        """A colleague found this: strangers stayed in the queue during a visit, and two of them locked the owner out."""
        where = start(Toy("tokens", "rows"))
        knock = lambda source: socket.create_connection(where, timeout=5, source_address=(source, 0))
        with knock("127.0.0.1") as first:
            receive(first, HEADER.size + HELLO_BYTES)
            for _ in range(12):   # during the visit
                with knock("127.0.0.2") as stranger:
                    stranger.settimeout(5)
                    try:
                        self.assertEqual(stranger.recv(1), b"")   # closed at once, without a word
                    except ConnectionResetError:
                        pass
            with knock("127.0.0.1") as second:
                second.settimeout(0.5)
                self.assertRaises(socket.timeout, second.recv, 1)   # one visit at a time
                first.close()
                second.settimeout(5)
                self.assertEqual(len(receive(second, HEADER.size + HELLO_BYTES)), HEADER.size + HELLO_BYTES)

    def test_settings_at_their_limits(self):
        for settings in (dict(copy=1000, shortest=2), dict(copy=24, shortest=12), dict(copy=64, shortest=1, longest=1)):
            self.check(2, 0, 5, **settings)

    def test_every_stage_reports_its_own_time(self):
        """The planner compares these times with its plan, so they must belong to the right stage."""
        class Slow(Toy):
            def run(self, *a, **k):
                end = time.perf_counter() + self.ms / 1e3
                result = super().run(*a, **k)
                while time.perf_counter() < end:   # sleeping is not exact enough
                    pass
                return result
        for times in ((5, 2), (5, 3, 2), (2, 6, 4)):
            kinds = [("tokens", "rows")] + [("rows", "rows")] * (len(times) - 2) + [("rows", "scores")]
            stages = [Slow(*kind) for kind in kinds]
            for stage, ms in zip(stages, times):
                stage.ms = ms
            last = stages.pop()
            chain = Chain([start(s) for s in stages], last, 4096)
            for _ in range(2):   # the second text starts counting from zero
                words, info = generate(chain, [1] * 200, 80, copy=0)
                self.assertEqual(info["passes"], len(words) - 1)
                self.assertEqual([n for n, _ in info["stages"]], [79] * len(stages))
                for ms, (_, got) in zip(times, info["stages"]):
                    self.assertAlmostEqual(got, ms, delta=0.9)
                self.assertAlmostEqual(1e3 * info["checking"] / info["passes"], times[-1], delta=0.9)
            chain.close()

    def test_it_says_no_when_the_text_does_not_fit(self):
        far = toys(2)
        last = far.pop()
        chain = Chain([start(far[0])], last, 100)
        with self.assertRaises(ValueError):
            generate(chain, [1] * 60, 60)
        chain.close()


class TestStage(unittest.TestCase):
    def test_nonsense_does_not_stop_a_stage(self):
        model = Toy("tokens", "rows")
        address = start(model)
        nonsense = (b"GET / HTTP/1.1\r\n\r\n", HEADER.pack(TOKENS, 0, 1, 0, 0), HEADER.pack(TOKENS, 0, 1, 0, 0xFFFFFFFF),
                    HEADER.pack(TOKENS, 0, 1, 0, 65) + b"\0" * 260, HEADER.pack(TOKENS, 0, 1, 5000, 1) + b"\0" * 4,
                    HEADER.pack(TOKENS, 0, 1, 50, 1) + b"\0" * 4, HEADER.pack(ROWS, 0, 1, 0, 1) + b"\0" * 16,
                    HEADER.pack(99, 0, 0, 0, 0), HEADER.pack(TOKENS, 0, 1, 0, 9) + b"\0" * 7)
        for message in nonsense:
            with socket.create_connection(address, timeout=5) as s:
                receive(s, HEADER.size + HELLO_BYTES)
                s.settimeout(5)
                try:
                    s.sendall(message)
                    s.shutdown(socket.SHUT_WR)
                    while s.recv(4096):   # until the stage hangs up
                        pass
                except ConnectionError:   # hanging up hard is fine too
                    pass
        chain = Chain([address], Toy("rows", "scores"), 4096)
        self.assertEqual(generate(chain, [1, 2, 3], 20, copy=0)[0], plain(toys(2), [1, 2, 3], 20))
        chain.close()

    def test_nothing_of_a_text_is_left_for_the_next_guest(self):
        model = Toy("tokens", "rows")
        address = start(model)
        chain = Chain([address], Toy("rows", "scores"), 4096)
        generate(chain, [1, 2, 3], 5)
        chain.close()
        for _ in range(100):
            if not model.length:
                break
            time.sleep(0.05)
        self.assertEqual(model.length, 0)

    def test_a_stranger_gets_nothing(self):
        got, known = threading.Event(), []
        threading.Thread(target=serve, args=(Toy("tokens", "rows"), ("127.0.0.1", 0), "192.0.2.1", 20), daemon=True,
                         kwargs=dict(say=lambda *_: None, ready=lambda a: (known.append(a), got.set()))).start()
        got.wait(5)
        with socket.create_connection(known[0], timeout=5) as s:
            try:
                self.assertEqual(s.recv(1), b"")
            except ConnectionError:
                pass

    def test_it_keeps_its_time(self):
        done = threading.Event()
        threading.Thread(target=lambda: (serve(Toy("tokens", "rows"), ("127.0.0.1", 0), "127.0.0.1", 1, say=lambda *_: None), done.set()), daemon=True).start()
        self.assertTrue(done.wait(4))

    def test_it_keeps_its_time_with_a_busy_guest_too(self):
        """One who is never quiet for half a second."""
        words = np.array([5], np.int32).tobytes()
        for session, message in ((None, lambda n: HEADER.pack(TOKENS, 0, 1, n, 1) + words),
                                 (guessing_session, lambda n: HEADER.pack(TELL, 1, n + 1, n, 1) + ABOUT.pack(n + 1, 1.0) + words)):
            with socket.create_connection(start(Toy("tokens", "scores" if session else "rows"), session, seconds=2), timeout=5) as s:
                receive(s, HEADER.size + HELLO_BYTES)
                started, n = time.time(), 0
                with self.assertRaises((ConnectionError, EOFError)):
                    while time.time() - started < 6:
                        s.sendall(message(n))
                        _, _, _, _, count = HEADER.unpack(receive(s, HEADER.size))
                        receive(s, 4 * count if session else 4 * 4 * count)
                        n += 1
                        time.sleep(0.02)
                self.assertLess(time.time() - started, 4)

    def test_a_lost_stage_is_noticed(self):
        far = toys(2)
        last = far.pop()
        far[0].run = lambda *a, **k: 1 / 0
        chain = Chain([start(far[0])], last, 4096)
        began = time.time()
        with self.assertRaises(EOFError):
            generate(chain, [1, 2, 3], 10)
        self.assertLess(time.time() - began, 5)   # at once, and not after the last of our patience
        chain.close()


class TestPrinter(unittest.TestCase):
    def test_spaces_and_split_characters_survive(self):
        vocabulary = {1: b" A", 2: b" light", 3: b"house", 4: b" \xc5", 5: b"\x82", 6: b"d\xc5\xba", 7: b"."}

        def text(tokens):   # like llama.cpp with add_space_prefix: the first space of every call is lost
            return b"".join(vocabulary[t] for t in tokens).decode(errors="replace").removeprefix(" ")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            show = Printer(text, [7])
            for token in (1, 2, 3, 4, 5, 6, 7):
                show(token)
        self.assertEqual(out.getvalue(), " A lighthouse \u0142d\u017a.")


class TestCopier(unittest.TestCase):
    def test_it_continues_what_stood_before(self):
        words = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]
        c = Copier(2, 4)
        c.learn(words, len(words))
        self.assertEqual(c.guess(words, 3), [4, 5, 6])

    def test_short_patterns(self):
        for period in (1, 2, 5, 40):
            words = [i % period for i in range(80)]
            c = Copier(4, 8)
            c.learn(words, 50)
            c.learn(words, len(words))
            self.assertEqual(c.guess(words, 24), [(80 + i) % period for i in range(24)], f"period {period}")

    def test_it_is_silent_when_nothing_repeats(self):
        c = Copier(2, 4)
        c.learn([1, 2, 3, 4], 4)
        self.assertEqual(c.guess([1, 2, 3, 4], 5), [])


if __name__ == "__main__":
    unittest.main()
