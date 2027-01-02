"""The chain for models with side doors: one text at a time, always the word with the best score.

The coordinator holds the last part and opens all connections. For every batch it asks the parts in turn and carries the things
from one to the next. A part may also be on this machine, so one computer can run all of them.

If the first part is on another machine, it need not wait for the others. While they compute a batch, it already has the next one of the
prompt. When the text is written, the next word is not known yet, so there it can only get a guess: one word, in a batch of its own, because
its memory can take back only words of the last batch, and because batches of another size would round differently. The parts after it
compute nothing but the truth. So the scores are the same as without guesses, to the last bit.

On the wire a batch is the 16-byte header of wire.py, its tokens, and then for every thing that the part needs, in an order that
both sides know: how many numbers per word, and the numbers. The answer has the same form, with the cost in place of the tokens, and a checksum of
all words that this part has in its memory. If the parts do not agree on the words, nobody uses the scores.
"""
import queue
import select
import socket
import struct
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future

import numpy as np

from . import __version__, code
from .doors import same_build
from .meter import Cost
from .wire import BYE, HEADER, HELLO, HELLO_BYTES, PART, SORRY, THINGS, label, receive, send, tune

PROTOCOL = 5
WIDTH, MARK, COST = struct.Struct("<I"), struct.Struct("<I"), struct.Struct("<fQQII")
PATIENCE = 900   # seconds for one answer: the first batch of a text may read 50 GB from a disk
GREETING = 120   # seconds for the first word of a part: it may still compute a batch for a call that was broken off
ON_THE_WAY = 4   # so many batches of a prompt may be at the first part or on the way: as many as its tray holds
SILENT = 10      # after so many quiet seconds a visit ends if the next guest is at the door. Only one address may come in, so it is the same one


def pack(things, names):
    return b"".join(WIDTH.pack(things[name].shape[1]) + things[name].tobytes() for name in names)


def unpack(sock, count, names, known):
    """The things for `count` words. Every size is checked before anything is read."""
    out = {}
    for name in names:
        thing, (width,) = known[name], WIDTH.unpack(receive(sock, WIDTH.size))
        if not (width == thing.width or not thing.fixed and 0 < width < thing.width):
            raise ValueError(f"{width} numbers of `{name}` for every word, and {thing.width} were expected")
        out[name] = np.frombuffer(receive(sock, 4 * width * count), thing.kind).reshape(count, width)
    return out


def given(part):
    """The names of what a part hands on, in the order in which they travel."""
    return [name for name in part.doors.things if name in part.doors.gives]


def describe(model):
    part = model.part
    return f"latarnik {__version__}|{part.source}|{part.first}|{part.end}|{part.total}|{model.library.name}|{code()}"


def session(meter):
    """What one visit looks like, for stage.serve: that has the doorkeeper, the one address, the time limit and the clean floor afterwards."""
    def visit(model, guest, end, idle, about, say):
        part, things = model.part, model.doors.things
        work, newest, gone = queue.Queue(ON_THE_WAY), [0], threading.Event()

        def put(item):
            while not gone.is_set():
                try:
                    return work.put(item, timeout=1)
                except queue.Full:
                    pass

        def read():   # apart from the computing, so that we learn of a newer truth while we work
            why = ""
            try:
                while True:
                    op, _, epoch, position, count = HEADER.unpack(receive(guest, HEADER.size))
                    if op == BYE:
                        break
                    if op != PART or not 1 <= count <= model.batch or position + count > model.context:
                        why = f"a message that makes no sense here: operation {op}, count {count}, position {position}"
                        break
                    words = np.frombuffer(receive(guest, 4 * count), np.int32).tolist()
                    came = unpack(guest, count, part.doors.needs, things)
                    newest[0] = max(newest[0], epoch)
                    put((epoch, position, words, came))
            except (EOFError, OSError, MemoryError, ValueError) as problem:
                why = repr(problem)
            put((None, 0, why, None))

        threading.Thread(target=read, daemon=True).start()
        batches, seconds, quiet = 0, 0.0, time.time()
        try:
            send(guest, HELLO, PROTOCOL, model.batch, model.context, about.encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"), note=model.words_back)
            while True:
                if time.time() > end:   # asked before every batch, because a busy guest never leaves the tray empty
                    return say("the visit is over: out of time")
                try:
                    epoch, position, words, came = work.get(timeout=0.5)
                except queue.Empty:
                    if time.time() - quiet > SILENT and not model.waiting.empty():   # after a pulled cable the old connection may not end by itself
                        return say("the visit is over: a newer call from the same address")
                    if time.time() - quiet > idle:
                        return say("the visit is over: out of time")
                    continue
                if epoch is None:
                    return words and say(f"the visit ended: {words}")
                if epoch < newest[0]:
                    continue
                try:
                    out = model.run(words, position, came)
                except Exception as problem:   # the other side should not have to guess why
                    send(guest, SORRY, epoch, position, 0, str(problem).encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"))
                    time.sleep(0.2)   # let him hear it: if we hang up while he sends the next batch, his system throws away what he has not read
                    raise
                batches, seconds, quiet = batches + 1, seconds + model.seconds, time.time()
                send(guest, THINGS, epoch, position, len(words), COST.pack(*meter.cost(model.seconds)) + MARK.pack(model.mark) + pack(out, given(part)))
        finally:
            gone.set()
            say(f"visit: {batches} batches, {seconds:.1f} s of work")
    return visit


class Here:
    """A part on this machine."""

    def __init__(self, model, meter, name="here"):
        self.model, self.meter, self.name, self.part, self.cost = model, meter, name, model.part, None
        self.batch, self.context = model.batch, model.context

    def run(self, epoch, words, position, came):
        out = self.model.run(words, position, came)
        self.cost, self.mark = self.meter.cost(self.model.seconds), self.model.mark
        return out

    def close(self):
        self.model.close()


class There:
    """A part on another machine."""

    def __init__(self, address, folder, patience=PATIENCE, build=None):
        """build: the name of our own llama.cpp. The other side must have the same one, because the doors are known for one release only."""
        self.name, self.cost, self.useless = f"{address[0]}:{address[1]}", None, 0
        self.link = socket.create_connection(address, timeout=20)
        self.link.settimeout(GREETING)
        hint = threading.Timer(5, print, (f"{self.name} took the call but says nothing yet. It may be busy with an earlier one: waiting up to {GREETING} s",), dict(file=sys.stderr))
        hint.daemon = True
        hint.start()
        try:
            self._meet(folder, build)
        except socket.timeout:
            self.link.close()
            raise RuntimeError(f"{self.name} took the call and said nothing for {GREETING} s. Stop `latarnik hold` there with Ctrl+C and start it again") from None
        except BaseException:
            self.link.close()
            raise
        finally:
            hint.cancel()
        self.link.settimeout(patience)
        self.patience, self.answers, self.end = patience, queue.SimpleQueue(), None
        self.free = self.arrived = 0.0   # about the last answer: since when the other side had nothing else to do, and when it came
        threading.Thread(target=self._listen, daemon=True).start()

    def _meet(self, folder, build):
        """Who is there? It must hold a part of this very model, and be the same program with the same library."""
        from .parts import Part
        tune(self.link)
        op, self.words_back, protocol, self.batch, self.context = HEADER.unpack(receive(self.link, HEADER.size))
        if op != HELLO:
            raise RuntimeError(f"{self.name} is not a part of a model: it does not greet")
        about = label(self.link)
        version, *more = about.split("|")
        if protocol != PROTOCOL or version != f"latarnik {__version__}":
            raise RuntimeError(f"{self.name} runs {version}, or holds something else than blocks with side doors, and here is latarnik {__version__}.\n"
                               "Copy the program there again, and start `latarnik hold` again")
        try:
            source, first, end, total, library, program = more
            first, end, total = int(first), int(end), int(total)
        except ValueError:
            raise RuntimeError(f"{self.name} says something strange about itself: {about!r}") from None
        if not 1 <= self.batch <= 31 or self.context < 1:
            raise RuntimeError(f"{self.name} takes {self.batch} words at once in a context of {self.context}: that cannot be")
        if build and not same_build(build, library):
            raise RuntimeError(f"{self.name} runs another llama.cpp ({library}) than this machine ({build})")
        if program != code():
            print(f"CAREFUL: {self.name} has version {__version__} like this machine, but not the same files ({program} there, {code()} here).\n"
                  "If you changed the program, copy it there and start `latarnik hold` again.", file=sys.stderr)
        if source != folder.source.decode() or total != folder.total or not 0 <= first < end <= total:
            raise RuntimeError(f"{self.name} holds blocks {first} to {end - 1} of model {source}, and this is {folder.source.decode()}")
        self.part = Part([], first, end, total, source, folder.doors(first, end))

    def _listen(self):
        """Take every answer as soon as it comes, also while this machine computes. Long answers that nobody takes fill the road, and after 40 s Linux
        gives up such a connection. And if the other side says why it cannot go on, the system forgets its words as soon as we send something more."""
        try:
            while True:
                select.select([self.link], [], [])   # between two texts this may take hours
                op, _, epoch, position, count = HEADER.unpack(receive(self.link, HEADER.size))
                if op == SORRY:
                    self.answers.put(RuntimeError(f"{self.name} could not do it: {label(self.link)}"))
                    continue
                if op != THINGS or not 1 <= count <= self.batch:
                    raise RuntimeError(f"{self.name} answered something that nobody asked")
                cost, (mark,) = Cost(*COST.unpack(receive(self.link, COST.size))), MARK.unpack(receive(self.link, MARK.size))
                self.answers.put(((epoch, position, count), cost, mark, unpack(self.link, count, given(self.part), self.part.doors.things), time.perf_counter()))
        except Exception as problem:
            self.end = problem
            self.answers.put(None)

    def post(self, epoch, words, position, came):
        """Send a batch and do not wait for it."""
        try:
            send(self.link, PART, epoch, position, len(words), np.array(words, np.int32).tobytes() + pack(came, self.part.doors.needs))
        except socket.timeout:
            raise EOFError(f"{self.name} took nothing for {self.patience:.0f} s") from None
        except OSError:   # `collect` will say so. Before that it may still find answers, and a word about what went wrong there
            pass

    def collect(self, epoch, position, count):
        """The answer to this batch. Answers of an older epoch come from guesses that were wrong: nobody needs them. If the other side
        knew in time that a guess was wrong, it did not compute it, and no answer comes."""
        while True:
            try:
                answer = self.answers.get(timeout=self.patience)
            except queue.Empty:
                raise EOFError(f"no answer from {self.name} for {self.patience:.0f} s") from None
            if answer is None:
                self.answers.put(None)   # whoever asks again shall not wait for nothing
                if isinstance(self.end, (EOFError, OSError)):
                    raise EOFError(f"{self.name} went away; its own window says why") from self.end
                raise self.end
            if isinstance(answer, RuntimeError):
                raise answer
            self.free, (what, self.cost, self.mark, things, self.arrived) = self.arrived, answer
            self.free = min(self.free, self.arrived - self.cost.ms / 1e3)   # the answer before may have been on its way for a while
            if what == (epoch, position, count):
                return things
            if what[0] >= epoch:
                raise RuntimeError(f"{self.name} answered something that nobody asked")
            self.useless += 1

    def run(self, epoch, words, position, came):
        self.post(epoch, words, position, came)
        return self.collect(epoch, position, len(words))

    def close(self):
        try:
            send(self.link, BYE)
            self.link.shutdown(socket.SHUT_RDWR)   # wakes our listener
        except OSError:
            pass
        self.link.close()


def without_mix(things):
    """The control of every comparison: as if nobody knew of the four weights. llama.cpp would then take the first stream alone."""
    if "mix" in things:
        things = {**things, "mix": np.zeros_like(things["mix"])}
        things["mix"][:, 0] = 1
    return things


class PartChain:
    """All parts of one model, in order."""

    def __init__(self, parts, lines=None):
        at = 0
        for p in parts:
            if p.part.first != at:
                raise RuntimeError(f"{p.name} holds blocks {p.part.first} to {p.part.end - 1}, and block {at} should come next")
            at = p.part.end
        if at != parts[-1].part.total:
            raise RuntimeError(f"the parts end before block {at}, and the model has {parts[-1].part.total}")
        self.parts, self.lines, self.epoch, self.length, self.text = parts, lines, 0, 0, 0   # length: of the text that was sent, with a guess
        self.waiting = deque()   # what was sent and not finished yet: (epoch, words, position, when)
        self.extra = None        # what the last part handed out besides the scores, by name, for all words of the last `read` or `run`
        self.history = []    # of the present text: (words in the batch, name of the machine, milliseconds with the way there and back, cost)
        self.batch, self.context = min(p.batch for p in parts), min(p.context for p in parts)
        self.change = None   # for controls: a function that spoils the things on their way

    def send(self, words, position):
        """Give these words to the first part. On another machine it begins at once; here it waits for `finish`."""
        if position < self.length or position == 0:   # a new version of the text
            self.epoch += 1
            self.waiting.clear()
            if position == 0:
                self.text, self.history = self.text + 1, []
        self.length = position + len(words)
        self.waiting.append((self.epoch, words, position, time.perf_counter()))
        if isinstance(self.parts[0], There):
            self.parts[0].post(self.epoch, words, position, {})

    def finish(self):
        """Take the oldest batch that was sent through all parts. The scores after its last word."""
        (epoch, words, position, started), things = self.waiting.popleft(), {}
        for p in self.parts:
            things = self.change(things) if self.change else things
            if p is self.parts[0] and isinstance(p, There):
                things = p.collect(epoch, position, len(words))
                started, ready = max(started, p.free), p.arrived   # not the time behind the batches before it. And it may have come long ago
            else:
                started = time.perf_counter()
                things, ready = p.run(epoch, words, position, things), time.perf_counter()
            total = (ready - started) * 1e3
            self.history.append((len(words), p.name, total, p.cost))
            if self.lines:
                self.lines.add(self.text, position, len(words), p.name, f"{p.part.first}-{p.part.end - 1}", total, p.cost)
        if len({p.mark for p in self.parts}) > 1:
            raise RuntimeError(f"the parts do not have the same words in their memory at position {position}, so the next word could be wrong: this is a fault in the program. Write the text again")
        self.extra = {name: x for name, x in things.items() if name != "scores"} or None
        return things["scores"][0]

    def run(self, words, position):
        """The scores after the last of these words."""
        self.send(words, position)
        while self.waiting:   # more than one if somebody sent a batch and never asked for it
            scores = self.finish()
        return scores

    def read(self, words, on_scores=None):
        """Read a new text. The scores after its last word. on_scores: gets those after every batch but the last."""
        if not words or len(words) > self.context:
            raise ValueError(f"{len(words)} words do not fit into a context of {self.context}")
        batches, extra = [(words[at:at + self.batch], at) for at in range(0, len(words), self.batch)], []
        for i in range(len(batches)):
            for batch in batches[i + len(self.waiting) if i else 0:i + ON_THE_WAY]:
                self.send(*batch)
            if i and on_scores:
                on_scores(scores)
            scores = self.finish()
            extra.append(self.extra)
        if self.extra:
            self.extra = {name: np.concatenate([x[name] for x in extra]) for name in self.extra}
        return scores

    def close(self):
        for p in self.parts:
            p.close()


def check_ahead(first):
    """Only a first part on another machine can work on a guess while we compute, and it must be able to take the guess back."""
    if not isinstance(first, There):
        raise ValueError("working a word ahead (--ahead 1) needs a first part on another machine: give one with --far")
    if not first.words_back:
        raise ValueError(f"{first.name} cannot take back a word, so it cannot work a word ahead. Start `latarnik hold` there again with this version of the program, "
                         "without --words-back 0 and with an --expert-cache that has room for 3 words at once, or write with --ahead 0")


class Ahead:
    """The guess for the next word. While the last part computes what the next word is, the first part may already work on the guess."""

    def __init__(self, chain, guess, ends):
        self.chain, self.guess, self.ends = chain, guess, ends
        self.lock, self.question, self.sent = threading.Lock(), None, None   # question: the one whose answer we still want. sent: the guess on its way
        self.guessed = self.right = self.wrong = 0

    def ask(self, words, known):
        """What comes after `words`? The answer may come at once or later, then in another thread. `known`: so many words does the model know."""
        place, question = len(words), object()
        self.question = question

        def answer(word):
            with self.lock:
                if self.question is question and word is not None and 0 <= word < known and not self.ends(word):   # after an end nothing is computed
                    self.question, self.sent, self.guessed = None, int(word), self.guessed + 1
                    self.chain.send([self.sent], place)
        found = self.guess(words, self.chain.extra)
        if isinstance(found, Future):
            found.add_done_callback(lambda f: None if f.cancelled() or f.exception() else answer(f.result()))   # a guesser that fails does not end the text
        else:
            answer(found)

    def stop(self):
        """From now on an answer comes too late."""
        with self.lock:
            self.question = None

    def was_it(self, word):
        """This is the true word. Does the first part have it already?"""
        self.stop()
        sent, self.sent = self.sent, None
        self.right += sent == word
        self.wrong += sent not in (word, None)
        return sent == word


def write(chain, prompt, count, ends=lambda word: False, on_word=None, on_scores=None, on_reading=None, guess=None):
    """Up to `count` words after `prompt`, always the one with the best score. Returns (words, numbers about the run).

    guess(words, rows): which word comes after `words`? It is asked as soon as the last of them is certain and on its way to the first part. `rows` is
    chain.extra: what the last part handed out for all words since the last question, and None if it hands out nothing. The answer, given at once, is the number of a
    word, or None, or a Future (concurrent.futures) whose result is one of these. Nobody waits for it: if it comes while the last part still
    computes, the first part begins with it, and later it is forgotten. A wrong guess costs time and never changes a score."""
    if len(prompt) + count > chain.context:
        raise ValueError(f"{len(prompt)} words in and {count} out do not fit into a context of {chain.context}")
    if guess:
        check_ahead(chain.parts[0])
    clock, ahead = time.perf_counter, Ahead(chain, guess, ends)
    began = clock()
    scores, out = chain.read(prompt, on_reading), []
    started, useless = clock(), getattr(chain.parts[0], "useless", 0)
    try:
        while True:
            out.append(int(scores.argmax()))
            there, more = ahead.was_it(out[-1]), len(out) < count and not ends(out[-1])
            if more and not there:   # before anything else: the first part has nothing to do until it knows this word
                chain.send(out[-1:], len(prompt) + len(out) - 1)
            if guess and more and len(out) + 1 < count:   # the last word of all is never computed
                ahead.ask(prompt + out, len(scores))
            if on_scores:
                on_scores(scores)
            if on_word:
                on_word(out[-1])
            if not more:
                break
            scores = chain.finish()
    finally:
        ahead.stop()
    took = clock() - started
    return out, dict(words=len(out), first_word=started - began, seconds=took, per_second=(len(out) - 1) / took if len(out) > 1 else 0.0,
                     guessed=ahead.guessed, right=ahead.right, wrong=ahead.wrong, taken_back=getattr(chain.parts[0], "useless", 0) - useless)
