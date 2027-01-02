"""Guesses the next word with DSpark, the small draft model that the makers of DeepSeek-V4.1 trained for it, on a machine of its own.

It does not read the text. For every true word it is given what goes into three late blocks of the big model (the mean of the four
streams), and the big model computes that anyway. From the last 128 of these rows and the newest word it guesses the word after it.

Loading, the order of the calls and the positions are those of llama.cpp b13880 (common/speculative.cpp, lines 1045 to 1745). Only
that loop is missing in the library. The model itself is there, and it borrows two tables from the big model: words and output.

On the wire (see wire.py) both directions have one message. TELL: some true words from `position` on, in front of them the newest word,
behind them their rows. They take the place of all that the drafter had from `position` on; what it had before stays, unless the note of the
message is 1: then that was another text. GUESS: the word at `position` and how sure it is. The epoch counts the versions of the text, so that
no answer about an old one passes for a new one.
"""
import ctypes as C
import queue
import socket
import struct
import sys
import threading
import time
from concurrent.futures import Future, InvalidStateError, TimeoutError

import numpy as np

from . import __version__, code
from .engine import BOOL, I32, P, U32, Model, _Batch, _ModelParams
from .wire import BYE, GUESS, HEADER, HELLO, HELLO_BYTES, SORRY, TELL, label, receive, send, tune

PROTOCOL = 4
REACH = 128      # so many true words before the newest one does the draft model see
SILENT = 10      # as in part_chain.py: after so many quiet seconds a visit ends if the next guest is at the door
ANSWER = struct.Struct("<if")


class Drafter(Model):
    """`files`: the draft model, and then the files with the tables of words and of the output that `latarnik blocks` cut from the big model."""

    def __init__(self, library, files, context=4096, threads=4, batch=64, draft=None, card=True):
        """batch: so many true words are taken in at once.
        draft: how many words the model guesses together. We use the first one only, but it was trained to guess 5, and the places of
        the others are in sight of the first. Fewer are faster. Default: as many as in its training."""
        L, self.library = library.llama, library
        if not library.new:
            raise RuntimeError("DSpark for DeepSeek-V4.1 needs llama.cpp b13880")
        for name, result, arguments in (("llama_model_load_from_splits", P, [C.POINTER(C.c_char_p), C.c_size_t, _ModelParams]),
                                        ("llama_model_meta_val_str", I32, [P, C.c_char_p, C.c_char_p, C.c_size_t]),
                                        ("llama_model_target_layer_ids", C.POINTER(I32), [P]), ("llama_model_target_layer_ids_n", U32, [P]),
                                        ("llama_vocab_mask", I32, [P]), ("llama_set_causal_attn", None, [P, BOOL])):
            f = getattr(L, name)
            f.restype, f.argtypes = result, arguments
        self.L, self.context, self.batch = L, context, batch
        mp, cp = L.llama_model_default_params(), L.llama_context_default_params()
        mp.gpu_layers = 999 if card else 0
        paths = (C.c_char_p * len(files))(*[path.encode() for path in files])
        self.model = L.llama_model_load_from_splits(paths, len(files), mp)
        if not self.model:
            raise RuntimeError(f"could not load {files[0]} and its {len(files) - 1} other files")
        try:
            self.inputs_of = tuple(L.llama_model_target_layer_ids(self.model)[:L.llama_model_target_layer_ids_n(self.model)])   # of the big model
            trained = int(self._setting("dflash.block_size") or 0)
            # Other draft models of this family guess from another place, or need more than the rows
            if not self.inputs_of or not trained or self._setting("dflash.hyper_connection.single_pass") != "true" or self._setting("dflash.sample_from_anchor") == "false":
                raise RuntimeError(f"{files[0]} is not a DSpark model for DeepSeek-V4.1")
            self.sure = self._setting("dflash.has_confidence_head") != "false"
            self.draft = draft or trained
            if not 1 <= self.draft <= trained <= batch:
                raise ValueError(f"this draft model guesses 1 to {trained} words together")
            cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_seq_max, cp.n_outputs_max = context, batch, batch, 1, self.draft
            cp.n_threads = cp.n_threads_batch = threads
            # With a place for every word of the text (3 KB each) no word ever moves into the place of an old one. So after a guess is
            # taken back everything lies where it would without the guess, and the next scores are the same to the last bit.
            cp.swa_full = cp.no_perf = True
            self.ctx = L.llama_init_from_model(self.model, cp)
            if not self.ctx:
                raise RuntimeError("could not create a context for the draft model: not enough graphics memory, or one of the two tables is missing in the list of files")
        except BaseException:
            L.llama_model_free(self.model)
            raise
        L.llama_set_embeddings_nextn(self.ctx, True, True)   # the draft model returns here how sure it is
        L.llama_set_causal_attn(self.ctx, False)             # the words of one draft see each other, in both directions
        self.memory, self.vocab = L.llama_get_memory(self.ctx), L.llama_model_get_vocab(self.model)
        self.words, self.mask = L.llama_vocab_n_tokens(self.vocab), L.llama_vocab_mask(self.vocab)
        self.width, self.length, self.scores = L.llama_model_n_embd(self.model) * len(self.inputs_of), 0, None
        self._zero, self._ones = np.zeros(1, np.int32), np.ones(batch, np.int32)
        self._seq = (P * batch)(*[self._zero.ctypes.data] * batch)

    def _setting(self, name):
        out = C.create_string_buffer(64)
        return out.value.decode() if self.L.llama_model_meta_val_str(self.model, name.encode(), out, len(out)) >= 0 else None

    def begin(self):
        """A new text."""
        self.rewind(0)

    def feed(self, position, words, rows):
        """These words, from `position` on, are true, and `rows` came into the three blocks for them, one block behind the other.
        The text may begin anywhere: words that are further away than REACH change nothing."""
        rows = np.ascontiguousarray(rows, np.float32)
        if rows.shape != (len(words), self.width) or not len(words) or not 0 <= position <= self.context - len(words):
            raise ValueError(f"{len(words)} words from {position} on with rows of the shape {rows.shape}: {self.width} numbers for every word were expected, and {self.context} words fit")
        if not np.isfinite(rows).all():   # llama.cpp would look up the word with the number "not a number", somewhere outside of its table
            raise ValueError("the rows hold something that is not a number")
        if position > self.length:   # a gap. What is before it is out of sight, or will be soon
            self.rewind(0)
        self.rewind(position)
        self.length = position + len(words)   # also if it fails half-way: then the next text knows that there is something to forget
        for at in range(0, len(words), self.batch):
            self._decode(None, rows[at:at + self.batch], position + at, 0)

    def guess(self, word):
        """`word` is true too, but the big model has not computed it yet. Returns (the word after it, how sure the draft model is: 0 to 1)."""
        if not 0 <= word < self.words:
            raise ValueError("a word with a number that this model does not know")
        together = min(self.draft, self.context - self.length)
        if not together:
            raise ValueError(f"the context of {self.context} words is full")
        try:
            self._decode(np.array([word] + [self.mask] * (together - 1), np.int32), None, self.length, 1)
            self.scores = self._view(self.L.llama_get_logits(self.ctx), (together, self.words))[0].copy()
            sure = float(self._view(self.L.llama_get_embeddings_nextn(self.ctx), (1,))[0]) if self.sure else 1.0
        finally:   # the true rows of these places come later, and must find them empty
            self._forget(self.length)
        if not (np.isfinite(self.scores).all() and 0 <= sure <= 1):
            raise RuntimeError("the draft model computed something that is not a number")
        return int(self.scores.argmax()), sure

    def _decode(self, tokens, rows, position, wanted):
        n = len(rows if tokens is None else tokens)
        at, out = np.arange(position, position + n, dtype=np.int32), np.full(n, wanted, np.int8)
        result = self.L.llama_decode(self.ctx, _Batch(n, None if tokens is None else tokens.ctypes.data, None if rows is None else rows.ctypes.data,
                                                      at.ctypes.data, self._ones.ctypes.data, C.cast(self._seq, P), out.ctypes.data))
        if result:
            raise RuntimeError(f"llama_decode returned {result}")

    def _forget(self, position):
        if not self.L.llama_memory_seq_rm(self.memory, 0, position, -1):
            raise RuntimeError("the draft model cannot take back words")


def describe(d):
    return f"latarnik {__version__}|drafter|{','.join(map(str, d.inputs_of))}|{d.words}|{code()}"


def drafting_session(d, guest, end, idle, about, say):
    """One visit, for stage.serve: that has the doorkeeper, the one address, the time limit and the clean floor afterwards."""
    news, gone = queue.Queue(16), threading.Event()

    def put(item):
        while not gone.is_set():
            try:
                return news.put(item, timeout=1)
            except queue.Full:
                pass

    def sorry(why):
        send(guest, SORRY, payload=str(why).encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"))

    def read():   # apart from the computing, so that we see when a newer word waits already
        why = ""
        try:
            while True:
                op, anew, epoch, position, count = HEADER.unpack(receive(guest, HEADER.size))
                if op == BYE:
                    break
                if op != TELL or not 1 <= count <= REACH or position + count >= d.context:
                    why = f"a message that makes no sense here: operation {op}, count {count}, position {position}"
                    break
                newest, *words = np.frombuffer(receive(guest, 4 + 4 * count), np.int32).tolist()
                put((epoch, anew, position, words, np.frombuffer(receive(guest, 4 * d.width * count), np.float32).reshape(count, d.width), newest))
        except (EOFError, OSError, MemoryError) as problem:
            why = repr(problem)
        put((None, 0, 0, why, None, 0))

    threading.Thread(target=read, daemon=True).start()
    guesses, seconds, quiet = 0, 0.0, time.time()
    try:
        send(guest, HELLO, PROTOCOL, d.width, d.context, about.encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"))
        while True:
            if time.time() > end:   # asked before every message, because a busy guest never leaves the tray empty
                sorry("its time is over (--hours)")
                return say("the visit is over: out of time")
            try:
                (epoch, anew, position, words, rows, newest), quiet = news.get(timeout=0.5), time.time()
            except queue.Empty:
                if time.time() - quiet > SILENT and not d.waiting.empty():
                    return say("the visit is over: a newer call from the same address")
                if time.time() - quiet > idle:
                    return say("the visit is over: out of time")
                continue
            if epoch is None:
                return words and say(f"the visit ended: {words}")
            started = time.perf_counter()
            try:
                if anew:
                    d.begin()
                d.feed(position, words, rows)
                if not news.empty():   # a newer word is true already: nobody wants this guess any more
                    continue
                word, sure = d.guess(newest)
            except Exception as problem:   # the other side should not have to guess why
                sorry(problem)
                raise
            took = time.perf_counter() - started
            guesses, seconds = guesses + 1, seconds + took
            send(guest, GUESS, epoch, position + len(words) + 1, 1, ANSWER.pack(word, sure), note=min(int(took * 1e5), 65535))   # note: time in 10 us
    finally:
        gone.set()
        say(f"visit: {guesses} guesses, {seconds:.1f} s of work")


class FarDrafter:
    """The end of the line at the last part. Nothing here waits for the other machine, except `take`, and only as long as it is told to.
    If the drafter goes away, there are no guesses any more, and that is all.

        far = FarDrafter(address)
        last = PartModel(..., inputs_of=far.inputs_of)
        write(chain, ..., guess=far.guess)

    or by hand: `tell` after every batch of the last part, and `take` when the guess is wanted.
    """

    def __init__(self, address, words=None, least=0.0):
        """words: how many words the big model knows. least: `guess` keeps a guess to itself if the drafter is less sure than this (0 to 1)."""
        self.name, self.least = f"{address[0]}:{address[1]}", least
        self.link = socket.create_connection(address, timeout=20)
        try:
            tune(self.link)
            op, _, protocol, self.width, self.context = HEADER.unpack(receive(self.link, HEADER.size))
            about = label(self.link) if op == HELLO else ""
            version, kind, *more = about.split("|") + [""]
            if protocol != PROTOCOL or kind != "drafter" or version != f"latarnik {__version__}":
                raise RuntimeError(f"{self.name} is no drafter of this version of latarnik ({about or 'it does not greet'}). Start `latarnik drafter` there, from the same files")
            self.inputs_of, known = tuple(map(int, more[0].split(","))), int(more[1])
            if words not in (None, known):
                raise RuntimeError(f"the drafter at {self.name} knows {known} words and this model {words}: it was made for another one")
        except BaseException:
            self.link.close()
            raise
        self.link.settimeout(None)
        self.gone, self.why, self.news, self.lock = False, "", queue.Queue(64), threading.Lock()
        self.epoch, self.told, self.words, self.rows = 0, 0, [], np.zeros((0, self.width), np.float32)   # the words that were not sent yet
        self.anew = True                              # what the drafter has before these words belongs to another text, or words are missing between
        self.question = None                          # ((epoch, position), Future): the guess that is wanted now
        self.asked, self.answered, self.trips = 0, 0, []   # trips: milliseconds from the question to its answer, since the last report
        self.beyond, self.reported = 0, (0, 0, 0)          # beyond: questions that did not fit into the drafter's context
        self.sender = threading.Thread(target=self._send, daemon=True)
        self.sender.start()
        threading.Thread(target=self._read, daemon=True).start()

    def tell(self, position, words, rows, newest=None):
        """These words are true from `position` on, and `rows` came into the blocks for them. newest: the word after them, if it is known
        already. Then the drafter is asked for the one after that, if it was told any words at all: from nothing it has nothing to guess."""
        self._drop()
        if self.gone:
            return
        rows = np.asarray(rows, np.float32)
        if rows.shape != (len(words), self.width):
            raise ValueError(f"rows of the shape {rows.shape} for {len(words)} words, and the drafter takes {self.width} numbers for every word")
        if position != self.told or position == 0:   # a new text, or another version of this one
            if 0 < position < self.told:
                left = max(len(self.words) - (self.told - position), 0)   # so many of the words not sent yet are still true
            else:
                left, self.anew = 0, True
            self.epoch, self.words, self.rows = self.epoch + 1, self.words[:left], self.rows[:left]
        self.told = position + len(words)
        self.anew = self.anew or len(self.words) + len(words) > REACH
        self.words, self.rows = (self.words + list(words))[-REACH:], np.concatenate([self.rows, rows[-REACH:]])[-REACH:]   # older ones are out of its sight
        if newest is None or not self.words:
            return
        if self.told >= self.context:
            self.beyond += 1
            if self.beyond == 1:
                print(f"the drafter at {self.name} has room for {self.context} words only, and this text is longer: from here on it is not asked. "
                      "Start it with a larger --context", file=sys.stderr, flush=True)
            return
        if not np.isfinite(self.rows).all():
            return self._leave("the rows for it hold something that is not a number")
        n = len(self.words)
        message = HEADER.pack(TELL, self.anew, self.epoch, self.told - n, n) + np.array([newest, *self.words], np.int32).tobytes() + self.rows.tobytes()
        self.words, self.rows, self.anew = [], self.rows[:0], False
        self.question, self.since = ((self.epoch, self.told + 1), Future()), time.perf_counter()
        try:
            self.news.put_nowait(message)
            self.asked += 1
        except queue.Full:
            self._leave("it does not keep up")
        if self.gone:   # perhaps since a moment ago, and then nobody else answers this question
            self._answer(self.question, None)

    def ready(self):
        """Is the guess for the word after the newest one here?"""
        question = self.question
        return bool(question and question[1].done() and question[1].result())

    def take(self, timeout=0):
        """(the word after the newest one, how sure the drafter is), or None if that does not come within `timeout` seconds."""
        try:
            return self.question and self.question[1].result(timeout)
        except TimeoutError:
            return None

    def guess(self, words, extra):
        """For `write` of part_chain.py. The last of these words is the newest one, and `extra` has the rows for some words before it."""
        rows, found = extra["inputs"], Future()
        first = len(words) - 1 - len(rows)
        self.tell(first, words[first:-1], rows, words[-1])
        if self.question:
            self.question[1].add_done_callback(lambda f: found.set_result(f.result()[0] if f.result() and f.result()[1] >= self.least else None))
        else:
            found.set_result(None)
        return found

    def report(self):
        """What came of the questions since the last report, for the screen after a text. The last question of a text ends here."""
        self._drop()
        now, trips = (self.asked, self.answered, self.beyond), self.trips
        asked, answered, beyond = (a - b for a, b in zip(now, self.reported))
        self.reported, self.trips = now, []
        return (f"the drafter answered {answered} of {asked} questions in time" + (f", {np.median(trips):.0f} ms (middle) after the question" if trips else "")
                + (f"; {beyond} more were beyond its --context {self.context}" if beyond else "") + (f"; it is gone ({self.why})" if self.why else ""))

    def _drop(self):
        """A guess for an earlier word is worth nothing now. Whoever still waits for it shall hear that."""
        question, self.question = self.question, None
        self._answer(question, None)

    @staticmethod
    def _answer(question, found):
        try:
            question and question[1].set_result(found)
        except InvalidStateError:   # another thread was faster
            pass

    def _send(self):
        try:
            for message in iter(self.news.get, None):
                self.link.sendall(message)
            send(self.link, BYE)
        except OSError as problem:
            self._leave(repr(problem))

    def _read(self):
        try:
            while True:
                op, _, epoch, position, count = HEADER.unpack(receive(self.link, HEADER.size))
                if op == SORRY:
                    raise EOFError(label(self.link))
                if op != GUESS or count != 1:
                    raise EOFError("it answered something that nobody asked")
                found, question = ANSWER.unpack(receive(self.link, ANSWER.size)), self.question
                if question and question[0] == (epoch, position):   # otherwise nobody wants it any more
                    self.answered += 1
                    self.trips.append((time.perf_counter() - self.since) * 1e3)
                    self._answer(question, found)
        except (EOFError, OSError) as problem:
            self._leave(str(problem))

    def _leave(self, why):
        with self.lock:
            before, self.gone = self.gone, True
        if not before:
            self.why = why
            print(f"the drafter at {self.name} is gone ({why}): writing goes on without its guesses", file=sys.stderr, flush=True)
            self._hang_up()
        self._answer(self.question, None)

    def _hang_up(self):
        try:
            self.link.shutdown(socket.SHUT_RDWR)   # wakes our own threads
        except OSError:
            pass
        self.link.close()

    def close(self):
        with self.lock:
            before, self.gone = self.gone, True   # from now on nobody needs to hear that it is gone
        if not before:
            try:
                self.news.put_nowait(None)
                self.sender.join(2)   # first what was told, then goodbye
            except queue.Full:
                pass
            self._hang_up()
