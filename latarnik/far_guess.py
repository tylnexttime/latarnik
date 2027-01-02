"""The small model on a machine of its own.

Nobody asks it anything. It is told the truth as soon as the truth is known, and it streams its guesses beyond that, so the
coordinator never waits for a guess and its graphics card only checks. If this machine goes away, the text goes on without it.
"""
import queue
import socket
import struct
import threading
import time
from collections import deque

import numpy as np

from .guess import SmallModel
from .wire import BYE, GUESS, HEADER, HELLO, HELLO_BYTES, PROTOCOL, TELL, label, receive, send, tune

ABOUT = struct.Struct("<If")   # in front of the words of a TELL: how many words of the text are the truth, and `sure`


class FarGuesser:
    """The coordinator's end of the line."""

    def __init__(self, address):
        s = self.link = socket.create_connection(address, timeout=20)
        tune(s)
        op, _, protocol, width, _ = HEADER.unpack(receive(s, HEADER.size))
        if op != HELLO or protocol != PROTOCOL or width != 0:
            raise RuntimeError(f"{address} does not hold a guesser")
        self.about = label(s)
        s.settimeout(None)
        self.version, self.hints, self.gone, self.wake = 0, deque(), False, lambda: None
        self.words = 1 << 31   # how many words it knows, as soon as somebody has found out
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while True:
                op, _, version, position, count = HEADER.unpack(receive(self.link, HEADER.size))
                if op != GUESS or not 1 <= count <= 4096:
                    raise EOFError
                words = np.frombuffer(receive(self.link, 4 * count), np.int32).tolist()
                if min(words) < 0 or max(words) >= self.words:
                    raise EOFError   # there is no such word, and a stage would stop over it: go on without this guesser
                if version == self.version:
                    self.hints.append((version, position, words))
                    self.wake()
        except (EOFError, OSError, MemoryError):
            self.gone = True

    def tell(self, known, position=0, words=(), ahead=3, sure=1.0):
        """`known` words are the truth now. With `words`: the text continues like this from `position` on, whatever you thought."""
        if self.gone:
            return
        if words:
            self.version += 1
        try:
            send(self.link, TELL, self.version, position, len(words), ABOUT.pack(known, sure) + np.array(words, np.int32).tobytes(), note=ahead)
        except OSError:
            self.gone = True

    def take(self, length):
        """The guesses that continue a text of `length` words."""
        found = []
        while self.hints:
            version, position, words = self.hints.popleft()
            if version == self.version and position == length + len(found):
                found += words
        return found

    def close(self):
        try:
            send(self.link, BYE)
            self.reader.join(2)   # until it has hung up: if we hang up in the middle of a guess, that looks like a fault in its window
            self.link.close()
        except OSError:
            pass


def guessing_session(model, guest, end, idle, about, say):
    """The guesser's end of the line: one visit."""
    news, gone = queue.Queue(1024), threading.Event()

    def put(item):
        while not gone.is_set():
            try:
                return news.put(item, timeout=1)
            except queue.Full:
                pass

    def read():
        why = ""
        try:
            while True:
                op, ahead, version, position, count = HEADER.unpack(receive(guest, HEADER.size))
                if op == BYE:
                    break
                if op != TELL or position + count > model.context:
                    why = f"a message that makes no sense here: operation {op}, count {count}, position {position}"
                    break
                known, sure = ABOUT.unpack(receive(guest, ABOUT.size))
                put((version, position, np.frombuffer(receive(guest, 4 * count), np.int32).tolist(), known, ahead, sure))
        except (EOFError, OSError, MemoryError) as problem:
            why = repr(problem)
        put((None, why))

    threading.Thread(target=read, daemon=True).start()
    small, text, known, now, doubt, ahead, sure = SmallModel(model), [], 0, 0, False, 0, 0.0
    made, seconds, quiet = 0, 0.0, time.time()
    try:
        send(guest, HELLO, PROTOCOL, 0, 0, about.encode()[:HELLO_BYTES].ljust(HELLO_BYTES, b"\0"))
        while True:
            more = text and len(text) - known < ahead and not (doubt and len(text) > known) and len(text) < model.context - 1
            while not more or not news.empty():   # the news first, always
                if time.time() > end:   # asked before every message, because a busy guest never leaves the tray empty
                    return say("the visit is over: out of time")
                try:
                    item = news.get(timeout=0.5)
                except queue.Empty:
                    if time.time() - quiet > idle:
                        return say("the visit is over: out of time")
                    continue
                quiet = time.time()
                if item[0] is None:
                    return item[1] and say(f"the visit ended: {item[1]}")
                version, position, words, known, ahead, sure = item
                if position > len(text) or known > max(len(text), position + len(words)):
                    return say(f"the visit ended: a gap in the text at {position}")
                if version != now:
                    stop, now = position + len(words), version
                    if position == 0:
                        small.seen = []   # read the prompt again, or the same question asked twice would look faster than it is
                    if position == 0 or text[position:stop] != words:   # 0: a new text, and the old one must not help
                        text[position:], doubt = words, False
                    elif len(text) > stop:   # we had guessed this already: what comes after it is still good
                        send(guest, GUESS, now, stop, len(text) - stop, np.array(text[stop:], np.int32).tobytes())
                if not text:
                    return say("the visit ended: a text without words")
                doubt = doubt and known < len(text)
                more = len(text) - known < ahead and not (doubt and len(text) > known) and len(text) < model.context - 1
            started = time.perf_counter()
            word, lead = small.guess(text)
            seconds, made = seconds + time.perf_counter() - started, made + 1
            text.append(word)
            doubt = doubt or lead < sure
            send(guest, GUESS, now, len(text) - 1, 1, struct.pack("<i", word))
    finally:
        gone.set()
        say(f"visit: {made} guesses, {seconds:.1f} s of work")
