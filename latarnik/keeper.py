"""The coordinator: it holds the last stage, makes the guesses, and keeps the truth.

The far stages work on guessed words while this machine still checks the earlier ones. Nothing has a fixed size: a word
is sent as soon as it is known or guessed, and every stage takes whatever waits for it as one batch.
"""
import queue
import socket
import threading
import time

import numpy as np

from .far_guess import FarGuesser
from .guess import Copier
from .wire import BYE, HEADER, HELLO, PROTOCOL, ROWS, TOKENS, label, receive, send, tune

PATIENCE = 120   # seconds without any answer before we give up


class Chain:
    """The far stages, in order. This side opens every connection, so it needs no open port of its own."""

    def __init__(self, addresses, last, context):
        self.last, self.context, self.epoch = last, context, 0
        self.answers, self.links, self.about = queue.SimpleQueue(), [], []
        for address in addresses:
            s = socket.create_connection(address, timeout=20)
            tune(s)
            op, _, protocol, width, _ = HEADER.unpack(receive(s, HEADER.size))
            if op != HELLO or protocol != PROTOCOL or width != last.width:
                raise RuntimeError(f"{address} does not hold a stage of this model")
            self.about.append(label(s))
            s.settimeout(None)
            self.links.append(s)
        self.spent = [[0, 0.0] for _ in self.links]   # per far stage: batches, and seconds of computing as the stage reports them
        for i in range(len(self.links)):
            threading.Thread(target=self._read, args=(i,), daemon=True).start()

    def _read(self, i):
        """Carry the rows of stage i to stage i+1, or to us."""
        try:
            while True:
                op, note, epoch, position, count = HEADER.unpack(receive(self.links[i], HEADER.size))
                if op != ROWS or not 1 <= count <= self.last.batch:
                    raise EOFError(f"stage {i + 1} sent something that is not a result")
                rows = receive(self.links[i], 4 * self.last.width * count)
                spent = self.spent[i]
                spent[0], spent[1] = spent[0] + 1, spent[1] + note / 1e5
                if epoch < self.epoch:
                    continue   # nobody needs the past
                if i + 1 < len(self.links):
                    send(self.links[i + 1], ROWS, epoch, position, count, rows)
                else:
                    self.answers.put((epoch, position, count, rows))
        except (EOFError, OSError, MemoryError) as problem:
            self.answers.put(problem)

    def send(self, words, start, end):
        send(self.links[0], TOKENS, self.epoch, start, end - start, np.array(words[start:end], np.int32).tobytes())

    def get(self, wake=False):
        """Everything that has arrived for the present epoch, as one block: (position, rows). With `wake`: None when a guess comes first."""
        while True:
            try:
                first = self.answers.get(timeout=PATIENCE)
            except queue.Empty:
                raise EOFError(f"no answer from the stages for {PATIENCE} s") from None
            if first is None:
                if wake:
                    return None
                continue
            if isinstance(first, Exception):
                raise EOFError("a stage went away") from first
            if first[0] == self.epoch:
                break
        _, position, count, rows = first
        while not self.answers.empty() and count < self.last.batch // 2:
            more = self.answers.get()
            if isinstance(more, Exception):
                raise EOFError("a stage went away") from more
            if more and more[0] == self.epoch:
                rows, count = rows + more[3], count + more[2]
        return position, np.frombuffer(rows, np.float32).reshape(count, self.last.width)

    def close(self):
        for s in self.links:
            try:
                send(s, BYE)
                s.close()
            except OSError:
                pass


def generate(chain, prompt, count, small=None, ahead=3, sure=1.0, copy=24, shortest=4, longest=8, on_word=None):
    """Write up to `count` words after `prompt` (token numbers), always taking the word with the best score.

    small:  a SmallModel or a FarGuesser that guesses, or None
    ahead:  how many words it may guess beyond the last confirmed one
    sure:   it stops guessing ahead once its two best words are closer than this
    copy:   how many words to copy ahead when the text repeats itself (0: never)
    Returns (words, numbers about the run). Among them, for planning: passes and checking (seconds) of the last stage, and for
    every far stage [batches, ms per batch].
    """
    last, words, n = chain.last, list(prompt), len(prompt)
    copy, longest = min(copy, last.batch - 1), max(longest, shortest)
    if not prompt or n + count + max(copy, ahead) >= chain.context:
        raise ValueError(f"{n} words in and {count} out do not fit into a context of {chain.context}")
    clock = time.perf_counter
    began, info = clock(), dict(passes=0, guessed=0, copied=0, right=0, wrong=0, checking=0.0, guessing=0.0, waiting=0.0)
    chain.epoch += 1
    for i in range(0, n, last.batch):
        chain.send(words, i, min(i + last.batch, n))
    far = small if isinstance(small, FarGuesser) else None
    if far:
        far.wake = lambda: chain.answers.put(None)
        far.tell(n, 0, words, ahead, sure)
    elif small:
        small.guess(words)   # let it read the prompt while the others do
    read = 0
    while read < n:
        position, rows = chain.get()
        scores = last.run(rows, position, last_only=True)
        read = position + len(rows)
    words.append(int(scores[0].argmax()))
    known = sent = len(words)   # words[:known] is the truth, the rest are guesses; words[:sent] is on its way
    copier = Copier(shortest, longest)
    copier.learn(words, known)
    chain.spent = [[0, 0.0] for _ in chain.links]   # reading the prompt does not count
    started, goal, doubt, done = clock(), n + count, False, last.ends(words[-1]) or count <= 1
    if on_word:
        on_word(words[-1])
    if not done:
        chain.send(words, known - 1, known)
        if far:
            far.tell(known, known - 1, words[-1:], ahead, sure)
    while not done:
        if chain.answers.empty():   # the stages are busy: a good moment to guess
            t, room = clock(), copy - (len(words) - known)
            found = copier.guess(words, room) if room > 0 else []
            if found:
                info["copied"] += len(found)
                if far:
                    far.tell(known, len(words), found, ahead, sure)
            elif far:
                found = far.take(len(words))
                info["guessed"] += len(found)
            elif small and len(words) - known < ahead and not (doubt and len(words) > known):
                word, lead = small.guess(words)
                found, doubt = [word], doubt or lead < sure
                info["guessed"] += 1
            if found:
                words += found
                info["guessing"] += clock() - t
                chain.send(words, sent, len(words))
                sent = len(words)
                continue
        t = clock()
        got = chain.get(wake=far is not None)
        info["waiting"] += clock() - t
        if got is None:
            continue   # no rows yet, but a guess
        position, rows = got
        t = clock()
        best = last.run(rows, position).argmax(1)
        info["checking"] += clock() - t
        info["passes"] += 1
        fresh = known
        for i, truth in enumerate(best.tolist()):
            at = position + i + 1
            if at < known:
                continue
            agreed = at < len(words) and words[at] == truth
            if agreed:
                info["right"] += 1
            else:
                info["wrong"] += at < len(words)
                del words[at:]
                words.append(truth)
                if sent > at:   # later guesses are on their way: make them void
                    chain.epoch += 1
                sent, doubt = at, False
            known = at + 1
            if on_word:
                on_word(truth)
            done = last.ends(truth) or known >= goal
            if done or not agreed:
                if far and not done:
                    far.tell(known, at, [truth], ahead, sure)
                break
        else:
            if far and known > fresh:
                far.tell(known, ahead=ahead, sure=sure)
        copier.learn(words, known)
        doubt = doubt and known < len(words)
        if not done and sent < known:
            chain.send(words, sent, known)
            sent = known
    took = clock() - started
    out = words[n:known]
    chain.epoch += 1   # whatever is still on its way belongs to the past
    info["stages"] = [[batches, round(1e3 * seconds / batches, 3) if batches else 0.0] for batches, seconds in chain.spent]
    info.update(words=len(out), first_word=started - began, seconds=took, per_second=(len(out) - 1) / took if len(out) > 1 else 0.0)
    return out, info
