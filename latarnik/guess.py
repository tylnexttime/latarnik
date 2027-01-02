"""Guessing the next words. Every guess is checked by the model, so a bad one costs time and never changes an answer."""
import numpy as np


class Copier:
    """Text often repeats itself: continue from the latest place where the last few words stood before."""

    def __init__(self, shortest=4, longest=8):
        self.lengths = range(longest, shortest - 1, -1)
        self.places = {k: {} for k in self.lengths}
        self.known = 0   # how many words are confirmed

    def learn(self, words, upto):
        """Remember words[:upto]. Only confirmed words, never guesses."""
        for end in range(max(self.known, 1), upto):   # not the very end: nothing follows it yet
            for k in self.lengths:
                if end >= k:
                    self.places[k][tuple(words[end - k:end])] = end
        self.known = max(self.known, upto)

    def guess(self, words, room):
        found = []
        while len(found) < room:
            tail = words[-max(self.lengths):] + found
            for k in self.lengths:
                place = self.places[k].get(tuple(tail[-k:])) if len(tail) >= k else None
                if place is not None and place < self.known:
                    found += words[place:min(place + room - len(found), self.known)]
                    break
            else:
                break
        return found


def copying():
    """For `write` of part_chain.py: the next word if it can be copied. Make a new one for every text."""
    copier = Copier()

    def guess(words, rows):
        copier.learn(words, len(words))
        return next(iter(copier.guess(words, 1)), None)
    return guess


def copied_or_drafted(copied, drafted):
    """Copying costs nothing and comes at once, so it goes first. But the drafter must hear of every word."""
    def guess(words, rows):
        later, now = drafted(words, rows), copied(words, rows)
        return later if now is None else now
    return guess


def spoiled(guess, every, known):
    """For tests: every so many words a guess that is as good as surely wrong, also where there was none. `known`: how many words the model knows."""
    asked = 0

    def worse(words, rows):
        nonlocal asked
        asked, found = asked + 1, guess(words, rows)
        if asked % every:
            return found
        return ((found if isinstance(found, int) else words[-1]) + 1) % known
    return worse


class SmallModel:
    """A small model that knows the same words."""

    def __init__(self, model):
        self.model, self.seen = model, []

    def guess(self, words):
        """(next word, how far the best score is ahead of the second)"""
        m = self.model
        n = min(len(self.seen), len(words) - 1)
        if self.seen[:n] != words[:n]:
            n = next(i for i in range(n) if self.seen[i] != words[i])
        new = [w if w < m.words else 0 for w in words[n:]]   # never hand it a word that it does not know
        while len(new) > m.batch:
            m.run(new[:m.batch], n, last_only=True)
            new, n = new[m.batch:], n + m.batch
        scores = m.run(new, n, last_only=True)[0]
        self.seen = list(words)
        second, first = np.partition(scores, -2)[-2:]
        return int(scores.argmax()), float(first - second)
