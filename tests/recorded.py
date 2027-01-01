"""What real files and real machines gave on 1 January 2027, as plain numbers: sizes of blocks, and milliseconds per word.

And a toy card: time = fixed + rate x GB on the card + ram_rate x GB in RAM, and five times as long above a hidden limit.
The machines: A is an RTX 4090 Laptop (16 GB), B a laptop card with 8 GB, C a GTX 1070 (8 GB).
"""
import random

from latarnik.measure import walk
from latarnik.plan import TRIP_MS, Card, _plan, _teams, _ways, held, work


def _gemma(blocks, usual, full, last=None):
    """Every sixth block has full attention."""
    return [full if i % 6 == 5 else usual for i in range(blocks - 1)] + [last or full]


def _size(block, probe, kv, output, width, experts=None, used=1, full=None):
    n = len(block)
    return dict(source="0123456789abcdef", blocks=n, width=width, block=block, experts=experts or [0] * n, probe=probe, kv=kv, output=output, other=2 * output, used=used, full=full,
                streams=1, lookup=None, ends=[0, 0])


_LARGE = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 32, 33, 34, 35}
DENSE_4B = _size([63888384 if i in _LARGE else 56792064 for i in range(36)], [15432704 if i in _LARGE else 14756864 for i in range(36)], [4096] * 36, 319065600, 2560)
# Of the 33B we have the last three blocks. The first 49 share what is left of the file, in equal parts.
DENSE_33B = _size([275860296] * 49 + [257732608, 257732608, 367861760], [54276096] * 52, [4096] * 52, 822542336, 7168)
# The same model at 20.8 GB, run on two and on three machines after the planner was written, with the lighter far stages of today
DENSE_33B_Q4 = _size([353009664] + [425865216] * 12 + [353009664] * 26 + [339763200] * 4 + [337985536] * 8 + [425779200],
                     [86675456] + [99119104] * 12 + [86675456] * 26 + [73428992] * 4 + [71651328] * 8 + [78073856], [4096] * 52, 981442560, 7168)
EXPERTS_26B = _size(_gemma(30, 351295776, 363125024, 560264736), _gemma(30, 28454944, 40284192, 52156448), _gemma(30, 8192, 4096), 605552640, 2816,
                    [305299968] * 29 + [487686656], 1 / 16, [5, 11, 17, 23, 29])
DENSE_31B = _size(_gemma(60, 269490208, 300458016), _gemma(60, 74384416, 105352224), _gemma(60, 16384, 8192), 792723456, 5376, full=list(range(5, 60, 6)))
# The two guessers, as GB that one word reads, and their ms on B. The 3B runs two of its parts twice.
GUESSER_06B, GUESSER_3B = (0.633491456, 3.8), (4.323342336, 19.3)

A, B, C = (1.0, 1.96), (1.14, 4.20), (1.06, 6.74)   # fixed ms, ms per GB. A's fixed 1.0 is assumed: only one size was ever timed there
B_RAM = 42.2   # ms per GB of experts in B's RAM


def before(size):
    """The code of that afternoon: a far stage still read the whole probe and the output table for every word."""
    return dict(size, probe=[b + size["output"] for b in size["block"]])


class ToyCard:
    """Stands for a machine. `free` is what the card says, `free - lie` is what it really has."""

    def __init__(self, size, role, free, line, context, ram=20000, extra=600, ram_rate=0.0, guesser=None, noise=0.0, lie=0, rnd=None):
        self.size, self.role, self.free, self.line, self.context, self.ram = size, role, free, line, context, ram
        self.extra, self.ram_rate, self.guesser, self.noise, self.lie, self.rnd = extra, ram_rate, guesser, noise, lie, rnd or random.Random(1)
        self.tried = []

    def need(self, first, end, in_ram):
        return held(self.size, first, end, in_ram, self.context) + self.extra + (self.guesser["mib"] if self.guesser else 0)

    def ms(self, first, end, in_ram):
        card, ram = work(self.size, first, end, in_ram)
        return (self.line[0] + self.line[1] * card + self.ram_rate * ram) * (5 if self.need(first, end, in_ram) > self.free - self.lie else 1)

    def attempt(self, first, end, in_ram):
        ms = self.ms(first, end, in_ram) * (1 + self.rnd.uniform(-self.noise, self.noise))
        self.tried.append((first, end, in_ram))
        return dict(first=first, end=end, in_ram=in_ram, ms=ms, windows=[ms] * 4, used=round(min(self.need(first, end, in_ram), self.free)), finite=True)

    def measured(self, name):
        """The card file that `latarnik measure` would write here."""
        points, free = walk(self.size, self.role, self.free, self.ram, self.context, self.attempt)
        return dict(latarnik_card=1, name=name, role=self.role, complete=True, made="2027-01-01", latarnik="0.2.0", code="0" * 12, engine="ggml toy", source=self.size["source"],
                    file="model" if self.role == "last" else "pattern", gpu="toy", total=self.free + 400, free=free, ram=self.ram, context=self.context, batch=512, threads=4,
                    guesser=self.guesser, points=points)


def plans(size, cards, network_ms=TRIP_MS):
    """Every plan that `best` can choose from."""
    for team, network, guess in _teams(size, cards, network_ms, True):
        for borders in _ways(team, size["blocks"])[0].tolist():
            yield _plan(team, borders, network, guess)


def card(name, *parts, **more):
    toy = ToyCard(*parts, **more)
    return Card(toy.size, toy.measured(name))
