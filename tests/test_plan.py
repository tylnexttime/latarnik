"""The planner against what really happened, and against 1,800 made-up clusters. Nothing here needs a graphics card."""
import itertools
import json
import math
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from latarnik.plan import (CLIFF, MARGIN, TRIP_MS, Card, again, best, check, choose, closest, commands, document, fit, guess_or_not, held, moves, names, page, plain_name,
                           quoted, read_cards, read_plan, rows_ms, save, short, speed, steady, verdict, work)
from recorded import (A, B, B_RAM, C, DENSE_31B, DENSE_33B, DENSE_33B_Q4, DENSE_4B, EXPERTS_26B, GUESSER_06B, GUESSER_3B, ToyCard, before, card, plans)

SMALL = dict(source="1" * 16, ms=GUESSER_06B[1], mib=1100)
SMALLER_TWIN = dict(source="2" * 16, ms=GUESSER_3B[1], mib=2900)   # the 3B that guesses for the 33B


def pick(size, cards, machines=None):
    return choose(best(size, cards), machines)


def point(first, end, ms, in_ram=0):
    return dict(first=first, end=end, in_ram=in_ram, ms=ms)


def row(*ms, network=1.41, last=7.85, passes=127):
    """One plain text as `bench` writes it down. ms: of the far stages."""
    return dict(task="story", mode="plain", passes=passes, stages=[[passes, x] for x in ms], checking=last * passes / 1e3,
                seconds=(sum(ms) + last + network) * passes / 1e3, per_second=1e3 / (sum(ms) + last + network))


def pair_33b(size=DENSE_33B, free=15000, guesser=SMALLER_TWIN):
    return [card("A", size, "far", free, A, 2048), card("B", size, "last", 7900, B, 2048, guesser=guesser)]


class TestWhatReallyHappened(unittest.TestCase):
    """Time per word follows the bytes that a word reads, and a machine's line can be drawn from two other models."""

    def near(self, got, want, part=0.005):
        self.assertAlmostEqual(got / want, 1, delta=part)

    def test_the_line_of_b_comes_from_its_two_guessers(self):
        small, large = GUESSER_06B, GUESSER_3B
        two = dict(DENSE_4B, blocks=2, block=[(large[0] - small[0]) * 1e9, small[0] * 1e9], experts=[0, 0], probe=[0, 0], output=0)
        cost, miss = fit(two, [point(1, 2, small[1]), point(0, 2, large[1])])
        self.near(cost[0], B[0])
        self.near(cost[1], B[1])
        self.assertLess(miss, 1e-9)

    def test_what_that_line_says_about_other_models(self):
        ms = lambda size, first, end: B[0] + B[1] * work(size, first, end, 0)[0]
        self.near(ms(DENSE_33B, 49, 52), 8.30)
        self.near(ms(DENSE_33B, 49, 52), 7.85, 0.06)    # measured
        self.near(ms(DENSE_4B, 18, 36), 7.06, 0.003)    # measured
        self.near(ms(DENSE_4B, 0, 36), 13.81, 0.17)     # measured: here the line is 16 percent too fast, and we know it

    def test_the_line_of_c(self):
        cost, _ = fit(before(DENSE_4B), [point(0, 18, 10.92), point(0, 36, 17.86)])
        self.near(cost[0], C[0])
        self.near(cost[1], C[1])

    def test_no_cost_below_zero(self):
        """Noise can draw a line that begins below zero. Then it begins at zero."""
        size = dict(DENSE_4B, blocks=2, block=[1e9, 1e9], experts=[0, 0], probe=[0, 0], output=0)
        cost, miss = fit(size, [point(1, 2, 1.0), point(0, 2, 3.0)])
        self.assertEqual((cost[0], cost[2]), (0, 0))
        self.assertTrue(1 < cost[1] < 1.5)
        self.assertGreater(miss, 0.1)

    def test_the_network(self):
        self.near(rows_ms(DENSE_33B, 1), 4 * 7168 / 112e6 * 1e3)
        self.assertEqual([round(rows_ms(DENSE_33B, n) / rows_ms(DENSE_33B, 1)) for n in range(4)], [0, 1, 3, 5])   # the keeper passes rows on: in and out

    def test_experts_in_ram(self):
        card_gb, ram_gb = work(EXPERTS_26B, 0, 30, 18)
        self.near((1e3 / 39.55 - B[0] - B[1] * card_gb) / ram_gb, B_RAM)   # from one run with 18, and then the others:
        for in_ram, said, measured in ((12, 47.8, 46.62), (14, 44.7, 44.56), (22, 35.5, 34.68)):
            card_gb, ram_gb = work(EXPERTS_26B, 0, 30, in_ram)
            speed = 1e3 / (B[0] + B[1] * card_gb + B_RAM * ram_gb)
            self.near(speed, said)
            self.near(speed, measured, 0.03)

    def test_experts_over_two_machines(self):
        size = before(EXPERTS_26B)
        self.near(C[0] + C[1] * work(size, 0, 14, 0)[0], 13.94, 0.015)
        self.near(B[0] + B[1] * work(size, 14, 30, 0)[0], 8.26, 0.015)

    def test_a_model_that_was_run_later(self):
        """33B with 20.8 GB, cut at 37 for two machines and at 37 and 45 for three. The lines come from other models, and the
        planner was written before these runs. It was 7 percent too careful both times."""
        ms = lambda line, first, end: line[0] + line[1] * work(DENSE_33B_Q4, first, end, 0)[0]
        for parts, said, measured in ((((A, 0, 37), (B, 37, 52)), 17.5, 18.84), (((A, 0, 37), (C, 37, 45), (B, 45, 52)), 14.9, 16.02)):
            far = len(parts) - 1
            tokens = 1e3 / (sum(ms(*part) for part in parts) + far * TRIP_MS + rows_ms(DENSE_33B_Q4, far))
            self.near(tokens, said)
            self.near(tokens, measured, 0.08)
        self.near(ms(A, 0, 37), 28.0, 0.03)            # what is left of the coordinator's waiting, without the network
        self.near(ms(B, 37, 52), 23.60, 0.16)          # this one is the larger miss: bytes of another quantisation
        self.near(ms(B, 45, 52), 13.81, 0.14)

    def test_the_cliff(self):
        """12 blocks of experts in RAM gave 46.6 tokens per second, and 10 gave 9.0. Nothing failed."""
        need = {n: held(EXPERTS_26B, 0, 30, n, 256) + 512 for n in (10, 12, 14)}
        self.assertEqual((round(need[12]), round(need[10])), (7946, 8528))
        self.assertLess(need[12], 8150)
        self.assertGreater(need[10], 8150)
        self.assertEqual(next(n for n in range(31) if held(EXPERTS_26B, 0, 30, n, 256) + 512 + 500 <= 8150), 14)


class TestChoice(unittest.TestCase):
    def expect(self, plan, machines, cuts, tokens=None, rank=None):
        self.assertEqual((names(plan), plan["cuts"]), (list(machines), cuts))
        if tokens:
            self.assertAlmostEqual(speed(plan)[0], tokens, delta=0.06)
        if rank:
            self.assertAlmostEqual(plan["rank"], rank, delta=0.006)

    def test_33b_as_it_was_run(self):
        self.expect(pick(before(DENSE_33B), pair_33b(before(DENSE_33B), 15700, None)), "AB", [49], 25.4)   # measured: 25.70

    def test_33b_today(self):
        for free in (15000, 15700):
            self.expect(pick(DENSE_33B, pair_33b(free=free)), "AB", [49], 26.8)
            self.expect(pick(DENSE_33B, pair_33b(free=free, guesser=None)), "AB", [50], 27.2)

    def test_4b_fits_on_one_machine(self):
        for size in (DENSE_4B, before(DENSE_4B)):
            for guesser in (None, SMALL):
                cards = [card("C", size, "far", 7900, C, 4096), card("B", size, "last", 7900, B, 4096, guesser=guesser)]
                self.expect(pick(size, cards), "B", [])

    def test_4b_with_what_b_really_took(self):
        """B's line is 16 percent too fast for the whole model (see above). These are its recorded times for 18 and 36. Alone it was as good as
        both machines together, and nobody has to use the guesser: so one machine is never ranked below its plain speed."""
        data = card("B", DENSE_4B, "last", 7900, B, 4096, guesser=SMALL).data
        data["points"] = [dict(point(36 - n, 36, ms), windows=[ms] * 4, used=round(held(DENSE_4B, 36 - n, 36, 0, 4096)) + 1700, ok=True, finite=True) for n, ms in ((1, 2.75), (18, 7.06), (36, 13.81))]
        cards = [card("C", DENSE_4B, "far", 7900, C, 4096), Card(DENSE_4B, data)]
        self.expect(pick(DENSE_4B, cards), "B", [], 72.4, 13.81)
        self.assertEqual(pick(DENSE_4B, cards, 2)["cuts"], [23])

    def test_the_machine_with_the_guesser_gets_less(self):
        """We once gave it 23 of 36 blocks, because it was the faster one. That was slower than 18 and 18."""
        size = before(DENSE_4B)
        cards = [card("C", size, "far", 7900, C, 4096), card("B", size, "last", 7900, B, 4096, guesser=SMALL)]
        self.expect(pick(size, cards, 2), "CB", [18], rank=14.49)
        self.assertAlmostEqual(next(p["rank"] for p in plans(size, cards) if p["cuts"] == [13]), 14.93, delta=0.006)
        cards = [card("C", DENSE_4B, "far", 7900, C, 4096), card("B", DENSE_4B, "last", 7900, B, 4096, guesser=SMALL)]
        self.expect(pick(DENSE_4B, cards, 2), "CB", [22])
        self.assertGreaterEqual(min(p["cuts"][0] for p in plans(DENSE_4B, cards) if len(p["cuts"]) == 1 and p["rank"] <= 1.02 * 13.21), 18)

    def test_experts(self):
        for size, machines, cuts, tokens in ((EXPERTS_26B, "CB", [16], 57.3), (before(EXPERTS_26B), "B", [], 39.5)):
            cards = [card("C", size, "far", 7900, C, 4096, ram=22000, ram_rate=60), card("B", size, "last", 7900, B, 4096, ram_rate=B_RAM)]
            self.expect(pick(size, cards), machines, cuts, tokens)
            self.assertEqual(pick(size, cards, 1)["parts"][0]["in_ram"], 18)

    def test_a_slow_machine_is_left_out(self):
        a, b = pair_33b()
        self.expect(pick(DENSE_33B, [a, card("C", DENSE_33B, "far", 7900, C, 2048), b]), "AB", [49], 26.8)

    def test_a_third_machine_makes_room_for_the_guesser(self):
        """What people found by hand for the 20.8 GB model: without a guesser two machines are faster than three. With it, two are too small."""
        for guesser, machines in ((None, "AB"), (SMALLER_TWIN, "ACB")):
            cards = [card("A", DENSE_33B_Q4, "far", 15000, A, 2048), card("C", DENSE_33B_Q4, "far", 7900, C, 2048), card("B", DENSE_33B_Q4, "last", 7900, B, 2048, guesser=guesser)]
            each = best(DENSE_33B_Q4, cards)
            self.assertEqual("".join(names(choose(each))), machines)
            self.assertEqual(2 in each, guesser is None)

    def test_a_machine_in_the_middle_may_hold_more_blocks_if_they_are_lighter(self):
        """A far machine is measured with the first blocks, and here these are the heavy ones: C ran 17 of them. 18 of the later ones need
        less than it has really held, and without them nothing fits."""
        for free, cuts in ((12000, [28, 46]), (11500, [27, 46])):
            cards = [card("A", DENSE_33B_Q4, "far", free, A, 2048), card("C", DENSE_33B_Q4, "far", 7900, C, 2048), card("B", DENSE_33B_Q4, "last", 7100, B, 2048, guesser=SMALLER_TWIN)]
            plan = pick(DENSE_33B_Q4, cards)
            self.expect(plan, "ACB", cuts)
            self.assertGreater(cuts[1] - cuts[0], cards[1].longest)
            for s, c in zip(plan["parts"], cards):
                self.assertLessEqual(s["need"], max(p["used"] for p in c.data["points"]))
        self.assertIsNone(cards[1].stage(0, 18))

    def test_a_word_never_reads_more_than_in_the_measurement(self):
        """More blocks than measured are planned in the middle, here because the later experts are smaller. They free more memory than
        they save time, so memory alone is no limit: one more block could make every word read more than this card has tried."""
        mib = 2**20
        size = dict(DENSE_4B, blocks=40, block=[450 * mib] * 20 + [350 * mib] * 20, experts=[400 * mib] * 20 + [300 * mib] * 20, probe=[20 * mib] * 40, kv=[4096] * 40, used=1 / 16)
        for c, more in ((card("C", DENSE_33B_Q4, "far", 7900, C, 2048), 18), (card("X", size, "far", 3340, B, 2048, ram=4096 + 4900, ram_rate=B_RAM), 16)):
            longest, seen = max(p["end"] - p["first"] for p in c.data["points"]), set()
            most = [max(work(c.size, p["first"], p["end"], p["in_ram"])[i] for p in c.data["points"]) for i in (0, 1)]
            for first in range(c.size["blocks"] - 1):
                for end in range(first + 1, c.size["blocks"]):
                    stage = c.stage(first, end)
                    if stage and end - first > longest:
                        seen.add(end - first)
                        for got, limit in zip(work(c.size, first, end, stage["in_ram"]), most):
                            self.assertLessEqual(got, limit, (c.name, first, end, stage["in_ram"]))
            self.assertIn(more, seen)

    def test_gemma4_on_three_machines(self):
        cards = [card("A", DENSE_31B, "far", 10500, A, 4096), card("C", DENSE_31B, "far", 7900, C, 4096), card("B", DENSE_31B, "last", 7900, B, 4096)]
        found = list(plans(DENSE_31B, cards))
        self.expect(pick(DENSE_31B, cards), "ACB", [28, 43])
        for p in found:
            for s in p["parts"]:
                self.assertTrue(any(s["first"] <= i <= s["end"] for i in DENSE_31B["full"]))

    def test_where_to_type(self):
        a, b = pair_33b()
        twins = [card("A", DENSE_33B, "last", 15000, A, 2048, guesser=dict(SMALLER_TWIN, ms=9.3)), card("B", DENSE_33B, "far", 7900, B, 2048)]
        self.expect(pick(DENSE_33B, [a, b, *twins]), "AB", [49], 26.8)
        self.assertLess(speed(pick(DENSE_33B, twins))[0], 22)

    def test_nothing_fits(self):
        cards = [card("C", DENSE_33B, "far", 7900, C, 2048), card("B", DENSE_33B, "last", 7900, B, 2048, guesser=SMALLER_TWIN)]
        self.assertIsNone(pick(DENSE_33B, cards))
        self.assertAlmostEqual(short(DENSE_33B, cards), 4300, delta=20)

    def test_is_it_the_ram(self):
        """For the 26B on B alone the experts of 18 blocks have to be in RAM: 5,241 MiB, and 4,096 more stay free."""
        cards = [card("B", EXPERTS_26B, "last", 7900, B, 4096, ram_rate=B_RAM, ram=9000)]
        self.assertIsNone(pick(EXPERTS_26B, cards))
        self.assertTrue(0 < short(EXPERTS_26B, cards) < 400)
        self.assertLess(short(EXPERTS_26B, cards, ram=False), 0)

    def test_nothing_is_planned_outside_the_measured_sizes(self):
        for c in pair_33b():
            lengths = [p["end"] - p["first"] for p in c.data["points"]]
            for n in range(1, 52):
                stage = c.stage(0, n) if c.role == "far" else c.stage(52 - n, 52)
                self.assertTrue(stage is None or min(lengths) <= n <= max(lengths))
                self.assertTrue(stage is None or stage["need"] + 500 <= c.free)

        data = dict(pair_33b()[0].data)
        data["points"] = [p for p in data["points"] if p["end"] > 1]
        self.assertIsNone(Card(DENSE_33B, data).stage(0, 12))
        self.assertIsNotNone(Card(DENSE_33B, data).stage(0, 13))

    def test_every_stage_keeps_the_margin_and_the_rules_of_its_architecture(self):
        data = pair_33b()[0].data
        need = Card(DENSE_33B, data).stage(0, 40)["need"]
        self.assertIsNotNone(Card(DENSE_33B, dict(data, free=need + 500)).stage(0, 40))
        self.assertIsNone(Card(DENSE_33B, dict(data, free=need + 499)).stage(0, 40))
        data = card("C", DENSE_31B, "far", 7900, C, 4096).data
        data = dict(data, points=[dict(data["points"][0], end=2), *data["points"]])   # as if a stage of two blocks had run
        self.assertIsNone(Card(DENSE_31B, data).stage(6, 9))       # the next block with full attention is 11
        self.assertIsNotNone(Card(DENSE_31B, data).stage(6, 11))   # here it is the probe

    def test_experts_need_ram(self):
        data = card("B", EXPERTS_26B, "last", 7900, B, 4096, ram_rate=B_RAM).data
        self.assertEqual(Card(EXPERTS_26B, data).stage(0, 30)["in_ram"], 18)
        self.assertIsNone(Card(EXPERTS_26B, dict(data, ram=4096 + 17 * 291)).stage(0, 30))   # room for the experts of 17 blocks, and 18 must go

    def test_steadiness(self):
        a, b = pair_33b()
        cuts = {(name, change): p["cuts"] for name, change, p in steady(DENSE_33B, [a.data, b.data], 1.15)}
        self.assertEqual((cuts["A", "15% faster"], cuts["A", "15% slower"]), ([51], [46]))
        plan = pick(DENSE_33B, [a, b])
        text = "\n".join(page("33B", DENSE_33B, [a, b], plan, best(DENSE_33B, [a, b])) + [moves(plan, steady(DENSE_33B, [a.data, b.data], 1.15))])
        for words in ("PROPOSAL, not confirmed", "blocks 0 to 48", "blocks 49 to 51, guesser", "26.8 tokens per second (24.3 to 29.9)", "ASSUMED", "between 46 and 51", "13,943 of 15,000 MiB"):
            self.assertIn(words, text)


class TestAdvice(unittest.TestCase):
    """What the page says besides the plan."""

    def page(self, size, cards, plain=None):
        return "\n".join(page("x", size, cards, pick(size, cards), best(size, cards), plain=plain))

    def three(self, b, guesser=None):
        return [card("A", DENSE_33B_Q4, "far", 15000, A, 2048), card("C", DENSE_33B_Q4, "far", 7900, C, 2048), card("B", DENSE_33B_Q4, "last", b, B, 2048, guesser=guesser)]

    def test_what_the_guesser_costs(self):
        """It takes the room of a third machine here, and 18 percent of the plain speed."""
        text = self.page(DENSE_33B_Q4, self.three(7900, SMALLER_TWIN))
        self.assertIn("2,900 MiB on B", text)
        self.assertIn("one machine less may be enough", text)
        self.assertIn("B.plain.json", text)
        text = self.page(DENSE_33B_Q4, self.three(7900, SMALLER_TWIN), pick(DENSE_33B_Q4, self.three(7900)))
        self.assertIn("Without a guesser: 2 machines (A, B, cut at 36), 17.3 tokens per second", text)
        self.assertNotIn("B.plain.json", text)
        self.assertNotIn("guesser", self.page(DENSE_33B_Q4, self.three(7900)))

    def test_almost_enough_with_one_machine_less(self):
        """Two machines are faster than these three, and only 10 MiB are missing. So say it."""
        cards = self.three(7100)
        self.assertEqual(len(pick(DENSE_33B_Q4, cards)["parts"]), 3)
        near = closest(DENSE_33B_Q4, cards, 2)
        self.assertEqual((near["names"], near["cuts"], near["who"]), (["A", "B"], [37], ["B"]))
        self.assertAlmostEqual(near["missing"], 10, delta=1)
        self.assertIn("2 machines (A, B, cut at 37): about 10 MiB short on B", self.page(DENSE_33B_Q4, cards))
        enough = [cards[0], Card(DENSE_33B_Q4, dict(self.three(7120)[2].data))]   # and with 20 MiB more it is true
        self.assertEqual(pick(DENSE_33B_Q4, enough)["cuts"], [37])
        self.assertNotIn("short on", self.page(DENSE_33B_Q4, self.three(7900)))
        b = card("B", DENSE_4B, "last", 3900, B, 4096)   # here B alone misses 150 MiB, and would be slower than both: nobody has to know
        cards = [card("A", DENSE_4B, "far", 15000, A, 4096), b]
        self.assertTrue(0 < closest(DENSE_4B, cards, 1)["missing"] < 200)
        self.assertEqual(names(pick(DENSE_4B, cards)), ["A", "B"])
        self.assertNotIn("short on", self.page(DENSE_4B, cards))
        self.assertNotIn("short on", self.page(DENSE_33B_Q4, self.three(6000)))   # 875 MiB on A and B together: that is no browser window

    def test_the_closest_of_all_cuts(self):
        rnd = random.Random(3)
        for i in range(12):
            size = TestManyClusters.model(rnd, experts=i % 3 == 0)
            size.update({key: size[key][:14] for key in ("block", "experts", "probe", "kv")}, blocks=14)
            names_ = "XYZ"[:rnd.choice((1, 2, 3))]
            try:
                cards = [card(name, size, "last" if name == names_[-1] else "far", rnd.choice((1500, 2000, 3000)), (1, 5), 2048, ram=9000, ram_rate=50) for name in names_]
            except ValueError:
                continue
            every = []
            for cuts in itertools.combinations(range(1, 14), len(cards) - 1):
                every.append(sum(c.nearly(a, b)[0] for c, a, b in zip(cards, (0, *cuts), (*cuts, 14))))
            self.assertAlmostEqual(closest(size, cards, len(cards))["missing"], min(every), places=6)

    def test_another_machine_that_may_do_it_alone(self):
        """D could hold the whole 4B and is faster than B, but was only measured as a far machine."""
        d, c, b = card("D", DENSE_4B, "far", 7900, (1.0, 3.4), 4096), card("C", DENSE_4B, "far", 7900, C, 4096), card("B", DENSE_4B, "last", 7900, B, 4096)
        text = self.page(DENSE_4B, [d, b])
        self.assertIn("D may have room for the whole model. Its line says about 105.6 tokens per second alone, and nobody has measured that", text)
        self.assertNotIn("may have room", self.page(DENSE_4B, [d, card("D", DENSE_4B, "last", 7900, (1.0, 3.4), 4096), b]))
        self.assertNotIn("may have room", self.page(DENSE_4B, [c, b]))      # C has the room too, and is much slower
        self.assertNotIn("may have room", self.page(DENSE_33B, pair_33b()))


class TestManyClusters(unittest.TestCase):
    def test_the_fast_search_finds_what_a_slow_one_finds(self):
        """Every cut one by one, and then the rule as it stands in `best`, against the arrays."""
        rnd = random.Random(5)
        for i in range(40):
            size = self.model(rnd, experts=i % 4 == 0)
            size.update({key: size[key][:16] for key in ("block", "experts", "probe", "kv")}, blocks=16)
            guesser, cards = dict(source="1" * 16, ms=rnd.uniform(3, 20), mib=300) if i % 2 else None, []
            for name, role in (("X", "far"), ("Y", "far"), ("Z", "last"), ("Y", "last")):
                try:
                    cards.append(card(name, size, role, rnd.choice((2000, 3000, 4500, 7900)), (rnd.uniform(0.3, 1.5), rnd.uniform(1, 9)), 2048, ram_rate=40, guesser=guesser if role == "last" else None))
                except ValueError:
                    pass
            slow = {}
            for last in (c for c in cards if c.role == "last"):
                others = [c for c in cards if c.role == "far" and c.name != last.name]
                for n in range(len(others) + 1):
                    for far in itertools.combinations(others, n):
                        for cuts in itertools.combinations(range(1, 16), n):
                            stages = [c.stage(a, b) for c, a, b in zip((*far, last), (0, *cuts), (*cuts, 16))]
                            if all(stages):
                                ms, network = [s["ms"] for s in stages], n * TRIP_MS + rows_ms(size, n)
                                turns, slowest = sum(ms) + network, max(*ms[:-1], ms[-1] + (guesser["ms"] if guesser else 0), 0)
                                slow.setdefault(n + 1, []).append((min(turns, math.sqrt(turns * slowest)) if guesser else turns, min(s["spare"] for s in stages), names(dict(parts=stages)), list(cuts)))
            fast = best(size, cards)
            self.assertEqual(list(fast), sorted(slow))
            self.assertEqual(len(list(plans(size, cards))), sum(map(len, slow.values())))
            for n, found in slow.items():
                top = min(found)[0]
                want = max((x for x in found if x[0] <= 1.02 * top), key=lambda x: (x[1], -x[0]))
                self.assertEqual((names(fast[n]), fast[n]["cuts"]), (want[2], want[3]))
                self.assertAlmostEqual(fast[n]["rank"], want[0], places=9)

    def test_loss_and_memory(self):
        """Two or three machines with any speed, some with a guesser, some whose card has up to 1,500 MiB less than it says.
        No plan may be over a real limit. And how much slower is our choice than the best plan that we could have chosen?
        With seed 7 one of these clusters goes over its limit as soon as a plan may need 1 percent more than a card has really held."""
        for noise in (0, 0.03, 0.08):
            rnd, losses, without = random.Random(7), [], 0
            for i in range(600):
                size, toys = self.model(rnd, experts=i % 3 == 0), {}
                last = rnd.choice((1, 1, 2))
                for j in range(last + 1):
                    guesser = dict(source="1" * 16, ms=rnd.uniform(3, 20), mib=round(rnd.uniform(700, 2500))) if j == last and i % 2 else None
                    toys[f"M{j}"] = ToyCard(size, "last" if j == last else "far", rnd.choice((5800, 7900, 11700, 15700, 23500)), (rnd.uniform(0.3, 1.5), rnd.uniform(1, 9)), 2048,
                                            ram=rnd.choice((20000, rnd.uniform(5000, 20000))), ram_rate=rnd.uniform(25, 90), guesser=guesser, noise=noise,
                                            lie=rnd.choice((0, 0, 0, rnd.uniform(0, 1500))), rnd=rnd)
                try:
                    cards = [Card(size, toy.measured(name)) for name, toy in toys.items()]
                    found = list(plans(size, cards))
                except ValueError:
                    found = []
                if not found:
                    without += 1
                    continue

                def real(plan):
                    ms = [toys[s["name"]].ms(s["first"], s["end"], s["in_ram"]) for s in plan["parts"]]
                    turns = sum(ms) + plan["network"]
                    return min(turns, math.sqrt(turns * max(*ms[:-1], ms[-1] + guesser["ms"], 0))) if guesser else turns
                chosen = pick(size, cards)
                for s in chosen["parts"]:
                    toy = toys[s["name"]]
                    self.assertLessEqual(toy.need(s["first"], s["end"], s["in_ram"]), toy.free - toy.lie)
                losses.append(real(chosen) / min(map(real, found)) - 1)
            self.assertLess(without, 60)
            self.assertLess(statistics.median(losses), 0.001)
            self.assertLessEqual(sorted(losses)[int(0.9 * len(losses))], 0.03)

    @staticmethod
    def model(rnd, experts):
        n, usual = rnd.randint(20, 60), rnd.uniform(50, 420) * 2**20
        block = [round(usual * rnd.uniform(0.85, 1.15)) for _ in range(n)]
        inside = [round(0.85 * b) if experts else 0 for b in block]
        return dict(DENSE_4B, blocks=n, block=block, experts=inside, probe=[round((b - x) * (0.6 if experts else 0.22)) for b, x in zip(block, inside)], kv=[4096] * n,
                    width=4096, output=round(rnd.uniform(150, 800) * 2**20), used=1 / 16 if experts else 1)


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.size = before(DENSE_33B)
        self.cards = pair_33b(self.size, 15700, None)
        self.datas = [c.data for c in self.cards]
        self.plan = next(p for p in plans(self.size, self.cards) if p["cuts"] == [49])

    def test_confirmed(self):
        result = check(self.size, self.datas, self.plan, [row(29.62)] * 3)
        self.assertEqual(result["state"], "confirmed")
        self.assertEqual([round(d["factor"], 2) for d in result["cards"]], [1.0, 0.95])
        self.assertAlmostEqual(result["network_ms"], 1.15, delta=0.01)
        self.assertIsNone(again(self.size, result))
        self.assertNotIn("factor", self.datas[0])   # the measurements themselves stay as they were

    def test_over_the_memory(self):
        result = check(self.size, self.datas, self.plan, [row(140)])
        self.assertEqual(result["state"], "over the graphics memory on A")
        new = again(self.size, result)
        self.assertEqual(new["cuts"], [45])
        self.assertIn("limit", result["cards"][0])
        self.assertLessEqual(new["parts"][0]["need"], self.plan["parts"][0]["need"] - 600)

    def test_a_small_gain_is_not_worth_a_new_copy(self):
        """A is a little faster than planned, so a later cut would win by less than 5 percent. Nobody copies 15 GB for that."""
        size, cards = DENSE_33B, pair_33b()
        datas, plan = [c.data for c in cards], pick(DENSE_33B, cards)
        result = check(size, datas, plan, [row(plan["parts"][0]["ms"] * 0.93, last=plan["parts"][1]["ms"], network=plan["network"])])
        self.assertGreater(pick(size, [Card(size, d) for d in result["cards"]])["cuts"], [49])
        self.assertIsNone(again(size, result))

    def test_slower(self):
        result = check(self.size, self.datas, self.plan, [row(36, last=9.5)])
        self.assertEqual(result["state"], "slower than planned")
        self.assertIn("The largest miss: A, 6.4 ms", "\n".join(verdict(document(self.size, self.datas, self.plan, 1.15), result)))

    def test_a_tiny_stage_is_not_called_too_full(self):
        """0.9 ms instead of 0.5 is more than 1.6 times the plan, and means nothing."""
        plan = dict(self.plan, parts=[dict(self.plan["parts"][0], ms=0.5), self.plan["parts"][1]])
        self.assertGreater(0.9, CLIFF * 0.5)
        self.assertNotIn("over", check(self.size, self.datas, plan, [row(0.9)])["state"])

    def test_a_slower_network_moves_the_choice(self):
        """The run has measured 20 ms per far stage. Then one machine that was 20 percent slower than two wins."""
        size = DENSE_4B
        cards = [card("C", size, "far", 7900, (1.0, 1.5), 4096), card("B", size, "last", 7900, B, 4096)]
        datas, plan = [c.data for c in cards], pick(size, cards)
        self.assertEqual(names(plan), ["C", "B"])
        ms = [s["ms"] for s in plan["parts"]]
        for network, want in ((plan["network"], None), (20, ["B"])):
            result = check(size, datas, plan, [row(ms[0], last=ms[1], network=network)])
            new = again(size, result)
            self.assertEqual(new and names(new), want)

    def test_a_far_stage_says_what_cannot_be(self):
        """Its time comes over the wire. 0 gave CONFIRMED once, and 655.35, the largest number there is, a network with -651.6 ms."""
        for ms, last, said in ((0.0, 7.85, "A reported 0.0 ms"), (655.35, 7.85, "A reported 655.4 ms"), (60, 7.85, "a whole word took 38.9 ms"), (0.01, 7.85, "no small error")):
            honest = row(29.62, last=last)
            rows = [dict(honest, stages=[[127, ms]])] * 2 + [honest] * (2 if ms == 60 else 0)   # one impossible text among good ones is enough
            with self.assertRaises(ValueError) as caught:
                check(self.size, self.datas, self.plan, rows)
            self.assertIn(said, str(caught.exception))
        check(self.size, self.datas, self.plan, [dict(row(29.62), stages=[[127, 30.9]])])   # all of the network, but not more

    def test_never_a_plan_that_is_slower_than_the_run(self):
        """A is called too full, and the only other plan would write half as fast as this run did."""
        size = DENSE_4B
        cards = [card("C", size, "far", 7900, (0.2, 0.5), 4096), card("B", size, "last", 7900, (1.0, 9.0), 4096)]
        plan, datas = pick(size, cards, 2), [c.data for c in cards]
        ms = [s["ms"] for s in plan["parts"]]
        result = check(size, datas, plan, [row(ms[0] * 1.6 + 2.1, last=ms[1], network=plan["network"])])
        self.assertIn("over the graphics memory on C", result["state"])
        new = again(size, result)
        self.assertTrue(new is None or new["turns"] < result["turn"])
        result["cards"][0]["limit"] = 0   # now C can hold nothing
        self.assertIsNone(again(size, result))

    def test_a_run_without_words(self):
        with self.assertRaises(ValueError):
            check(self.size, self.datas, self.plan, [row(29, passes=0)])

    def test_guess_or_not(self):
        def rows(**modes):
            return [dict(mode=m, task=t, per_second=v) for m, values in modes.items() for t, v in zip(("code-edit", "story"), values) for _ in range(2)]
        mode, text = guess_or_not(rows(plain=(25, 25), copying=(90, 24.5), guessing=(120, 23)))
        self.assertEqual(mode, "guessing")
        self.assertIn("story (-8%)", " ".join(text))
        self.assertEqual(guess_or_not(rows(plain=(25, 25), copying=(25.3, 25.3), guessing=(30, 20)))[0], "plain")
        self.assertEqual(guess_or_not(rows(plain=(25, 25), copying=(0, 25)))[0], "plain")


class TestThreeMachines(unittest.TestCase):
    def setUp(self):
        self.size = DENSE_31B
        self.cards = [card("A", self.size, "far", 10500, A, 4096), card("C", self.size, "far", 7900, C, 4096), card("B", self.size, "last", 7900, B, 4096)]
        self.datas, self.plan = [c.data for c in self.cards], pick(self.size, self.cards)

    def test_every_machine_gets_its_own_correction(self):
        ms = [s["ms"] for s in self.plan["parts"]]
        result = check(self.size, self.datas, self.plan, [row(ms[0] * 1.1, ms[1] * 0.9, last=ms[2], network=self.plan["network"])])
        self.assertEqual([round(d["factor"], 2) for d in result["cards"]], [1.1, 0.9, 1.0])
        self.assertAlmostEqual(result["network_ms"], 1.15, delta=0.01)   # per far stage, without the rows, which are counted apart
        result = check(self.size, self.datas, self.plan, [row(ms[0], ms[1] * 5, last=ms[2])])
        self.assertEqual(result["state"], "over the graphics memory on C")
        self.assertEqual(["limit" in d for d in result["cards"]], [False, True, False])

    def test_the_lines(self):
        lines = commands(self.size, self.datas, self.plan, "/models/my big one.gguf", "plan.json", "gemma4", dict(A=("192.0.2.1", 50100), B=("192.0.2.2", 50100)))
        text = [line for _, line in lines]
        self.assertEqual([where for where, _ in lines], ["On the machine that has the model", "Copy", "Copy", "On A", "On C", "On B"])
        self.assertIn('slice "/models/my big one.gguf" --at 28 43 --out parts', text[0])
        self.assertIn("--listen 192.0.2.1:50100 --allow 192.0.2.2", text[3])
        self.assertIn('"my big one.stage2of3.gguf"', text[4])
        self.assertIn("--listen C_ADDRESS:50100", text[4])
        self.assertIn('"parts/my big one.stage3of3.gguf"', text[5])
        self.assertIn("--stage 192.0.2.1:50100 --stage C_ADDRESS:50100", text[5])

    def test_a_file_name_is_only_a_name(self):
        """Tried in cmd, PowerShell and sh: in double quotes these mean something in at least one of them, so they are never printed."""
        for name in ("x$(calc).gguf", "x`calc`.gguf", 'x";calc;".gguf', "x%OS%.gguf", "x!calc.gguf", "x\u201d;calc;\u201c.gguf", "Model$1 & calc & rem .gguf", "x\ncalc.gguf", "x\x1b[2J.gguf", "x\uff02.gguf"):
            self.assertEqual(plain_name(name, "other"), "other")
            text = "\n".join(line for _, line in commands(self.size, self.datas, self.plan, "folder/" + name, name + ".json", engine=name, guesser=name))
            self.assertNotIn("calc", text)
            self.assertFalse(re.search(r"[$`!%<>|^'\\\x00-\x09\x0b-\x1f\u201c\u201d\uff02]", text), text)
            self.assertIn("latarnik slice SIMPLE_NAME.gguf --at 28 43", text)
            self.assertIn("parts/SIMPLE_NAME.stage3of3.gguf", text)
        for name in ("Bob's model.gguf", "R&D; x.gguf", "x (1) [2] {3}, a+b.gguf", "za\u017c\u00f3\u0142\u0107.gguf"):   # and these are safe in double quotes
            self.assertEqual(plain_name(name, "other"), name)
            self.assertIn(quoted([name]), (name, f'"{name}"'))
            self.assertEqual(shlex.split(quoted(["slice", name, "--at"])), ["slice", name, "--at"])
        self.assertEqual(plain_name("C:\\My llama\\", "FOLDER"), "C:/My llama/" if os.name == "nt" else "FOLDER")

    def test_the_lines_in_real_shells(self):
        """Every kind of name that we do print comes back whole from every command window that this computer has."""
        names_ = ["Bob's model.gguf", "R&D; x.gguf", "a (1) [2] {3}, b+c=d @ ~ #1.gguf", "C:/My llama/", "a-b_c.gguf"]
        self.assertEqual([plain_name(n, "") for n in names_], names_)
        line, ran = quoted([plain_name(sys.executable, "python"), "-c", "import json, sys; print(json.dumps(sys.argv[1:]))", *names_]), 0
        windows = [["sh", "-c", line]] if os.name != "nt" else [f'cmd /d /s /c "{line}"', ["powershell", "-NoProfile", "-Command", "& " + line]]
        for window in windows:
            if shutil.which(window.split()[0] if isinstance(window, str) else window[0]):
                out = subprocess.run(window, capture_output=True, text=True, timeout=60)
                self.assertEqual(json.loads(out.stdout), names_, (window, out.stderr))
                ran += 1
        self.assertTrue(ran)


class TestStory(unittest.TestCase):
    def test_a_card_that_lies(self):
        """Measure, plan, run: too slow, because something else has taken 1,200 MiB since. Plan again, run again: confirmed."""
        size = DENSE_33B
        far, last = ToyCard(size, "far", 15000, A, 2048), ToyCard(size, "last", 7900, B, 2048)
        datas = [far.measured("A"), last.measured("B")]
        plan, states = pick(size, [Card(size, d) for d in datas]), []
        far.lie = 1200
        for _ in range(3):
            (one, two), network = plan["parts"], plan["network"]
            result = check(size, datas, plan, [row(far.ms(one["first"], one["end"], 0), last=last.ms(two["first"], two["end"], 0), network=network)])
            states.append(result["state"])
            datas, new = result["cards"], again(size, result)
            if not new:
                break
            plan = new
        self.assertEqual(states, ["over the graphics memory on A", "confirmed"])
        self.assertLessEqual(far.need(one["first"], one["end"], 0), far.free - far.lie)


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.a, self.b = (os.path.join(self.folder.name, x) for x in ("A.json", "B.json"))
        self.cards = [c.data for c in pair_33b()]
        for path, d in zip((self.a, self.b), self.cards):
            save(path, d)

    def tearDown(self):
        self.folder.cleanup()

    def refused(self, words, change=None, paths=None, size=DENSE_33B, which=0):
        if change is not None:
            save((self.a, self.b)[which], dict(self.cards[which], **change))
        with self.assertRaises(ValueError) as caught:
            read_cards(size, paths or (self.a, self.b))
        self.assertIn(words, str(caught.exception))

    def test_good_cards_come_back_as_they_were(self):
        datas, warnings = read_cards(DENSE_33B, (self.a, self.b))
        self.assertEqual(datas, json.loads(json.dumps(self.cards)))
        self.assertEqual(warnings, [])

    def test_refusals(self):
        self.refused("incomplete: measure A again", dict(complete=False))
        self.refused("A was measured with context 1024, and B with 2048", dict(context=1024))
        self.refused("batch", dict(batch=256))
        self.refused("newer Latarnik", dict(latarnik_card=2))
        self.refused("was measured with model ffff", dict(source="f" * 16))
        self.refused("--last", {}, paths=(self.a,))
        self.refused("the same machine in the same role", {}, paths=(self.a, self.a, self.b))
        for key, value in (("name", "../x"), ("name", "A; rm -rf ~"), ("name", 7), ("free", -1), ("free", True), ("free", 1.5), ("ram", float("nan")), ("threads", "4 & calc"), ("threads", 10**9),
                           ("gpu", "x\x1b[2J"), ("engine", ["a"]), ("role", "both"), ("points", 5), ("points", [5]), ("guesser", "x")):
            self.refused("I cannot use", {key: value})
        p = self.cards[0]["points"][0]
        for change in (dict(ms=float("inf")), dict(ms=float("nan")), dict(ms=-1), dict(ms=0), dict(first=-1), dict(end=52), dict(end=500), dict(first=1), dict(in_ram=9), dict(used="much"), dict(ok=1), dict(windows=[0])):
            self.refused("I cannot use", dict(points=[dict(p, **change)]))
        with open(self.a, "w", encoding="utf-8") as f:
            f.write("[1, 2")
        self.refused("I cannot use")
        save(self.a, {k: v for k, v in self.cards[0].items() if k != "free"})
        self.refused("'free' is missing")

    def test_how_many_and_how_alike(self):
        many = []
        for name in "CDEFG":
            many.append(os.path.join(self.folder.name, name + ".json"))
            save(many[-1], dict(self.cards[0], name=name))
        self.assertEqual(len(read_cards(DENSE_33B, (*many[:4], self.b))[0]), 5)
        self.refused("up to 5 machines", {}, paths=(*many, self.b))
        save(many[0], dict(self.cards[1], name="C", guesser=SMALL))
        self.refused("different guessers", {}, paths=(self.a, self.b, many[0]))
        save(many[0], dict(self.cards[1], guesser=None))   # B once with a guesser and once without: that is a comparison
        self.assertEqual(len(read_cards(DENSE_33B, (self.a, self.b, many[0]))[0]), 3)
        self.refused("the same machine in the same role", {}, paths=(self.a, self.b, many[0], many[0]))

    def test_other_code_is_a_warning(self):
        save(self.a, dict(self.cards[0], code="f" * 12))
        self.assertIn("A was measured with other code", read_cards(DENSE_33B, (self.a, self.b))[1][0])

    def test_one_size_is_not_enough(self):
        with self.assertRaises(ValueError) as caught:
            Card(DENSE_33B, dict(self.cards[0], points=self.cards[0]["points"][:1]))
        self.assertIn("A: only the smallest stage ran well", str(caught.exception))

    def test_unknown_keys_do_not_survive(self):
        save(self.a, dict(self.cards[0], run="calc.exe", points=[dict(p, run="calc.exe") for p in self.cards[0]["points"]]))
        self.assertNotIn("calc", json.dumps(read_cards(DENSE_33B, (self.a, self.b))[0]))

    def test_a_plan_with_a_bad_number_is_refused(self):
        cards = [Card(DENSE_33B, d) for d in self.cards]
        path = os.path.join(self.folder.name, "plan.json")
        good = json.loads(json.dumps(document(DENSE_33B, self.cards, pick(DENSE_33B, cards), 1.15)))

        def refused(doc, what):
            save(path, doc)
            with self.assertRaises(ValueError, msg=what) as caught:
                read_plan(path)
            self.assertIn("I cannot use", str(caught.exception))
        for key in ("network_ms", "network", "turns", "latarnik_plan"):
            for bad in (-1, float("nan"), float("inf"), "1", None, True):
                refused(dict(good, **{key: bad}), (key, bad))
        for key in ("first", "end", "in_ram", "ms", "band", "need", "spare"):
            for bad in (float("nan"), float("-inf"), 1e12, -1e12, "1", None, True):
                refused(dict(good, parts=[dict(good["parts"][0], **{key: bad}), good["parts"][1]]), (key, bad))
        refused(dict(good, parts=[dict(good["parts"][0], ms=0), good["parts"][1]]), "ms 0")
        refused(dict(good, plain=[1, "2", 3]), "plain")
        for key, values in (("factor", (0, -1, 0.04, 21, float("nan"), "1")), ("limit", (-1, float("nan"), float("inf"), "1"))):
            for bad in values:
                refused(dict(good, cards=[dict(good["cards"][0], **{key: bad}), good["cards"][1]]), (key, bad))
                save(self.a, dict(self.cards[0], **{key: bad}))
                with self.assertRaises(ValueError, msg=(key, bad)):
                    read_cards(DENSE_33B, (self.a, self.b))
        save(path, dict(good, cards=[dict(good["cards"][0], factor=0.95, limit=13000), good["cards"][1]]))
        self.assertEqual((read_plan(path)["cards"][0]["factor"], read_plan(path)["cards"][0]["limit"]), (0.95, 13000))

    def test_nothing_is_written_that_would_be_refused(self):
        plan = pick(DENSE_33B, [Card(DENSE_33B, d) for d in self.cards])
        for network in (-3.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                document(DENSE_33B, self.cards, plan, network)

    def test_a_plan_comes_back_and_gives_the_same_plan(self):
        cards = [Card(DENSE_33B, d) for d in self.cards]
        plan, path = pick(DENSE_33B, cards), os.path.join(self.folder.name, "plan.json")
        save(path, document(DENSE_33B, self.cards, plan, 1.15))
        doc = read_plan(path)
        self.assertEqual(doc["state"], "proposal")
        self.assertEqual(pick(doc["model"], [Card(doc["model"], d) for d in doc["cards"]])["cuts"], doc["cuts"])
        save(path, dict(doc, parts=[dict(doc["parts"][0], name="Z")]))
        with self.assertRaises(ValueError):
            read_plan(path)

    def test_a_file_that_somebody_holds_for_a_moment(self):
        """Seen on Windows: a virus scanner opens a new file, and the next rename is refused. A measurement must not die of that."""
        real, calls = os.replace, []

        def replace(a, b):
            calls.append(a)
            if len(calls) < 4:
                raise PermissionError("Access is denied")
            real(a, b)
        with mock.patch("latarnik.plan.os.replace", replace):
            save(self.a, {"new": 1})
        with open(self.a, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"new": 1})

    def test_an_interrupted_write_leaves_the_old_file(self):
        with open(self.a, "rb") as f:
            old = f.read()
        with mock.patch("latarnik.plan.json.dump", side_effect=lambda data, f, **_: (f.write('{"half'), 1 / 0)):
            with self.assertRaises(ZeroDivisionError):
                save(self.a, {"new": 1})
        with open(self.a, "rb") as f:
            self.assertEqual(f.read(), old)


if __name__ == "__main__":
    unittest.main()
