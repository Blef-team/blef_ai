"""Naming a category before naming a set within it.

Sampling a set straight off the ladder makes a category as attractive as the sum
of its members, so on a forty-card deck the ninety full houses outdraw the four
flushes on size alone. These cover scoring a category by the claim it would
produce instead — an expectation over its sets, on the terms a single set is
scored by — and that leaving the step out changes nothing.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conservative_deceptive_ai import agent as deceptive  # noqa: E402
from shared.ai import heuristic  # noqa: E402
from shared.ai.weights import by_category  # noqa: E402
from shared.rules import probabilities as probs, sets, state  # noqa: E402
from tests.fixtures_misplays import ACE_IS_PUBLIC, BLUFF_IS_THE_MOVE  # noqa: E402


class TestTierRanges(unittest.TestCase):

    def test_they_cover_every_set_once_and_in_order(self):
        for deck_size in sets.DECK_SIZES:
            ranges = sets.tier_ranges(deck_size)
            covered = [i for start, end in ranges for i in range(start, end)]
            self.assertEqual(covered, list(range(sets.anchors(deck_size).check)),
                             f"deck {deck_size}")


class TestScoringACategory(unittest.TestCase):
    """One narrow category holding a good set, one wide one holding three poor ones."""

    RANGES = ((0, 1), (1, 4))
    VALUES = [0.8, 0.3, 0.3, 0.3]
    TERMS = ((VALUES, 1.0),)

    def test_no_terms_leaves_the_ladder_alone(self):
        self.assertEqual(by_category(self.VALUES, self.RANGES, ()), self.VALUES)

    def test_the_claim_a_category_would_produce_puts_that_back(self):
        stepped = by_category(self.VALUES, self.RANGES, self.TERMS)
        self.assertGreater(stepped[0], sum(stepped[1:]))

    def test_a_category_holding_one_set_is_scored_as_that_set(self):
        # Two categories of one set each have nothing to aggregate, so their ratio
        # is the ratio of their weights and no exponent can move it.
        ranges = ((0, 1), (1, 2))
        values = [0.25, 0.75]
        weights = [v ** 4.0 for v in values]
        stepped = by_category(weights, ranges, ((values, 4.0),))
        self.assertAlmostEqual(stepped[1] / stepped[0], weights[1] / weights[0])

    def test_the_order_inside_a_category_is_untouched(self):
        values = [0.4, 0.1, 0.3, 0.2]
        weights = [v ** 2.0 for v in values]
        stepped = by_category(weights, self.RANGES, ((values, 2.0),))
        self.assertAlmostEqual(stepped[2] / stepped[1], weights[2] / weights[1])
        self.assertAlmostEqual(stepped[3] / stepped[1], weights[3] / weights[1])

    def test_a_category_with_nothing_live_stays_struck_out(self):
        stepped = by_category([0.5, 0.0, 0.0, 0.0], self.RANGES, ((self.VALUES, 1.0),))
        self.assertEqual(stepped[1:], [0.0, 0.0, 0.0])


class TestOnRealBoards(unittest.TestCase):
    """Constructed ladders are too flat to show what the width does."""

    BOARDS = (("a public ace", ACE_IS_PUBLIC), ("a board worth lying on", BLUFF_IS_THE_MOVE))

    def _weights(self, game_state, stepped):
        table = state.read(game_state, game_state["cp_nickname"])
        bar = table.ladder.set_id if table.ladder else -1
        ranges = sets.tier_ranges(table.deck_size)
        return ranges, heuristic.sampling_weights(
            probs.existence_vector(table, 0, above=bar),
            probs.generic_vector(game_state, above=bar),
            deceptive.ALPHA, deceptive.BETA, ranges if stepped else ())

    def test_mass_moves_from_the_spread_category_to_the_concentrated_one(self):
        # Which way a category goes turns on how its mass is spread, not on how many
        # sets it holds: one whose weight sits on a single set is worth that set
        # either way, and one carrying it across many is worth less than their sum.
        # Width is what makes the second common.
        for label, board in self.BOARDS:
            ranges, flat = self._weights(board, False)
            _, stepped = self._weights(board, True)
            live = [r for r in ranges if sum(flat[r[0]:r[1]]) > 1e-9]
            self.assertGreater(len(live), 1, label)

            def share(category):
                start, end = category
                return max(flat[start:end]) / sum(flat[start:end])

            spread, peaked = min(live, key=share), max(live, key=share)
            self.assertLess(sum(stepped[spread[0]:spread[1]]),
                            sum(flat[spread[0]:spread[1]]), label)
            self.assertGreater(sum(stepped[peaked[0]:peaked[1]]),
                               sum(flat[peaked[0]:peaked[1]]), label)

    def test_it_is_still_a_distribution(self):
        for label, board in self.BOARDS:
            _, stepped = self._weights(board, True)
            self.assertAlmostEqual(sum(stepped), 1.0, msg=label)


if __name__ == "__main__":
    unittest.main()
