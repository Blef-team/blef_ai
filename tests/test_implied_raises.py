"""Raising to a claim the standing guess would guarantee.

Conditioning on an opponent's guess is evidence about the deck, except for the
claims that guess implies outright: there it asserts the very thing a check
disputes, and the two arms are then compared across contradictory readings of one
fact. These cover weighing those claims by our own cards instead, and leaving
every raise that stands on its own alone.
"""

import collections
import random
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conservative_deceptive_ai import agent as deceptive  # noqa: E402
from conservative_deceptive_ai.agent import ConservativeDeceptiveAgent  # noqa: E402
from shared.rules import probabilities as probs, sets, state  # noqa: E402
from tests.fixtures_misplays import RAISE_NEEDS_THEIR_ACES, THE_KINGS_ARE_OURS  # noqa: E402

SEEDS = 60


def moves(board, **dials):
    out = []
    for seed in range(SEEDS):
        random.seed(seed)
        out.append(ConservativeDeceptiveAgent.determine_action(board, **dials)["final_action"])
    return out


class TestTheBoardItLostOn(unittest.TestCase):
    """Three aces claimed against a seat holding none, with three cards unseen."""

    def test_its_own_cards_all_but_rule_the_claim_out(self):
        table = state.read(RAISE_NEEDS_THEIR_ACES, RAISE_NEEDS_THEIR_ACES["cp_nickname"])
        self.assertLess(probs.standing_probability(table), 0.05)

    def test_it_checks_rather_than_raising_on_their_aces(self):
        kinds = {move["kind"] for move in moves(RAISE_NEEDS_THEIR_ACES)}
        self.assertEqual(kinds, {"check"})

    def test_trusting_the_claim_is_what_made_it_raise(self):
        kinds = [move["kind"] for move in moves(RAISE_NEEDS_THEIR_ACES, implied_honestly=False)]
        self.assertIn("bet", kinds)

    def test_the_raises_it_was_choosing_between_were_all_on_those_aces(self):
        bets = [m for m in moves(RAISE_NEEDS_THEIR_ACES, implied_honestly=False) if m["kind"] == "bet"]
        self.assertTrue(bets)
        for move in bets:
            detail = sets.set_details(move["set_id"], 24)
            self.assertEqual(detail["set_type"], "Full house")
            self.assertEqual(detail["detail_1"], 5, "the triple is aces, which it does not hold")


class TestTheRaiseThatStandsOnItsOwn(unittest.TestCase):
    """The same claim one round later, answered by a seat holding the kings."""

    def test_it_still_raises(self):
        kinds = collections.Counter(m["kind"] for m in moves(THE_KINGS_ARE_OURS))
        self.assertGreater(kinds["bet"], SEEDS * 0.8)

    def test_the_claim_it_settles_on_is_one_its_own_cards_carry(self):
        # It samples a policy, so the tail holds weaker claims; what the rule has to
        # leave alone is the raise it actually makes.
        table = state.read(THE_KINGS_ARE_OURS, THE_KINGS_ARE_OURS["cp_nickname"])
        own = probs.existence_vector(table, 0)
        named = collections.Counter(m["set_id"] for m in moves(THE_KINGS_ARE_OURS) if m["kind"] == "bet")
        self.assertTrue(named)
        favourite = named.most_common(1)[0][0]
        self.assertGreater(own[favourite], 0.5, sets.set_details(favourite, 24))

    def test_the_rule_leaves_it_where_it_was(self):
        with_rule = collections.Counter(m["kind"] for m in moves(THE_KINGS_ARE_OURS))
        without = collections.Counter(m["kind"] for m in moves(THE_KINGS_ARE_OURS, implied_honestly=False))
        self.assertAlmostEqual(with_rule["bet"] / SEEDS, without["bet"] / SEEDS, delta=0.1)


class TestWhatTheClaimDoesNotLicense(unittest.TestCase):
    """The standing guess is public, so it belongs in what the table would credit —
    but only where the table is who is being read."""

    def test_the_lie_does_not_borrow_credibility_from_their_claim(self):
        # Everyone who heard three aces claimed would credit a full house on aces.
        # Everyone except the seat that claimed it, which is the seat about to answer.
        kinds = {move["kind"] for move in moves(RAISE_NEEDS_THEIR_ACES)}
        self.assertEqual(kinds, {"check"})

    def test_the_floor_is_read_from_what_is_public_alone(self):
        board = RAISE_NEEDS_THEIR_ACES
        table = state.read(board, board["cp_nickname"])
        bar = table.ladder.set_id if table.ladder else -1
        public = probs.generic_vector(board, above=bar)
        told = probs.generic_vector(board, above=bar, told=True)
        self.assertGreater(told[64], public[64], "the claim does lift what it implies")
        self.assertNotEqual(probs.certain_floor(public, deceptive.BET_FLOOR),
                            probs.certain_floor(told, deceptive.BET_FLOOR),
                            "a board where the two floors part is what gives the check below its teeth")
        with patch.object(probs, "certain_floor", wraps=probs.certain_floor) as floor:
            ConservativeDeceptiveAgent.determine_action(board)
        self.assertTrue(floor.call_args_list)
        for call in floor.call_args_list:
            self.assertEqual(list(call.args[0]), list(public))


if __name__ == "__main__":
    unittest.main()
