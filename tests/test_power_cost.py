"""What an option costs, and how that reaches the choice between options.

An arm scored on its benefit alone beats one scored net of its price whatever
the prices are, so the bet arm has to carry the amber it stages the way the
repeat arm already carries its own.
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unittest.mock import patch  # noqa: E402

from conservative_deceptive_ai.agent import ConservativeDeceptiveAgent  # noqa: E402
from shared.ai import heuristic, powers  # noqa: E402
from shared.rules import state  # noqa: E402
from tests.fixtures_misplays import (  # noqa: E402
    ACE_IS_PUBLIC, BLUFF_IS_THE_MOVE, NOTHING_LEFT_TO_BLUFF_WITH)
from tests.test_traps import pick, table  # noqa: E402

# A standing claim that already carries a joker, and a ladder where the joker
# needed to re-make it costs more than the repeat that would inherit it.
DEARER_JOKER = {"jokers": 40, "repeats": 30, "oracles": 30, "traps": 20}


class TestSpendFactor(unittest.TestCase):

    def test_spending_nothing_costs_nothing(self):
        self.assertEqual(powers.spend_factor(table(), 0), 1.0)

    def test_a_bigger_spend_raises_the_threshold_more(self):
        seat = table(amber=100)
        self.assertLess(powers.spend_factor(seat, 10), powers.spend_factor(seat, 40))

    def test_a_spend_the_purse_cannot_cover_is_capped_at_the_spend(self):
        # The factor is a ratio against what is there to spend, so it stops at
        # 1 + thrift rather than running away as the purse empties.
        seat = table(amber=1)
        self.assertAlmostEqual(powers.spend_factor(seat, 50), 1.0 + powers.THRIFT)

    def test_a_dealt_game_charges_nothing(self):
        self.assertEqual(powers.spend_factor(table(economy=False), 40), 1.0)

    def test_one_power_is_the_same_shape_as_a_whole_arm(self):
        seat = table(amber=120, prices=DEARER_JOKER)
        self.assertAlmostEqual(powers.cost_factor(seat, "repeats"),
                               powers.spend_factor(seat, 30))


class TestTheBetArmCarriesItsPrice(unittest.TestCase):

    def _shares(self, bet_spend, trials=600, **kwargs):
        random.seed(7)
        seat = table(**dict(dict(amber=58, prices=DEARER_JOKER,
                                 standing=state.Guess(5, True, "them", False)), **kwargs))
        repeat = powers.Repeat(0.7, state.price(seat, "repeats"), False)
        # Both routes to the same claim take the same appetite, so only their prices differ.
        picks = [pick(seat, 0.7, 0.7, True, repeat, 1.0, 4.0, bet_spend=bet_spend, repeat_mult=1.0)
                 for _ in range(trials)]
        return {name: picks.count(name) / trials for name in ("check", "bet", "repeat")}

    def test_a_dealt_game_is_untouched(self):
        # Powers in hand cost no amber, so staging one may not move the choice
        # however much a bought one would have cost.
        self.assertEqual(self._shares(40, economy=False), self._shares(0, economy=False))

    def test_staging_a_joker_makes_the_bet_less_attractive(self):
        self.assertLess(self._shares(40)["bet"], self._shares(0)["bet"])

    def test_the_dearer_route_to_the_same_claim_loses_to_the_cheaper_one(self):
        # Re-making the standing claim with our own joker at 40 buys exactly what
        # repeating it for 30 buys. Nothing here names that coincidence; the
        # cheaper instrument wins because it is cheaper, and the choice flips on
        # the price alone — same table, same claim, same beliefs.
        priced = self._shares(powers.staged_cost(table(amber=58, prices=DEARER_JOKER), jokers=1))
        ignored = self._shares(0)
        self.assertGreater(ignored["bet"], ignored["repeat"])
        self.assertGreater(priced["repeat"], priced["bet"])

    def test_the_cheaper_route_still_wins_when_the_bet_is_the_better_claim(self):
        # Costing an arm must not make it unplayable: a bet worth clearly more
        # than the repeat still wins despite paying for a joker.
        random.seed(7)
        seat = table(amber=58, prices=DEARER_JOKER, standing=state.Guess(5, True, "them", False))
        repeat = powers.Repeat(0.3, state.price(seat, "repeats"), False)
        picks = [pick(seat, 0.3, 0.95, True, repeat, 1.0, 1.0, bet_spend=40) for _ in range(600)]
        self.assertGreater(picks.count("bet") / 600, picks.count("repeat") / 600)


class TestTheJokerDecisionAndItsPriceStayInStep(unittest.TestCase):
    """Two decisions meet here: what a wildcard is worth, and what the arm is charged
    for staging it. The second reads the first's answer rather than recomputing it,
    so whatever the joker decision settles on is exactly what the bet arm pays."""

    def _run(self, game_state, seeds=6):
        seen = []
        loaded, spends = [], []
        real_branch, real_arms = heuristic.branch, powers.arms

        def branch_spy(view, dials, load):
            loaded.append(load)
            return real_branch(view, dials, load)

        def arms_spy(*args, **kwargs):
            spends.append(kwargs.get("bet_spend"))
            return real_arms(*args, **kwargs)

        # The turn's own branch is the first one drawn and its arms the last weighed:
        # valuing an oracle weighs the decision after the verdict in between.
        with patch.object(heuristic, "branch", branch_spy), patch.object(powers, "arms", arms_spy):
            for seed in range(seeds):
                loaded.clear()
                spends.clear()
                random.seed(seed)
                ConservativeDeceptiveAgent.determine_action(game_state)
                if loaded and spends:
                    seat = state.read(game_state, game_state["cp_nickname"])
                    seen.append((spends[-1], state.price(seat, "jokers") if loaded[0] else 0))
        return seen

    def test_the_arm_is_charged_for_exactly_what_was_staged(self):
        for name, fixture in (("ace public", ACE_IS_PUBLIC),
                              ("nothing to bluff with", NOTHING_LEFT_TO_BLUFF_WITH),
                              ("the lie is the move", BLUFF_IS_THE_MOVE)):
            pairs = self._run(fixture)
            self.assertTrue(pairs, name)
            for spend, cost in pairs:
                self.assertEqual(spend, cost, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
