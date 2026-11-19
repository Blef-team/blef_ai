"""The trap: when a seat sets one, and how facing one changes what it claims."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conservative_ai.agent import ConservativeAgent  # noqa: E402
from conservative_bayesian_ai.agent import ConservativeBayesianAgent  # noqa: E402
from conservative_crawling_ai.agent import ConservativeCrawlingAgent  # noqa: E402
from conservative_deceptive_ai.agent import ConservativeDeceptiveAgent  # noqa: E402
from shared.ai import powers  # noqa: E402
from shared.rules import state  # noqa: E402
from tests.test_rules_probabilities import table as plain_table  # noqa: E402
from tests.test_rules_state import bet, passive  # noqa: E402

AGENTS = (ConservativeAgent, ConservativeCrawlingAgent, ConservativeBayesianAgent,
          ConservativeDeceptiveAgent)
ECONOMY_RULES = {"deck_size": 24, "jokers": 1, "repeats": 1, "oracles": 1, "traps": 1,
                 "economy": True}
DEALT_RULES = {**ECONOMY_RULES, "economy": False}


def table(**kwargs):
    return plain_table(**{"economy": True, "amber": 200,
                          "prices": {"jokers": 10, "repeats": 10, "oracles": 10, "traps": 10},
                          **kwargs})


def pick(seat, p_standing, success_of_bet, can_check, repeat, bet_mult, exponent, **kwargs):
    """The arm a turn on `seat` would draw, from the prospects alone."""
    return powers.draw(powers.arms(seat, ECONOMY_RULES, p_standing, success_of_bet, can_check, repeat,
                                   bet_mult, **kwargs), exponent, can_check)


def trapped_bet(player, set_id):
    event = bet(player, set_id)
    event["trapped"] = True
    return event


def state_of(history=(), rules=None, players=None, cp="me"):
    base = dict(ECONOMY_RULES)
    base.update(rules or {})
    return {
        "cp_nickname": cp, "status": "Running", "max_cards": 5, "round_number": 2,
        "rules": base,
        "power_prices": {"jokers": 10, "repeats": 10, "oracles": 10, "traps": 10},
        "amber_price_step": 10,
        "players": players or [{"nickname": "me", "n_cards": 3, "team": None, "amber": 200},
                               {"nickname": "them", "n_cards": 3, "team": None, "amber": 200}],
        "hands": [
            {"nickname": "me", "hand": [passive(0, 3, 1), passive(1, 3, 2), passive(2, 5, 0)]},
            {"nickname": "them", "hand": [passive(3, 0, 0, hidden=True),
                                          passive(4, 0, 0, hidden=True),
                                          passive(5, 0, 0, hidden=True)]},
        ],
        "common_hand": [], "history": list(history),
    }


class TestReadingATrap(unittest.TestCase):

    def test_a_trapped_guess_is_read_off_the_event(self):
        self.assertTrue(state.read(state_of(history=[trapped_bet("them", 5)]), "me").standing.trapped)

    def test_an_ordinary_guess_is_not(self):
        self.assertFalse(state.read(state_of(history=[bet("them", 5)]), "me").standing.trapped)

    def test_a_trap_is_buyable_only_in_an_economy_game(self):
        bought = state.read(state_of(), "me")
        self.assertGreaterEqual(state.available(bought, ECONOMY_RULES, "traps"), 1)
        dealt = state.read(state_of(rules={"economy": False}), "me")
        self.assertEqual(state.available(dealt, DEALT_RULES, "traps"), 0)


class TestATrapIsAVerdict(unittest.TestCase):
    """A claim made under a trap is judged the instant it is made, so it
    constrains the deal exactly as an oracle verdict does."""

    @staticmethod
    def _lost_to_trap(player):
        return {"type": state.EventClass.LOST, "reason": state.LostReason.TRAP,
                "player": player, "players": [player]}

    def test_a_surviving_claim_is_confirmed(self):
        history = [trapped_bet("them", 5), bet("me", 9)]
        self.assertIn((9, 0, True), state.verdict_constraints(history))

    def test_a_claim_that_sprang_the_trap_is_refuted(self):
        history = [trapped_bet("them", 5), bet("me", 9), self._lost_to_trap("me")]
        self.assertIn((9, 0, False), state.verdict_constraints(history))

    def test_the_trapped_guess_itself_is_not_judged(self):
        # A trap polices what answers it, never its own author's claim.
        history = [trapped_bet("them", 5), bet("me", 9)]
        self.assertEqual([c for c in state.verdict_constraints(history) if c[0] == 5], [])

    def test_an_untrapped_guess_produces_no_verdict(self):
        self.assertEqual(state.verdict_constraints([bet("them", 5), bet("me", 9)]), ())

    def test_only_the_claim_directly_under_the_trap_is_judged(self):
        history = [trapped_bet("them", 5), bet("me", 9), bet("them", 12)]
        sets = [c[0] for c in state.verdict_constraints(history)]
        self.assertEqual(sets, [9])

    def test_a_jokered_claim_is_judged_with_its_joker(self):
        history = [trapped_bet("them", 5), bet("me", 9, jokered=True)]
        self.assertIn((9, 1, True), state.verdict_constraints(history))

    def test_the_verdict_reaches_the_table_read(self):
        read = state.read(state_of(history=[trapped_bet("them", 5), bet("me", 9)]), "me")
        self.assertIn((9, 0, True), read.constraints)


class TestCornering(unittest.TestCase):

    def test_a_plausible_claim_above_leaves_room(self):
        self.assertAlmostEqual(powers.cornering([0.0, 0.0, 0.9, 0.4], 1), 0.1)

    def test_nothing_plausible_above_corners(self):
        self.assertAlmostEqual(powers.cornering([0.0, 0.0, 0.05, 0.0], 1), 0.95)

    def test_the_top_of_the_ladder_corners_completely(self):
        self.assertAlmostEqual(powers.cornering([0.2, 0.3], 1), 1.0)


class TestSettingATrap(unittest.TestCase):
    """The score is a product, so each factor is tested by making it the one that
    fails while the other two are as favourable as they can be."""

    def _trials(self, **kwargs):
        random.seed(0)
        seat = table(**kwargs.get("table", {}))
        return [powers.set_trap(seat, ECONOMY_RULES, kwargs.get("p_generic", 1.0),
                                kwargs.get("room", 1.0), appetite=1.0,
                                committed=kwargs.get("committed", 0))
                for _ in range(200)]

    def test_the_sweet_spot_traps_often(self):
        # The table reads it as sound and there is nothing plausible above
        # for them to climb to.
        self.assertGreater(sum(self._trials()), 100)

    def test_a_claim_the_table_reads_as_weak_is_not_worth_trapping(self):
        # They challenge instead, which is the one answer a trap cannot police.
        self.assertEqual(sum(self._trials(p_generic=0.0)), 0)

    def test_a_plausible_claim_above_makes_it_pointless(self):
        self.assertEqual(sum(self._trials(room=0.0)), 0)

    def test_it_is_sampled_rather_than_thresholded(self):
        self.assertEqual(set(self._trials(p_generic=0.6, room=0.6)), {True, False})

    def test_a_trap_we_cannot_pay_for_is_refused(self):
        self.assertEqual(sum(self._trials(table={"amber": 0})), 0)

    def test_a_trap_the_same_turn_has_already_spent_on_is_refused(self):
        # A joker at 40 leaves 18 of 58 and the trap wants 20. Weighed alone
        # each is affordable, and the engine charges the turn as one sum.
        priced = {"table": {"amber": 58, "prices": {"jokers": 40, "repeats": 30,
                                                    "oracles": 30, "traps": 20}}}
        self.assertGreater(sum(self._trials(**priced)), 0)
        self.assertEqual(sum(self._trials(**priced, committed=40)), 0)

    def test_staged_jokers_are_priced_off_the_ladder(self):
        seat = table(amber=58, prices={"jokers": 40, "repeats": 30,
                                       "oracles": 30, "traps": 20})
        self.assertEqual(powers.staged_cost(seat), 0)
        self.assertEqual(powers.staged_cost(seat, jokers=1), 40)
        self.assertEqual(powers.staged_cost(seat, jokers=1, traps=1), 60)


class TestFacingATrap(unittest.TestCase):

    def _shares(self, standing, trials=400):
        random.seed(1)
        t = table(standing=standing)
        picks = [pick(t, 0.5, 0.5, True, powers.Repeat(0.5, state.price(t, "repeats"), False), 1.0, 1.0)
                 for _ in range(trials)]
        return {name: picks.count(name) / trials for name in ("check", "bet", "repeat")}

    def test_a_trap_pushes_a_speculative_claim_towards_challenging(self):
        plain = self._shares(state.Guess(5, False, "them", False))
        trapped = self._shares(state.Guess(5, False, "them", True))
        self.assertLess(trapped["bet"], plain["bet"])
        self.assertLess(trapped["repeat"], plain["repeat"])
        self.assertGreater(trapped["check"], plain["check"])

    def test_a_near_certain_claim_is_barely_touched(self):
        # The exponent bites hardest in the middle: a claim that is nearly sure is
        # still worth making under a trap.
        def bet_share(trapped):
            random.seed(2)
            t = table(standing=state.Guess(5, False, "them", trapped))
            picks = [pick(t, 0.5, 0.97, True, None, 1.0, 1.0) for _ in range(2000)]
            return picks.count("bet") / len(picks)
        self.assertLess(abs(bet_share(True) - bet_share(False)), 0.05)


class TestAgentsEmitLegalTraps(unittest.TestCase):

    def test_a_trap_is_a_bare_sub_action_on_a_claim(self):
        seen = False
        for agent in AGENTS:
            for seed in range(40):
                random.seed(seed)
                move = agent.determine_action(state_of(history=[bet("them", 3)]),
                                              trap_appetite=1.0)
                subs = [s for s in move["sub_actions"] if s["kind"] == "trap_set"]
                self.assertLessEqual(len(subs), 1)
                if subs:
                    seen = True
                    self.assertIn(move["final_action"]["kind"], ("bet", "repeat"))
                    self.assertNotIn("card_id", subs[0])
        self.assertTrue(seen, "no agent ever set a trap")

    def test_nothing_is_staged_when_the_kind_is_off(self):
        for agent in AGENTS:
            for seed in range(20):
                random.seed(seed)
                move = agent.determine_action(state_of(rules={"traps": 0}), trap_appetite=1.0)
                self.assertEqual([s for s in move["sub_actions"] if s["kind"] == "trap_set"], [])

    def test_nothing_is_staged_when_powers_are_dealt(self):
        for agent in AGENTS:
            for seed in range(20):
                random.seed(seed)
                move = agent.determine_action(state_of(rules={"economy": False}), trap_appetite=1.0)
                self.assertEqual([s for s in move["sub_actions"] if s["kind"] == "trap_set"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
