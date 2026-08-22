"""Claiming what the table would credit and this hand cannot back.

The believing policy is readable because the sets it can support run out: by the
middle of a round a claim it cannot back scores near zero, so it stops making
them exactly where a person would start. These cover the second policy mixed in
against that, and that mixing none of it in leaves the first one untouched.
"""

import copy
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conservative_bayesian_ai import agent as bayesian  # noqa: E402
from conservative_bayesian_ai.agent import ConservativeBayesianAgent  # noqa: E402
from conservative_deceptive_ai import agent as deceptive  # noqa: E402
from conservative_deceptive_ai.agent import ConservativeDeceptiveAgent  # noqa: E402
from shared.ai import powers, seats  # noqa: E402
from shared.ai.weights import deception  # noqa: E402
from shared.rules import probabilities as probs, state  # noqa: E402
from tests.fixtures_misplays import (  # noqa: E402
    ACE_IS_PUBLIC, BLUFF_IS_THE_MOVE, NOTHING_LEFT_TO_BLUFF_WITH)
from tests.test_conservative_agents import powered_state  # noqa: E402
from tests.test_traps import ECONOMY_RULES, table  # noqa: E402
from tests.test_rules_state import active, bet  # noqa: E402


class TestTheCredibilityGap(unittest.TestCase):

    def test_a_claim_our_cards_support_is_never_a_bluff(self):
        # Believed above what the table reads: the gap is negative and clamps out.
        self.assertEqual(deception([0.2, 0.9], [0.8, 0.1], 1.0, deceptive.BETA), [0.0, 1.0])

    def test_it_points_at_the_widest_gap_not_the_likeliest_claim(self):
        # The second set is likelier outright; the first is the better lie.
        weights = deception([0.6, 0.9], [0.0, 0.8], 1.0, deceptive.BETA)
        self.assertGreater(weights[0], weights[1])

    def test_an_even_exponent_cannot_bring_a_supported_claim_back(self):
        # Squaring a negative gap would make a claim we can back look like the
        # best bluff on the board.
        self.assertEqual(deception([0.1], [0.9], 2.0, deceptive.BETA), [0.0])

    def test_no_gap_anywhere_leaves_nothing_to_bluff_with(self):
        # Every claim believed at least as much as the table reads it: the
        # bluffing policy is empty and the mixture has to fall back rather than
        # divide by nothing.
        self.assertEqual(deception([0.2, 0.3], [0.5, 0.9], 4.0, deceptive.BETA), [0.0, 0.0])

    def test_between_equal_gaps_the_credible_claim_wins(self):
        # The same lie told about two claims, one the table half credits and one it
        # barely does. Without the credibility term these tie, and a bluff nobody
        # believes is a gift rather than a bluff.
        weights = deception([0.3, 0.9], [0.1, 0.7], 1.0, deceptive.BETA)
        self.assertGreater(weights[1], weights[0])
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_without_the_credibility_term_those_gaps_tie(self):
        # Which is the shape of the fault: an absolute difference cannot tell a
        # believable lie from an absurd one.
        weights = deception([0.3, 0.9], [0.1, 0.7], 1.0, 0.0)
        self.assertAlmostEqual(weights[0], weights[1])

    def test_a_sharper_exponent_concentrates_on_the_widest_gap(self):
        flat = deception([0.5, 0.9], [0.0, 0.0], 1.0, deceptive.BETA)
        sharp = deception([0.5, 0.9], [0.0, 0.0], 4.0, deceptive.BETA)
        self.assertGreater(sharp[1], flat[1])


class TestItActuallyBluffs(unittest.TestCase):
    """Measured over a sweep of standing claims, since a single deal proves
    nothing about a sampled policy.

    Both are read at the same aggression. How often a seat claims at all is a
    separate dial, and the claims it believes least are the first to go when it
    checks more, so a difference in that dial would show up here as a difference
    in how much it lies.
    """

    MATCHED = {"check_mult": bayesian.CHECK_MULT}

    def _claims(self, agent, seeds=25, **dials):
        """How much each agent believed the claim it went on to make."""
        beliefs = []
        for set_id in range(0, 80):
            game_state = powered_state({"jokers": 0, "oracles": 0, "repeats": 0}, [],
                                       [bet("them", set_id)])
            table = state.read(game_state, game_state["cp_nickname"])
            if table.standing is None:
                continue
            bar = table.ladder.set_id if table.ladder else -1
            own = probs.existence_vector(table, 0, above=bar)
            for seed in range(seeds):
                random.seed(seed)
                move = agent.determine_action(game_state, **dials)
                if move["final_action"]["kind"] == "bet":
                    beliefs.append(own[move["final_action"]["set_id"]])
        return beliefs

    def test_it_claims_things_it_believes_less_than_the_agent_it_extends(self):
        honest = self._claims(ConservativeBayesianAgent)
        bluffing = self._claims(ConservativeDeceptiveAgent, **self.MATCHED)
        self.assertGreater(len(bluffing), 0)
        self.assertLess(sorted(bluffing)[len(bluffing) // 2],
                        sorted(honest)[len(honest) // 2])

    def test_it_makes_outright_bluffs_more_often(self):
        def share_under(beliefs, bar=0.10):
            return sum(1 for b in beliefs if b < bar) / len(beliefs)
        self.assertGreater(share_under(self._claims(ConservativeDeceptiveAgent, **self.MATCHED)),
                           share_under(self._claims(ConservativeBayesianAgent)))

    def test_a_loaded_joker_leaves_something_to_lie_about(self):
        # The table reads a jokered claim with the wildcard it carries, as this hand
        # does, so the gap between the two survives the joker.
        game_state = powered_state({"jokers": 1}, [active(5, state.CardClass.OPEN_UNUSED_JOKER)],
                                   [bet("them", 21)])
        with patch.object(powers, "joker_load", return_value=True), \
                patch.object(powers, "pick", wraps=powers.pick) as pick:
            ConservativeDeceptiveAgent.determine_action(game_state)
        self.assertGreater(pick.call_args.kwargs["bluff_appeal"], 0.0)


class TestItIsTheBayesianAgentPlusItsDials(unittest.TestCase):

    def test_with_its_additions_off_it_is_the_bayesian_agent(self):
        # The lie, a bet floor below certainty, the category step, the prior that
        # has heard the standing guess, the implied-raise rule, a lower check
        # aggression and a floor spanning the table: dials of the one turn.
        neutral = ConservativeDeceptiveAgent.DIALS._replace(
            bluff_mult=0.0, bluff_exp=0.0, bet_floor_p=1.0, category_first=False,
            credit_claim=False, implied_honestly=False, floor_spans_table=False,
            check_mult=bayesian.CHECK_MULT)
        self.assertEqual(neutral, ConservativeBayesianAgent.DIALS)


class TestLyingIsAChoice(unittest.TestCase):
    """The lie competes with the truth rather than overruling it on a quota, so a
    seat holding a claim it can nearly prove takes the proof."""

    def _shares(self, success_of_bet, bluff_appeal, p_standing=0.5, trials=800, check_mult=1.5):
        random.seed(3)
        seat = table(standing=state.Guess(5, False, "them", False))
        picks = [powers.pick(seat, ECONOMY_RULES, p_standing, success_of_bet, True, False,
                             check_mult, 4.0, bluff_appeal=bluff_appeal)
                 for _ in range(trials)]
        return {n: picks.count(n) / trials for n in ("check", "bet", "bluff")}

    def test_the_claiming_multiplier_reaches_the_lie_as_well(self):
        # It says a claim beats its bare truth value, because being challenged is
        # not the only way a turn ends. A lie is a claim, so it takes the same
        # correction — and without it the lie has to carry a private multiplier
        # doing the same job twice over.
        self.assertGreater(self._shares(0.0, 0.40, check_mult=2.0)["bluff"],
                           self._shares(0.0, 0.40, check_mult=1.0)["bluff"])

    def test_an_agent_that_does_not_lie_never_draws_the_arm(self):
        # Every other agent passes no appeal at all, so the arm has to weigh out.
        self.assertEqual(self._shares(0.5, 0.0)["bluff"], 0.0)

    def test_a_claim_it_can_nearly_prove_is_not_thrown_away(self):
        strong = self._shares(0.95, 0.40)
        self.assertGreater(strong["bet"], 0.8)
        self.assertLess(strong["bluff"], 0.1)

    def test_the_lie_wins_where_honesty_has_little_to_offer(self):
        weak = self._shares(0.20, 0.40)
        strong = self._shares(0.95, 0.40)
        self.assertGreater(weak["bluff"], strong["bluff"] * 3)

    def test_a_lie_pays_for_the_joker_it_carries_as_the_claim_does(self):
        # Both claims stage the same joker, so its price cannot tilt between them.
        seat = table(standing=state.Guess(5, False, "them", False), amber=20)

        def picks(spend):
            random.seed(3)
            return [powers.pick(seat, ECONOMY_RULES, 0.5, 0.4, False, False, 1.5, 4.0,
                                bet_spend=spend, bluff_appeal=0.3) for _ in range(400)]
        self.assertEqual(picks(10), picks(0))

    def test_the_same_lie_is_worth_less_against_a_better_truth(self):
        # Monotone in the strength of the honest claim, which is the whole point.
        shares = [self._shares(v, 0.40)["bluff"] for v in (0.2, 0.4, 0.6, 0.8, 0.95)]
        self.assertEqual(shares, sorted(shares, reverse=True))


class TestWhatItWillNotDoWithATrap(unittest.TestCase):
    """Driven from a live board where the lie is the strongest move on offer.
    Small constructed boards never reach the arm, so they prove nothing here."""

    def setUp(self):
        # The board is one the agent lies on, and a tighter floor strikes most of those
        # lies out. These are tests of the trap rules, so they keep the board lying.
        patcher = patch.object(ConservativeDeceptiveAgent, "DIALS",
                             ConservativeDeceptiveAgent.DIALS._replace(bet_floor_p=2.0 / 3.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _state(self, trapped):
        game_state = copy.deepcopy(BLUFF_IS_THE_MOVE)
        for event in reversed(game_state["history"]):
            if event.get("set_id") is not None:
                event["trapped"] = trapped
                break
        return game_state

    def test_the_board_bluffs_at_all(self):
        # Without this the two tests below would pass on an agent that never lies.
        untrapped = self._state(False)
        differs = sum(1 for seed in range(40)
                      if (random.seed(seed),
                          ConservativeDeceptiveAgent.determine_action(untrapped))[1]
                      != (random.seed(seed),
                          ConservativeDeceptiveAgent.determine_action(untrapped, bluff_mult=0.0))[1])
        self.assertGreater(differs, 10)

    def test_it_does_not_lie_into_a_trap(self):
        # A trapped claim is judged the instant it is made, so a claim we believe is
        # false loses the round on the spot. The arm has to weigh out entirely
        # rather than merely be suppressed, which is what turning it off proves.
        trapped = self._state(True)
        self.assertTrue(powers.facing_trap(state.read(trapped, trapped["cp_nickname"])))
        for seed in range(40):
            random.seed(seed)
            live = ConservativeDeceptiveAgent.determine_action(trapped)
            random.seed(seed)
            silent = ConservativeDeceptiveAgent.determine_action(trapped, bluff_mult=0.0)
            self.assertEqual(live, silent, f"seed {seed}")

    def test_it_does_not_set_a_trap_on_a_lie(self):
        # A trap polices what answers the claim, and the answer a lie invites is a
        # check — the one answer a trap cannot police.
        with patch.object(powers, "pick", return_value="bluff"):
            for seed in range(60):
                random.seed(seed)
                move = ConservativeDeceptiveAgent.determine_action(self._state(False),
                                                                   trap_appetite=1.0)
                self.assertEqual([x for x in move["sub_actions"] if x["kind"] == "trap_set"], [],
                                 f"seed {seed}")

    def test_it_will_still_trap_a_claim_it_believes(self):
        # The rule is about the lie, not about traps.
        seen = False
        with patch.object(powers, "pick", return_value="bet"):
            for seed in range(200):
                random.seed(seed)
                move = ConservativeDeceptiveAgent.determine_action(self._state(False),
                                                                   trap_appetite=1.0)
                seen = seen or any(x["kind"] == "trap_set" for x in move["sub_actions"])
        self.assertTrue(seen)


class TestTheRoundItLost(unittest.TestCase):
    """Two boards from one live round, as they reached the agent."""

    PUBLIC_ACE = 9          # high card ace, guaranteed by the common hand
    STRAIGHT_FLUSH = 185    # first id of the tier, on the 40-card deck this was played on

    def _bets(self, game_state, seeds=250):
        out = []
        for seed in range(seeds):
            random.seed(seed)
            final = ConservativeDeceptiveAgent.determine_action(game_state)["final_action"]
            if final["kind"] == "bet":
                out.append(final["set_id"])
        return out

    def test_it_never_claims_beneath_what_the_ladder_can_absorb(self):
        # An ace is face up in the common hand, so high card ace is a certainty
        # five rungs below the floor. The floor is relaxed by the
        # opposing seats that must raise before our side is asked again, so the
        # lowest claim here is one rung under the ace, not the ace itself.
        allowance = seats.opponents_before(ACE_IS_PUBLIC, ACE_IS_PUBLIC["cp_nickname"])
        self.assertEqual(allowance, 2)
        lowest = self.PUBLIC_ACE - allowance + 1
        claims = self._bets(ACE_IS_PUBLIC)
        self.assertTrue(claims)
        self.assertGreaterEqual(min(claims), lowest)

    def test_and_never_one_the_public_cards_already_guarantee(self):
        # The relaxation is about rungs, not about claiming certainties: nothing
        # below the floor may be a set the table can already see is true.
        bar = -1
        generic = probs.generic_vector(ACE_IS_PUBLIC, above=bar)
        certain_below = [s for s in self._bets(ACE_IS_PUBLIC)
                         if s < self.PUBLIC_ACE and generic[s] >= 1.0]
        self.assertEqual(certain_below, [])

    def test_it_never_claims_a_straight_flush_out_of_rounding_error(self):
        # Every credibility gap on that board was zero to the last decimal.
        absurd = [s for s in self._bets(NOTHING_LEFT_TO_BLUFF_WITH) if s >= self.STRAIGHT_FLUSH]
        self.assertEqual(absurd, [])

    def test_a_gap_of_nothing_is_not_a_bluff(self):
        # In one line: normalising dust hands back
        # a confident distribution over claims nobody believes. The guard is a
        # statement about floating point, not a judgement about play — a gap a
        # thousand times larger than it still counts, and is graded by its appeal
        # rather than struck out here.
        dust = [1e-18, 2e-18, 0.0]
        self.assertEqual(deception(dust, [0.0, 0.0, 0.0], 4.0, deceptive.BETA), [0.0, 0.0, 0.0])
        real = deception([0.02, 0.0, 0.0], [0.0, 0.0, 0.0], 4.0, deceptive.BETA)
        self.assertGreater(real[0], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
