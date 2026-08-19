import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conservative_ai.agent import ConservativeAgent  # noqa: E402
from conservative_bayesian_ai.agent import ConservativeBayesianAgent  # noqa: E402
from conservative_crawling_ai.agent import ConservativeCrawlingAgent  # noqa: E402
from shared.rules import moves, probabilities as probs, sets, state  # noqa: E402
from tests.fixtures_hung_states import TWO_JOKERS_IN_HAND  # noqa: E402
from tests.test_rules_state import active, bet, oracle, passive, repeat  # noqa: E402

AGENTS = (ConservativeAgent, ConservativeCrawlingAgent, ConservativeBayesianAgent)
KINDS = {"bet", "check", "skip", "repeat", "oracle"}


def state_of(history=(), rules=None, hands=None, players=None, common=(), cp="me"):
    base_rules = {"deck_size": 24, "jokers": 0, "repeats": 0, "oracles": 0, "economy": 0}
    base_rules.update(rules or {})
    return {
        "cp_nickname": cp,
        "status": "Running",
        "rules": base_rules,
        "players": players or [{"nickname": "me", "n_cards": 3, "team": None, "amber": 0},
                              {"nickname": "them", "n_cards": 3, "team": None, "amber": 0}],
        "hands": hands if hands is not None else [
            {"nickname": "me", "hand": [passive(0, 3, 1), passive(1, 3, 2), passive(2, 5, 0)]},
            {"nickname": "them", "hand": [passive(3, 0, 0, hidden=True), passive(4, 0, 0, hidden=True),
                                          passive(5, 0, 0, hidden=True)]},
        ],
        "common_hand": list(common),
        "history": list(history),
        "power_prices": {"jokers": 10, "repeats": 10, "oracles": 10},
        "amber_price_step": 10,
    }


SCENARIOS = {
    "opening": state_of(),
    "a plain guess stands": state_of([bet("them", 6)]),
    "a jokered branch stands": state_of([bet("them", 6), bet("them", 40, jokers=1)],
                                        rules={"jokers": 2}),
    "a guess was annulled": state_of([bet("them", 6), bet("me", 20), oracle("them", False)]),
    "a verdict says it exists": state_of([bet("them", 6), oracle("me", True)]),
    "a repeat stands": state_of([bet("them", 6), repeat("me", 6)]),
    "near the top of the deck": state_of([bet("them", 86)]),
    "the highest set stands": state_of([bet("them", 87)]),
}


def team_state(history=()):
    players = [{"nickname": "me", "n_cards": 2, "team": 1, "amber": 0},
               {"nickname": "ally", "n_cards": 2, "team": 1, "amber": 0},
               {"nickname": "them", "n_cards": 2, "team": 2, "amber": 0},
               {"nickname": "them2", "n_cards": 2, "team": 2, "amber": 0}]
    hands = [{"nickname": "me", "hand": [passive(0, 3, 1), passive(1, 4, 2)]},
             {"nickname": "ally", "hand": [passive(2, 3, 0), passive(3, 1, 1)]},
             {"nickname": "them", "hand": [passive(4, 0, 0, hidden=True), passive(5, 0, 0, hidden=True)]},
             {"nickname": "them2", "hand": [passive(6, 0, 0, hidden=True), passive(7, 0, 0, hidden=True)]}]
    return state_of(history, players=players, hands=hands)


class TestMovesAreLegal(unittest.TestCase):
    def assert_legal(self, move, game_state, agent_name, label):
        where = f"{agent_name} / {label}"
        self.assertIsInstance(move.get("sub_actions"), list, where)
        final = move.get("final_action")
        self.assertIsInstance(final, dict, where)
        self.assertIn(final.get("kind"), KINDS, where)

        table = state.read(game_state)
        if final["kind"] == "bet":
            self.assertIn("set_id", final, where)
            self.assertTrue(0 <= final["set_id"] < table.check_action_id, f"{where}: {final}")
            if table.ladder:
                self.assertGreater(final["set_id"], table.ladder.set_id, where)
        if final["kind"] == "check":
            self.assertIsNotNone(table.standing, f"{where}: checked with nothing standing")

    def test_every_scenario_yields_a_legal_move(self):
        for agent in AGENTS:
            for label, game_state in SCENARIOS.items():
                for seed in range(8):
                    random.seed(seed)
                    self.assert_legal(agent.determine_action(game_state), game_state,
                                      agent.__name__, f"{label} (seed {seed})")

    def test_team_seats_yield_legal_moves(self):
        for agent in AGENTS:
            for label, history in (("team opening", ()), ("team, opponent guessed", (bet("them", 6),))):
                for seed in range(4):
                    random.seed(seed)
                    game_state = team_state(history)
                    self.assert_legal(agent.determine_action(game_state), game_state,
                                      agent.__name__, f"{label} (seed {seed})")

    def test_a_deck_with_no_room_left_is_checked_not_bet(self):
        game_state = SCENARIOS["the highest set stands"]
        for agent in AGENTS:
            for seed in range(4):
                random.seed(seed)
                self.assertEqual(agent.determine_action(game_state)["final_action"]["kind"], "check",
                                 agent.__name__)


CC = state.CardClass


def powered_state(rules, actives=(), history=(), amber=0, prices=None, unknown=6):
    """A table with six unknown cards opposite, where mid-tier claims are uncertain
    enough for a power to be worth weighing."""
    hand = [passive(0, 3, 1), passive(1, 4, 2)] + list(actives)
    hands = [{"nickname": "me", "hand": hand},
             {"nickname": "them", "hand": [passive(10 + i, 0, 0, hidden=True) for i in range(unknown)]}]
    players = [{"nickname": "me", "n_cards": len(hand), "team": None, "amber": amber},
               {"nickname": "them", "n_cards": unknown, "team": None, "amber": 0}]
    game_state = state_of(history, rules=rules, hands=hands, players=players)
    if prices is not None:
        game_state["power_prices"] = prices
        game_state["amber_price_step"] = 10
    return game_state


def moves_made(agent, game_state, seeds=40):
    out = []
    for seed in range(seeds):
        random.seed(seed)
        out.append(agent.determine_action(game_state))
    return out


def kinds_made(agent, game_state, seeds=40):
    return {move["final_action"]["kind"] for move in moves_made(agent, game_state, seeds)}


# A two-pair claim on this table sits near even odds, which is where a verdict is
# worth the most and where the oracle rule is meant to fire.
UNCERTAIN_SET = 21


class TestOracle(unittest.TestCase):
    def test_consulted_when_the_standing_guess_is_a_coin_flip(self):
        game_state = powered_state({"oracles": 1}, [active(5, CC.OPEN_UNUSED_ORACLE)],
                                   [bet("them", UNCERTAIN_SET)])
        for agent in AGENTS:
            self.assertEqual(kinds_made(agent, game_state, seeds=8), {"oracle"}, agent.__name__)

    def test_spends_the_card_it_holds(self):
        game_state = powered_state({"oracles": 1}, [active(5, CC.OPEN_UNUSED_ORACLE)],
                                   [bet("them", UNCERTAIN_SET)])
        for agent in AGENTS:
            random.seed(0)
            self.assertEqual(agent.determine_action(game_state)["final_action"]["card_id"], 5,
                             agent.__name__)

    def test_never_consulted_twice_on_the_same_guess(self):
        """The verdict is public, so re-asking buys nothing — and an agent re-invoked
        after its own positive verdict would otherwise ask until it ran dry."""
        history = [bet("them", UNCERTAIN_SET), oracle("me", True)]
        game_state = powered_state({"oracles": 2}, [active(5, CC.OPEN_UNUSED_ORACLE),
                                                   active(6, CC.OPEN_UNUSED_ORACLE)], history)
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)

    def test_not_consulted_on_a_re_claim_of_our_own_guess(self):
        """Refuting a repeat of our own claim refutes the claim as well, leaving it
        standing for whoever gets the turn back to check for a certain win."""
        mine = bet("me", UNCERTAIN_SET)
        theirs = repeat("them", UNCERTAIN_SET)
        game_state = powered_state({"oracles": 1, "repeats": 1},
                                   [active(5, CC.OPEN_UNUSED_ORACLE)], [mine, theirs])
        self.assertTrue(state.read(game_state).own_claim_under_standing)
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)

    def test_not_consulted_when_jokers_carry_our_own_set(self):
        mine = bet("me", UNCERTAIN_SET)
        theirs = bet("them", UNCERTAIN_SET, jokers=1)
        game_state = powered_state({"oracles": 1, "jokers": 1},
                                   [active(5, CC.OPEN_UNUSED_ORACLE)], [mine, theirs])
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)

    def test_still_consulted_when_the_guess_beneath_is_theirs(self):
        """The same shape with the lower claim owned by the opponent: refuting the
        pair costs us nothing, so the verdict is worth having."""
        game_state = powered_state({"oracles": 1, "repeats": 1},
                                   [active(5, CC.OPEN_UNUSED_ORACLE)],
                                   [bet("them", UNCERTAIN_SET), repeat("them2", UNCERTAIN_SET)])
        game_state["players"].append({"nickname": "them2", "n_cards": 2, "team": None, "amber": 0})
        game_state["hands"].append({"nickname": "them2", "hand": [passive(30, 0, 0, hidden=True),
                                                                  passive(31, 0, 0, hidden=True)]})
        self.assertFalse(state.read(game_state).own_claim_under_standing)
        for agent in AGENTS:
            self.assertIn("oracle", kinds_made(agent, game_state, seeds=8), agent.__name__)

    def test_still_consulted_when_the_re_claim_is_of_a_higher_set(self):
        """A refutation of a higher set says nothing about our lower one."""
        game_state = powered_state({"oracles": 1}, [active(5, CC.OPEN_UNUSED_ORACLE)],
                                   [bet("me", UNCERTAIN_SET - 1), bet("them", UNCERTAIN_SET)])
        self.assertFalse(state.read(game_state).own_claim_under_standing)
        for agent in AGENTS:
            self.assertIn("oracle", kinds_made(agent, game_state, seeds=8), agent.__name__)

    def test_not_consulted_without_one_to_spend(self):
        game_state = powered_state({"oracles": 1}, [], [bet("them", UNCERTAIN_SET)])
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)

    def test_not_consulted_when_the_kind_is_out_of_play(self):
        game_state = powered_state({"oracles": 0}, [active(5, CC.OPEN_UNUSED_ORACLE)],
                                   [bet("them", UNCERTAIN_SET)])
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)

    def test_bought_oracle_carries_no_card(self):
        game_state = powered_state({"oracles": 1, "economy": 1}, [], [bet("them", UNCERTAIN_SET)],
                                   amber=50, prices={"jokers": 10, "repeats": 10, "oracles": 10})
        for agent in AGENTS:
            random.seed(0)
            move = agent.determine_action(game_state)
            self.assertEqual(move["final_action"]["kind"], "oracle", agent.__name__)
            self.assertNotIn("card_id", move["final_action"], agent.__name__)

    def test_not_bought_without_the_amber(self):
        game_state = powered_state({"oracles": 1, "economy": 1}, [], [bet("them", UNCERTAIN_SET)],
                                   amber=0, prices={"jokers": 10, "repeats": 10, "oracles": 10})
        for agent in AGENTS:
            self.assertNotIn("oracle", kinds_made(agent, game_state, seeds=12), agent.__name__)


class TestJoker(unittest.TestCase):
    def test_a_dealt_joker_is_named_by_card(self):
        game_state = powered_state({"jokers": 2}, [active(5, CC.OPEN_UNUSED_JOKER),
                                                   active(6, CC.OPEN_UNUSED_JOKER)],
                                   [bet("them", 6)])
        for agent in AGENTS:
            loads = [move["sub_actions"] for move in moves_made(agent, game_state)
                     if move["final_action"]["kind"] == "bet"]
            self.assertTrue(any(loads), agent.__name__)
            for staged in loads:
                # Two in hand, but a guess carries one — and the engine rejects
                # the whole turn for more, silently, since the move is dispatched
                # fire-and-forget. Read the bound from the rules rather than
                # repeating it, so the two cannot drift apart again.
                self.assertLessEqual(len(staged), moves.MAX_JOKERS_PER_GUESS, agent.__name__)
                for entry in staged:
                    self.assertEqual(entry["kind"], "joker_load")
                    self.assertIn(entry["card_id"], (5, 6), agent.__name__)

    def test_the_state_that_hung_a_live_game_stays_legal(self):
        # Two jokers in hand and a ladder that made a second look worth loading.
        # The agent is stochastic, so one draw proves nothing — and the failure
        # is invisible in play, since the move is dispatched fire-and-forget and
        # the seat just stops moving.
        for agent in AGENTS:
            worst = max(len(agent.determine_action(TWO_JOKERS_IN_HAND).get("sub_actions") or [])
                        for _ in range(200))
            self.assertLessEqual(worst, moves.MAX_JOKERS_PER_GUESS, agent.__name__)

    def test_a_bought_joker_carries_no_card(self):
        game_state = powered_state({"jokers": 1, "economy": 1}, [], [bet("them", 6)],
                                   amber=100, prices={"jokers": 10, "repeats": 10, "oracles": 10})
        for agent in AGENTS:
            staged = [entry for move in moves_made(agent, game_state) for entry in move["sub_actions"]]
            self.assertTrue(staged, agent.__name__)
            for entry in staged:
                self.assertEqual(entry, {"kind": "joker_load"}, agent.__name__)

    def test_nothing_is_staged_without_the_amber(self):
        game_state = powered_state({"jokers": 1, "economy": 1}, [], [bet("them", 6)],
                                   amber=5, prices={"jokers": 10, "repeats": 10, "oracles": 10})
        for agent in AGENTS:
            for move in moves_made(agent, game_state):
                self.assertEqual(move["sub_actions"], [], agent.__name__)


class TestRepeat(unittest.TestCase):
    def test_a_dealt_repeat_spends_its_card(self):
        game_state = powered_state({"repeats": 1}, [active(5, CC.OPEN_UNUSED_REPEAT)], [bet("them", 0)])
        for agent in AGENTS:
            repeats = [move for move in moves_made(agent, game_state)
                       if move["final_action"]["kind"] == "repeat"]
            self.assertTrue(repeats, agent.__name__)
            for move in repeats:
                self.assertEqual(move["final_action"]["card_id"], 5, agent.__name__)

    def test_not_repeated_without_one_to_spend(self):
        game_state = powered_state({"repeats": 1}, [], [bet("them", 0)])
        for agent in AGENTS:
            self.assertNotIn("repeat", kinds_made(agent, game_state), agent.__name__)

    def test_a_guess_nobody_believes_is_checked_with_nothing_left_to_claim(self):
        game_state = powered_state({"repeats": 1}, [active(9, CC.OPEN_UNUSED_REPEAT)], [bet("them", 87)])
        self.assertLess(probs.standing_probability(state.read(game_state)), 0.001)
        for agent in AGENTS:
            self.assertEqual(kinds_made(agent, game_state), {"check"}, agent.__name__)

    def test_a_guess_nobody_believes_is_checked_rather_than_bought_back(self):
        game_state = powered_state({"repeats": 1, "economy": 1}, [], [bet("them", 87)], amber=100,
                                   prices={"jokers": 10, "repeats": 10, "oracles": 10})
        for agent in AGENTS:
            self.assertEqual(kinds_made(agent, game_state), {"check"}, agent.__name__)

    def _allied_block(self, seats_order, history, my_cards=None):
        """Teams seated in the order given, with the named seat to move. The ally
        who guessed has to sit immediately before it, or nothing the engine would
        ever produce puts their guess last."""
        teams = {"me": 1, "ally": 1, "ally2": 1, "them": 2}
        cards = {"me": my_cards or [passive(0, 3, 1), passive(1, 4, 2)],
                 "ally": [passive(2, 3, 0), passive(3, 1, 1)],
                 "ally2": [passive(6, 5, 2), passive(7, 2, 3)],
                 "them": [passive(4, 0, 0, hidden=True), passive(5, 0, 0, hidden=True)]}
        players = [{"nickname": n, "n_cards": 2, "team": teams[n], "amber": 0} for n in seats_order]
        hands = [{"nickname": n, "hand": cards[n]} for n in seats_order]
        return state_of(history, players=players, hands=hands, cp="me")

    def test_a_free_ally_repeat_spends_nothing(self):
        # ally, me, them: the ally guessed from the seat before this one, and
        # claimed a high card this seat can see, so the claim is worth owning.
        game_state = self._allied_block(["ally", "me", "them"], [bet("ally", 3)])
        for agent in AGENTS:
            repeats = [move for move in moves_made(agent, game_state)
                       if move["final_action"]["kind"] == "repeat"]
            self.assertTrue(repeats, f"{agent.__name__} never took a free repeat")
            for move in repeats:
                self.assertEqual(move["final_action"], {"kind": "repeat"}, agent.__name__)

    def test_a_doubtful_guess_is_repeated_less_readily(self):
        """Free or not, a repeat makes the claim this seat's own, so how often one is
        taken has to follow how believable the guess is.

        Both states have the same guess standing, so the same bar and the same room
        above it; only whether this seat can see the cards backing it differs.
        """
        pair_of_nines = 6
        believable = self._allied_block(["ally", "me", "them"], [bet("ally", pair_of_nines)],
                                        my_cards=[passive(0, 0, 1), passive(1, 0, 2)])
        doubtful = self._allied_block(["ally", "me", "them"], [bet("ally", pair_of_nines)],
                                      my_cards=[passive(0, 3, 1), passive(1, 4, 2)])
        for agent in AGENTS:
            often = sum(1 for move in moves_made(agent, believable)
                        if move["final_action"]["kind"] == "repeat")
            seldom = sum(1 for move in moves_made(agent, doubtful)
                         if move["final_action"]["kind"] == "repeat")
            self.assertGreater(often, seldom, f"{agent.__name__}: {often} vs {seldom}")

    def test_a_middle_ally_takes_the_free_repeat_over_a_token_raise(self):
        # ally, me, ally2, them: this seat is inside the block, so it would
        # otherwise raise by one to satisfy the rule and claim nothing.
        game_state = self._allied_block(["ally", "me", "ally2", "them"], [bet("ally", 6)])
        for agent in AGENTS:
            for seed in range(6):
                random.seed(seed)
                self.assertEqual(agent.determine_action(game_state)["final_action"],
                                 {"kind": "repeat"}, agent.__name__)


class TestVerdictsKeepConstrainingTheRound(unittest.TestCase):
    """An oracle verdict settles what is on the table, not just whether one guess
    was true, so a claim it has already established must never be challenged —
    however many guesses have been raised past it since."""

    def _queen_ids(self):
        find = lambda pred: next(a for a in range(88) if pred(sets.set_details(a, 24)))
        return (find(lambda d: d["set_type"] == "Full house"
                     and (d.get("detail_1"), d.get("detail_2")) == (3, 0)),
                find(lambda d: d == {"set_type": "Four of a kind", "detail_1": 3}))

    def _after_a_verified_full_house(self):
        full_house, four_queens = self._queen_ids()
        history = [
            bet("them", full_house),            # three Queens over a pair of 9s
            oracle("me", True),                 # verified: at least three Queens exist
            bet("me", full_house + 1),
            bet("them2", full_house + 2),
            bet("them", four_queens, jokers=1),  # three of them plus a wildcard
        ]
        # A hand without a single Queen, so nothing but the verdict can vouch for it.
        hand = [passive(0, 2, 0), passive(1, 0, 0), passive(2, 5, 3), passive(3, 5, 1), passive(4, 4, 1)]
        players = [{"nickname": n, "n_cards": 5, "team": None, "amber": 0}
                   for n in ("me", "them", "them2")]
        hands = [{"nickname": "me", "hand": hand}] + [
            {"nickname": n, "hand": [passive(10 + i, 0, 0, hidden=True) for i in range(4)]}
            for n in ("them", "them2")]
        return state_of(history, players=players, hands=hands)

    def test_a_claim_the_verdict_covers_is_never_checked(self):
        game_state = self._after_a_verified_full_house()
        self.assertEqual(probs.standing_probability(state.read(game_state)), 1.0)
        for agent in AGENTS:
            self.assertNotIn("check", kinds_made(agent, game_state), agent.__name__)

    def test_a_refuted_claim_is_never_re_bet_and_always_checked(self):
        """The other half of the same mistake: a claim ruled false stays false, so
        no agent may re-bet it and every agent facing it must challenge it."""
        straight = next(a for a in range(sets.anchors(32).check)
                        if sets.set_details(a, 32)["set_type"] == "Straight 1")
        hand = [passive(0, 7, 0), passive(1, 3, 0), passive(2, 6, 2)]
        players = [{"nickname": n, "n_cards": 3, "team": None, "amber": 0}
                   for n in ("me", "them")]
        hands = [{"nickname": "me", "hand": hand},
                 {"nickname": "them", "hand": [passive(10 + i, 0, 0, hidden=True) for i in range(3)]}]

        refuted = state_of([bet("them", straight - 1), bet("them", straight), oracle("me", False)],
                           rules={"deck_size": 32}, players=players, hands=hands)
        for agent in AGENTS:
            for move in moves_made(agent, refuted):
                if move["final_action"]["kind"] == "bet":
                    self.assertNotEqual(move["final_action"]["set_id"], straight,
                                        f"{agent.__name__} re-bet a claim ruled false")

        re_bet = state_of([bet("them", straight - 1), bet("them", straight), oracle("me", False),
                           bet("them", straight)],
                          rules={"deck_size": 32}, players=players, hands=hands)
        self.assertEqual(probs.standing_probability(state.read(re_bet)), 0.0)
        for agent in AGENTS:
            self.assertEqual(kinds_made(agent, re_bet), {"check"}, agent.__name__)

    def test_without_the_verdict_the_same_claim_is_doubted(self):
        """The same position with the verdict removed: now checking is on the table,
        which is what makes the test above about the verdict and not the hand."""
        game_state = self._after_a_verified_full_house()
        game_state["history"] = [e for e in game_state["history"] if e["type"] != 4]
        self.assertLess(probs.standing_probability(state.read(game_state)), 0.5)
        for agent in AGENTS:
            self.assertIn("check", kinds_made(agent, game_state), agent.__name__)


class TestPowersOff(unittest.TestCase):
    """With no kind in play the move is a check or a bet, nothing staged, nothing
    spent."""

    def test_no_power_is_staged_or_bought_when_none_is_enabled(self):
        game_state = powered_state({}, [], [bet("them", 6)])
        for agent in AGENTS:
            for move in moves_made(agent, game_state):
                self.assertEqual(move["sub_actions"], [], agent.__name__)
                self.assertIn(move["final_action"]["kind"], {"bet", "check"}, agent.__name__)


class TestNoCheating(unittest.TestCase):
    """An opponent's ranks are not this seat's to read, so changing them behind the
    same card classes must not change the decision."""

    def _with_opponent_hand(self, cards):
        hands = [{"nickname": "me", "hand": [passive(0, 3, 1), passive(1, 3, 2), passive(2, 5, 0)]},
                 {"nickname": "them", "hand": cards}]
        return state_of([bet("them", 6)], hands=hands)

    def test_hidden_ranks_do_not_reach_the_decision(self):
        hidden = [passive(3, 0, 0, hidden=True), passive(4, 0, 0, hidden=True), passive(5, 0, 0, hidden=True)]
        laid_bare = [dict(passive(3, 3, 3)), dict(passive(4, 3, 0)), dict(passive(5, 4, 1))]
        for agent in AGENTS:
            for seed in range(6):
                random.seed(seed)
                blind = agent.determine_action(self._with_opponent_hand(hidden))
                random.seed(seed)
                sighted = agent.determine_action(self._with_opponent_hand(laid_bare))
                self.assertEqual(blind, sighted, agent.__name__)


class TestVerdictIsRead(unittest.TestCase):
    def test_a_positive_verdict_rules_out_checking(self):
        """The oracle has said the standing guess exists, so challenging it loses."""
        game_state = SCENARIOS["a verdict says it exists"]
        for agent in AGENTS:
            for seed in range(8):
                random.seed(seed)
                self.assertEqual(agent.determine_action(game_state)["final_action"]["kind"], "bet",
                                 agent.__name__)


if __name__ == "__main__":
    unittest.main()
