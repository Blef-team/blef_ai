import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.rules import sets, state  # noqa: E402
from shared.rules.state import CardClass, EventClass  # noqa: E402


def passive(card_id, rank, suit, hidden=False):
    cls = CardClass.HIDDEN_PASSIVE if hidden else CardClass.OPEN_PASSIVE
    card = {"id": card_id, "class": cls}
    if not hidden:
        card.update({"rank": rank, "suit": suit})
    return card


def active(card_id, cls):
    return {"id": card_id, "class": cls}


def bet(player, set_id, jokers=0):
    return {"type": EventClass.BET, "set_id": set_id, "joker_count": jokers,
            "joker_card_ids": [], "player": player}


def repeat(player, set_id, jokers=0):
    return {"type": EventClass.REPEAT, "set_id": set_id, "card_id": None,
            "joker_count": jokers, "joker_card_ids": [], "player": player}


def oracle(player, exists):
    return {"type": EventClass.ORACLE, "card_id": None, "exists": exists, "player": player}


def game(history=None, rules=None, hands=None, players=None, **extra):
    base = {
        "cp_nickname": "me",
        "rules": {"deck_size": 24, "jokers": 0, "repeats": 0, "oracles": 0, "economy": 0},
        "players": players or [{"nickname": "me", "n_cards": 2, "team": None, "amber": 0},
                               {"nickname": "them", "n_cards": 2, "team": None, "amber": 0}],
        "hands": hands if hands is not None else [
            {"nickname": "me", "hand": [passive(0, 3, 1), passive(1, 5, 2)]},
            {"nickname": "them", "hand": [passive(2, 0, 0, hidden=True), passive(3, 0, 0, hidden=True)]},
        ],
        "common_hand": [],
        "history": history or [],
        "power_prices": {"jokers": 10, "repeats": 10, "oracles": 10},
        "amber_price_step": 10,
    }
    if rules:
        base["rules"].update(rules)
    base.update(extra)
    return base


class TestGuessStack(unittest.TestCase):
    def test_bet_and_repeat_push(self):
        history = [bet("them", 4), repeat("me", 4)]
        self.assertEqual(len(state.surviving_guesses(history)), 2)
        self.assertEqual(state.standing_guess(history).player, "me")

    def test_negative_verdict_annuls_the_standing_guess(self):
        history = [bet("them", 4), bet("me", 9), oracle("them", False)]
        self.assertEqual(state.standing_guess(history), state.Guess(4, 0, "them"))

    def test_ladder_skips_jokered_branches(self):
        history = [bet("them", 4), bet("me", 30, jokers=1)]
        self.assertEqual(state.standing_guess(history).set_id, 30)
        self.assertEqual(state.ladder_guess(history).set_id, 4)

    def test_ladder_is_none_when_only_branches_stand(self):
        self.assertIsNone(state.ladder_guess([bet("them", 30, jokers=2)]))

    def test_joker_count_falls_back_to_card_ids(self):
        self.assertEqual(state.joker_count({"joker_card_ids": [1, 2]}), 2)


class TestOwnClaimUnderStanding(unittest.TestCase):
    """Refuting a guess our own claim implies refutes ours too."""

    def _under(self, history):
        return state.own_claim_under_standing(game(history=history), "me")

    def test_four_of_our_rank_on_a_joker(self):
        self.assertTrue(self._under([bet("me", THREE_QUEENS), bet("them", FOUR_QUEENS, jokers=1)]))

    def test_four_of_our_rank_needing_a_card_more(self):
        self.assertFalse(self._under([bet("me", THREE_QUEENS), bet("them", FOUR_QUEENS)]))


def set_id_of(predicate, deck_size=24):
    return next(a for a in range(sets.anchors(deck_size).check)
                if predicate(sets.set_details(a, deck_size)))


FULL_HOUSE_QS_OVER_NINES = set_id_of(lambda d: d["set_type"] == "Full house"
                                     and (d.get("detail_1"), d.get("detail_2")) == (3, 0))
THREE_QUEENS = set_id_of(lambda d: d == {"set_type": "Three of a kind", "detail_1": 3})
FOUR_QUEENS = set_id_of(lambda d: d == {"set_type": "Four of a kind", "detail_1": 3})


class TestVerdictConstraints(unittest.TestCase):
    """A verdict is a test the real deal passed, so it keeps ruling for the rest of
    the round however many guesses are raised past the one it answered."""

    def test_no_verdicts_constrain_nothing(self):
        self.assertEqual(state.verdict_constraints([bet("them", THREE_QUEENS)]), ())

    def test_a_verdict_names_the_guess_it_answered(self):
        history = [bet("them", FULL_HOUSE_QS_OVER_NINES), oracle("me", True)]
        self.assertEqual(state.verdict_constraints(history), ((FULL_HOUSE_QS_OVER_NINES, 0, True),))

    def test_the_wildcards_of_the_answered_guess_travel_with_it(self):
        history = [bet("them", FULL_HOUSE_QS_OVER_NINES, jokers=2), oracle("me", True)]
        self.assertEqual(state.verdict_constraints(history), ((FULL_HOUSE_QS_OVER_NINES, 2, True),))

    def test_a_refutation_is_kept_as_a_refutation(self):
        history = [bet("them", THREE_QUEENS), oracle("me", False)]
        self.assertEqual(state.verdict_constraints(history), ((THREE_QUEENS, 0, False),))

    def test_constraints_survive_later_guesses(self):
        history = [bet("them", FULL_HOUSE_QS_OVER_NINES), oracle("me", True),
                   bet("me", FULL_HOUSE_QS_OVER_NINES + 1), bet("them", FOUR_QUEENS, jokers=1)]
        self.assertEqual(state.verdict_constraints(history), ((FULL_HOUSE_QS_OVER_NINES, 0, True),))

    def test_every_verdict_is_kept(self):
        history = [bet("them", THREE_QUEENS), oracle("me", False),
                   bet("them", THREE_QUEENS + 1), oracle("me", True)]
        self.assertEqual(state.verdict_constraints(history),
                         ((THREE_QUEENS, 0, False), (THREE_QUEENS + 1, 0, True)))

    def test_a_verdict_with_nothing_standing_is_ignored(self):
        self.assertEqual(state.verdict_constraints([oracle("me", True)]), ())

    def test_constraints_reach_the_table(self):
        history = [bet("them", FULL_HOUSE_QS_OVER_NINES), oracle("me", True)]
        self.assertEqual(state.read(game(history=history)).constraints,
                         ((FULL_HOUSE_QS_OVER_NINES, 0, True),))


class TestFreeAllyRepeat(unittest.TestCase):
    def _teamed(self, history):
        players = [{"nickname": "me", "n_cards": 2, "team": 1},
                   {"nickname": "ally", "n_cards": 2, "team": 1},
                   {"nickname": "them", "n_cards": 2, "team": 2}]
        return game(history=history, players=players)

    def test_free_after_an_ally(self):
        self.assertTrue(state.free_ally_repeat(self._teamed([bet("ally", 4)]), "me"))

    def test_not_free_after_an_opponent(self):
        self.assertFalse(state.free_ally_repeat(self._teamed([bet("them", 4)]), "me"))

    def test_own_oracle_does_not_spend_the_discount(self):
        history = [bet("ally", 4), oracle("me", True)]
        self.assertTrue(state.free_ally_repeat(self._teamed(history), "me"))

    def test_an_intervening_skip_restores_the_cost(self):
        history = [bet("ally", 4), {"type": EventClass.SKIP, "card_id": 7, "player": "them"}]
        self.assertFalse(state.free_ally_repeat(self._teamed(history), "me"))

    def test_solo_players_never_repeat_free(self):
        self.assertFalse(state.free_ally_repeat(game(history=[bet("them", 4)]), "me"))


class TestRead(unittest.TestCase):
    def test_own_and_common_cards_are_known(self):
        table = state.read(game(**{"common_hand": [passive(9, 1, 3)]}))
        self.assertEqual(sorted(table.known), [(1, 3), (3, 1), (5, 2)])
        self.assertEqual(table.unknown, 2)

    def test_a_teammates_cards_are_known_too(self):
        players = [{"nickname": "me", "n_cards": 1, "team": 1, "amber": 0},
                   {"nickname": "ally", "n_cards": 1, "team": 1, "amber": 0},
                   {"nickname": "them", "n_cards": 1, "team": 2, "amber": 0}]
        hands = [{"nickname": "me", "hand": [passive(0, 3, 1)]},
                 {"nickname": "ally", "hand": [passive(1, 4, 2)]},
                 {"nickname": "them", "hand": [passive(2, 0, 0, hidden=True)]}]
        table = state.read(game(players=players, hands=hands))
        self.assertEqual(sorted(table.known), [(3, 1), (4, 2)])
        self.assertEqual(table.unknown, 1)

    def test_opponents_active_cards_are_not_passive_cards(self):
        hands = [{"nickname": "me", "hand": [passive(0, 3, 1)]},
                 {"nickname": "them", "hand": [passive(1, 0, 0, hidden=True),
                                               active(2, CardClass.HIDDEN_ACTIVE),
                                               active(3, CardClass.OPEN_USED_JOKER)]}]
        self.assertEqual(state.read(game(hands=hands)).unknown, 1)

    def test_own_actives_are_listed_by_kind(self):
        hands = [{"nickname": "me", "hand": [passive(0, 3, 1),
                                             active(1, CardClass.OPEN_UNUSED_JOKER),
                                             active(2, CardClass.OPEN_UNUSED_JOKER),
                                             active(3, CardClass.OPEN_UNUSED_ORACLE),
                                             active(4, CardClass.OPEN_USED_REPEAT)]},
                 {"nickname": "them", "hand": [passive(5, 0, 0, hidden=True)]}]
        table = state.read(game(hands=hands))
        self.assertEqual(table.my_actives["jokers"], (1, 2))
        self.assertEqual(table.my_actives["oracles"], (3,))
        self.assertEqual(table.my_actives["repeats"], ())

    def test_ranks_of_opponents_cards_are_never_read(self):
        """A revealed opponent hand must not change what this seat counts."""
        hands = [{"nickname": "me", "hand": [passive(0, 3, 1)]},
                 {"nickname": "them", "hand": [passive(1, 5, 2), passive(2, 5, 3)]}]
        table = state.read(game(hands=hands))
        self.assertEqual(table.known, ((3, 1),))
        self.assertEqual(table.unknown, 2)


class TestCost(unittest.TestCase):
    def _economy(self, amber, prices=None, step=10, **rules):
        rules = {"economy": 1, **rules}
        players = [{"nickname": "me", "n_cards": 2, "team": None, "amber": amber},
                   {"nickname": "them", "n_cards": 2, "team": None, "amber": 0}]
        if prices is None:
            prices = {"jokers": 10, "repeats": 10, "oracles": 10}
        return state.read(game(rules=rules, players=players,
                               power_prices=prices, amber_price_step=step))

    def test_dealt_powers_cost_no_amber(self):
        table = state.read(game(rules={"jokers": 2}))
        self.assertEqual(state.price(table, "jokers"), 0)

    def test_dealt_availability_is_what_the_hand_holds(self):
        hands = [{"nickname": "me", "hand": [active(1, CardClass.OPEN_UNUSED_JOKER)]},
                 {"nickname": "them", "hand": [passive(2, 0, 0, hidden=True)]}]
        table = state.read(game(rules={"jokers": 1}, hands=hands))
        self.assertEqual(state.available(table, {"jokers": 1}, "jokers"), 1)

    def test_a_second_use_costs_a_step_more(self):
        table = self._economy(100, jokers=1)
        self.assertEqual(state.turn_cost(table, "jokers", 2), 30)
        self.assertEqual(state.turn_cost(table, "jokers", 3), 60)

    def test_availability_prices_the_whole_turn(self):
        # 30 amber buys two jokers at 10 + 20, not three at 10 each.
        self.assertEqual(state.available(self._economy(30, jokers=1), {"jokers": 1}, "jokers"), 2)

    def test_a_disabled_kind_is_unavailable(self):
        self.assertEqual(state.available(self._economy(500), {"jokers": 0}, "jokers"), 0)


if __name__ == "__main__":
    unittest.main()
