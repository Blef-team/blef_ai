import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("AWS_DEFAULT_REGION", "eu-central-1")

from cfr_ai import agent, lambda_function  # noqa: E402
from cfr_ai.keys import LAST_BET_SHIFT  # noqa: E402

BET, CHECK_EVENT = 0, 1


def card(rank, suit):
    return {"id": 0, "class": 2, "rank": rank, "suit": suit}


def hidden():
    return {"id": 0, "class": 0}


def state(teams, hands, mover, bets=()):
    """A move request: `hands` maps each seat to its cards, None where the mover cannot see one."""
    return {
        "cp_nickname": mover,
        "players": [{"nickname": n, "team": teams[n], "n_cards": len(hands[n])} for n in teams],
        "hands": [{"nickname": n, "hand": [card(*c) if c else hidden() for c in cards]}
                  for n, cards in hands.items() if cards
                  and (n == mover or teams[n] is not None and teams[n] == teams[mover])],
        "history": [{"type": BET, "set_id": s, "player": n} for n, s in bets],
    }


class TestSides(unittest.TestCase):
    TEAMS = {"Ann": 1, "Dazhbog": 2, "Morana": 1, "Veles": 2}

    def test_teammates_play_as_one_pooled_hand(self):
        asked = lambda_function.agent_state(state(
            self.TEAMS, {"Ann": [(0, 1), (5, 2)], "Dazhbog": [None] * 3, "Morana": [(3, 0)], "Veles": [None]},
            "Morana", [("Ann", 4), ("Dazhbog", 9)]))
        self.assertEqual([p["n_cards"] for p in asked["players"]], [3, 4])
        self.assertEqual(asked["players"][0]["nickname"], asked["cp_nickname"])
        self.assertEqual(asked["hands"], [{"nickname": asked["cp_nickname"], "hand": [
            {"value": 0, "colour": 1}, {"value": 5, "colour": 2}, {"value": 3, "colour": 0}]}])
        self.assertEqual(asked["history"], [{"action_id": 4}, {"action_id": 9}])

    def test_an_eliminated_teammate_adds_nothing(self):
        asked = lambda_function.agent_state(state(
            self.TEAMS, {"Ann": [], "Dazhbog": [None] * 5, "Morana": [(3, 0), (2, 2)], "Veles": [None] * 6}, "Morana"))
        self.assertEqual([p["n_cards"] for p in asked["players"]], [2, 11])
        self.assertEqual(len(asked["hands"][0]["hand"]), 2)

    def test_players_without_teams_keep_their_own_seats(self):
        teams = {"Ann": None, "Dazhbog": None, "Morana": None}
        asked = lambda_function.agent_state(state(
            teams, {"Ann": [None] * 2, "Dazhbog": [None], "Morana": [(1, 1)] * 3}, "Morana"))
        self.assertEqual(asked["players"], [{"nickname": "Ann", "n_cards": 2}, {"nickname": "Dazhbog", "n_cards": 1},
                                            {"nickname": "Morana", "n_cards": 3}])
        self.assertEqual((asked["cp_nickname"], len(asked["hands"][0]["hand"])), ("Morana", 3))

    def test_twelve_cards_a_side_find_their_setup(self):
        hands = {"Ann": [(r, 0) for r in range(6)], "Dazhbog": [None] * 5, "Morana": [(r, 1) for r in range(6)], "Veles": [None] * 4}
        with mock.patch.object(agent, "_ensure_loaded", side_effect=LookupError) as load, self.assertRaises(LookupError):
            agent.determine_action(lambda_function.agent_state(state(self.TEAMS, hands, "Morana")))
        load.assert_called_once_with((9, 12))


class TestLargeHands(unittest.TestCase):
    def test_a_lone_player_meets_a_pair(self):
        teams = {"Ann": None, "Porevit": 2, "Morana": 2}
        asked = lambda_function.agent_state(state(
            teams, {"Ann": [None] * 3, "Porevit": [(5, 0)] * 8, "Morana": [(4, 0)] * 8}, "Morana"))
        self.assertEqual([p["n_cards"] for p in asked["players"]], [3, 16])
        self.assertEqual(len(asked["hands"][0]["hand"]), 16)

    def test_a_key_tells_every_hand_size_apart(self):
        keys = [agent._compose_key(n, 40, 7, 9, 3) for n in range(1, 17)]
        self.assertEqual(len(set(keys)), 16)
        self.assertEqual({key >> LAST_BET_SHIFT for key in keys}, {keys[0] >> LAST_BET_SHIFT})


class TestTopSet(unittest.TestCase):
    """With 23 or 24 cards out between two sides she bids the highest set, or checks it."""

    def ask(self, ours, theirs, bets):
        return agent.determine_action({
            "cp_nickname": 1, "players": [{"nickname": 1, "n_cards": ours}, {"nickname": 2, "n_cards": theirs}],
            "history": [{"action_id": b} for b in bets],
            "hands": [{"nickname": 1, "hand": [{"value": i // 4, "colour": i % 4} for i in range(ours)]}]})

    def test_bids_it_until_it_stands(self):
        for ours, theirs in ((12, 12), (12, 11), (11, 12)):
            self.assertEqual([self.ask(ours, theirs, b) for b in ([], [66], [70, 86], [87], [40, 87])], [87, 87, 87, 88, 88])

    def test_leaves_smaller_totals_to_the_strategies(self):
        with mock.patch.object(agent, "_ensure_loaded", side_effect=LookupError), self.assertRaises(LookupError):
            self.ask(12, 10, [])


if __name__ == "__main__":
    unittest.main()
