import os
import sys
import unittest
from collections import namedtuple
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.rules import sets  # noqa: E402

ENGINE_REPO = Path(os.environ.get("ENGINE_REPO", Path(__file__).resolve().parents[2] / "blef_game_engine"))
ENGINE_PLAY = ENGINE_REPO / "api" / "play.py"


def _engine_decoder():
    """The engine's own decoder, exec'd out of play.py.

    Imported by source slice rather than as a module: play.py pulls in boto3 and
    the engine's shared package at import time, none of which this needs.
    """
    source = ENGINE_PLAY.read_text(encoding="utf-8")
    start = source.index("_SetLayout = namedtuple")
    end = source.index("def check_high_card")
    namespace = {"combinations": combinations, "namedtuple": namedtuple, "RuleValues": type("RuleValues", (), {"DECK_SIZE_DEFAULT": 24})}
    exec(compile(source[start:end], str(ENGINE_PLAY), "exec"), namespace)
    return namespace["get_set_details_from_action_id"]


class TestAnchors(unittest.TestCase):
    def test_anchors_per_deck(self):
        self.assertEqual([sets.anchors(d).check for d in (24, 32, 40)], [88, 145, 209])

    def test_unsupported_deck_is_rejected(self):
        with self.assertRaises(ValueError):
            sets.anchors(36)

    def test_past_the_last_set_is_none(self):
        for deck_size in sets.DECK_SIZES:
            self.assertIsNone(sets.set_details(sets.anchors(deck_size).check, deck_size))


class TestSeniority(unittest.TestCase):
    def test_every_id_decodes(self):
        for deck_size in sets.DECK_SIZES:
            for action_id in range(sets.anchors(deck_size).check):
                self.assertIsNotNone(sets.set_details(action_id, deck_size), f"{deck_size}/{action_id}")

    def test_tiers_are_contiguous_and_ordered(self):
        expected = {24: ["High card", "Pair", "Two pairs", "Straight", "Three of a kind",
                         "Full house", "Flush", "Four of a kind", "Straight flush"]}
        expected[32] = expected[40] = ["High card", "Pair", "Two pairs", "Straight", "Three of a kind",
                                       "Flush", "Full house", "Four of a kind", "Straight flush"]
        for deck_size in sets.DECK_SIZES:
            order = []
            for action_id in range(sets.anchors(deck_size).check):
                tier = sets.set_details(action_id, deck_size)["set_type"]
                tier = "Straight" if "traight" in tier and "flush" not in tier else tier
                if not order or order[-1] != tier:
                    order.append(tier)
            self.assertEqual(order, expected[deck_size], f"{deck_size}-card deck")

    def test_great_straight_flush_tops_the_32_card_deck(self):
        top = sets.set_details(sets.anchors(32).check - 1, 32)
        self.assertEqual(top["set_type"], "Straight flush")
        self.assertEqual(len(top["details"]), 8)

    def test_no_great_straight_on_40(self):
        straights = [sets.set_details(a, 40) for a in range(sets.anchors(40).check)]
        widths = {len(d["details"]) for d in straights if d.get("details")}
        self.assertEqual(widths, {5})


@unittest.skipUnless(ENGINE_PLAY.exists(), f"engine checkout not at {ENGINE_REPO}")
class TestAgreesWithEngine(unittest.TestCase):
    """The rule has one home, in the engine. This pins the copy to it."""

    def test_every_set_id_matches(self):
        engine = _engine_decoder()
        for deck_size in sets.DECK_SIZES:
            for action_id in range(sets.anchors(deck_size).check):
                self.assertEqual(
                    sets.set_details(action_id, deck_size),
                    engine(action_id, deck_size),
                    f"deck {deck_size}, set_id {action_id}",
                )

    def test_check_anchor_is_one_past_the_last_set(self):
        engine = _engine_decoder()
        for deck_size in sets.DECK_SIZES:
            check = sets.anchors(deck_size).check
            self.assertIsNotNone(engine(check - 1, deck_size))
            self.assertIsNone(engine(check, deck_size))


if __name__ == "__main__":
    unittest.main()
