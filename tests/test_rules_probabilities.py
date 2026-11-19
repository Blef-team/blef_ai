import logging
import random
import sys
import unittest
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.rules import deals, probabilities as probs, sets, state  # noqa: E402
from tests.test_rules_sets import ENGINE_REPO, ENGINE_SHARED, engine_sets  # noqa: E402
from tests.test_rules_state import bet, oracle  # noqa: E402


def table(deck_size=24, known=(), unknown=0, **kwargs):
    fields = dict(
        deck_size=deck_size, check_action_id=sets.anchors(deck_size).check,
        known=tuple(known), unknown=unknown, my_actives={}, economy=False, amber=0,
        prices={}, standing=None, ladder=None, constraints=(), own_claim_under_standing=False,
    )
    fields.update(kwargs)
    return state.Table(**fields)


def holds(cards, action_id, deck_size, wildcards):
    """Whether a set exists in a concrete pool. Written out longhand so the test
    does not lean on the same reasoning as the code it checks."""
    details = sets.set_details(action_id, deck_size)
    ranks = [r for r, _ in cards]
    suits = [s for _, s in cards]
    kind = details["set_type"]
    if kind == "High card":
        return ranks.count(details["detail_1"]) + wildcards >= 1
    if kind == "Pair":
        return ranks.count(details["detail_1"]) + wildcards >= 2
    if kind == "Three of a kind":
        return ranks.count(details["detail_1"]) + wildcards >= 3
    if kind == "Four of a kind":
        return ranks.count(details["detail_1"]) + wildcards >= 4
    if kind == "Two pairs":
        short = max(0, 2 - ranks.count(details["detail_1"])) + max(0, 2 - ranks.count(details["detail_2"]))
        return short <= wildcards
    if kind == "Full house":
        short = max(0, 3 - ranks.count(details["detail_1"])) + max(0, 2 - ranks.count(details["detail_2"]))
        return short <= wildcards
    if kind == "Flush":
        return suits.count(details["detail_1"]) + wildcards >= 5
    if "Straight flush" in kind:
        suit = details["detail_1"]
        return sum(1 for r in details["details"] if (r, suit) not in cards) <= wildcards
    return sum(1 for r in details["details"] if r not in ranks) <= wildcards


def brute(action_id, deck_size, known, unknown, wildcards, constraints=()):
    """Exact probability by enumerating every deal the unseen cards could be, kept
    only where every constraint holds."""
    ranks = sets.anchors(deck_size).ranks
    residual = [c for c in ((r, s) for r in range(ranks) for s in range(4)) if c not in known]
    kept = hits = 0
    for draw in combinations(residual, unknown):
        pool = tuple(known) + draw
        if any(holds(pool, set_id, deck_size, jokers) != expected
               for set_id, jokers, expected in constraints):
            continue
        kept += 1
        hits += holds(pool, action_id, deck_size, wildcards)
    return (hits / kept) if kept else None


class TestAgainstEnumeration(unittest.TestCase):
    def _compare(self, known, unknown, wildcards, deck_size=24):
        subject = table(deck_size=deck_size, known=known, unknown=unknown)
        for action_id in range(sets.anchors(deck_size).check):
            self.assertAlmostEqual(
                probs.existence(subject, action_id, wildcards),
                brute(action_id, deck_size, known, unknown, wildcards),
                places=9,
                msg=f"set {action_id} ({sets.set_details(action_id, deck_size)['set_type']}), "
                    f"{unknown} unknown, {wildcards} wildcards",
            )

    def test_every_set_with_two_unknown_cards(self):
        self._compare(known=((0, 0), (3, 1), (3, 2)), unknown=2, wildcards=0)

    def test_every_set_with_a_wildcard(self):
        self._compare(known=((0, 0), (3, 1), (3, 2)), unknown=2, wildcards=1)

    def test_every_set_with_two_wildcards(self):
        self._compare(known=((5, 3),), unknown=3, wildcards=2)

    def test_every_set_on_the_32_card_deck(self):
        self._compare(known=((0, 0), (1, 1), (7, 3)), unknown=2, wildcards=1, deck_size=32)

    def test_every_set_on_the_40_card_deck(self):
        self._compare(known=((0, 0), (4, 1), (9, 3)), unknown=2, wildcards=1, deck_size=40)

    def test_nothing_known(self):
        self._compare(known=(), unknown=3, wildcards=0)


@unittest.skipUnless((ENGINE_SHARED / "sets.py").exists(), f"engine checkout not at {ENGINE_REPO}")
class TestTheLonghandRuleIsTheEngines(unittest.TestCase):
    """`holds` writes the rule out apart from the code it checks; the engine's is
    the one that decides rounds."""

    def test_they_agree_on_random_pools(self):
        engine = engine_sets()
        logging.disable(logging.INFO)
        self.addCleanup(logging.disable, logging.NOTSET)
        rng = random.Random(0)
        for deck_size in sets.DECK_SIZES:
            deck = [(r, s) for r in range(sets.anchors(deck_size).ranks) for s in range(4)]
            for _ in range(30):
                pool = rng.sample(deck, rng.randint(2, 12))
                hands = [{"hand": [{"class": state.CardClass.OPEN_PASSIVE, "rank": r, "suit": s}
                                   for r, s in pool]}]
                for action_id in range(sets.anchors(deck_size).check):
                    for wildcards in range(3):
                        self.assertEqual(
                            holds(pool, action_id, deck_size, wildcards),
                            engine.determine_set_existence(hands, [], action_id, {"deck_size": deck_size},
                                                           wildcards),
                            f"deck {deck_size}, set {action_id}, {wildcards} wildcards, {sorted(pool)}")


class TestShape(unittest.TestCase):
    def test_a_set_already_on_the_visible_cards_is_certain(self):
        subject = table(known=((3, 0), (3, 1), (3, 2)), unknown=4)
        three_of_a_kind = next(a for a in range(88)
                               if sets.set_details(a, 24) == {"set_type": "Three of a kind", "detail_1": 3})
        self.assertEqual(probs.existence(subject, three_of_a_kind), 1.0)

    def test_wildcards_never_hurt(self):
        subject = table(known=((0, 0), (2, 2)), unknown=3)
        for action_id in range(88):
            previous = 0.0
            for wildcards in range(4):
                current = probs.existence(subject, action_id, wildcards)
                self.assertGreaterEqual(current + 1e-12, previous, f"set {action_id}, {wildcards} wildcards")
                previous = current

    def test_more_unknown_cards_never_hurt(self):
        for action_id in range(88):
            previous = 0.0
            for unknown in range(5):
                current = probs.existence(table(known=((0, 0),), unknown=unknown), action_id)
                self.assertGreaterEqual(current + 1e-12, previous, f"set {action_id}, {unknown} unknown")
                previous = current

    def test_four_of_a_kind_needs_the_cards_or_the_wildcards(self):
        # Two of the rank in hand and one card to come: two short without help,
        # one draw away with a wildcard, and certain with two.
        subject = table(known=((0, 0), (0, 1)), unknown=1)
        four = next(a for a in range(88)
                    if sets.set_details(a, 24) == {"set_type": "Four of a kind", "detail_1": 0})
        self.assertEqual(probs.existence(subject, four), 0.0)
        self.assertAlmostEqual(probs.existence(subject, four, wildcards=1), 2 / 22, places=12)
        self.assertEqual(probs.existence(subject, four, wildcards=2), 1.0)

    def test_out_of_range_ids_are_refused(self):
        subject = table()
        for action_id in (subject.check_action_id, -1):
            with self.assertRaises(AssertionError):
                probs.existence(subject, action_id)

    def test_every_probability_is_a_probability(self):
        for deck_size in sets.DECK_SIZES:
            subject = table(deck_size=deck_size, known=((0, 0), (1, 1)), unknown=4)
            for wildcards in (0, 2):
                for probability in probs.existence_vector(subject, wildcards):
                    self.assertTrue(0.0 <= probability <= 1.0)


class TestConstrainedByVerdicts(unittest.TestCase):
    """Every belief is an expectation over the deals the verdicts still allow, so a
    verdict decides what it entails without anything having to spell the entailment
    out."""

    def _ids(self, deck_size=24):
        find = lambda pred: next(a for a in range(sets.anchors(deck_size).check)
                                 if pred(sets.set_details(a, deck_size)))
        return find

    def test_matches_enumeration_of_the_allowed_deals(self):
        find = self._ids()
        verified = find(lambda d: d["set_type"] == "Full house"
                        and (d.get("detail_1"), d.get("detail_2")) == (3, 0))
        known, unknown = ((0, 1), (1, 2)), 4
        constraints = ((verified, 0, True),)
        subject = table(known=known, unknown=unknown, constraints=constraints)
        for action_id in range(88):
            expected = brute(action_id, 24, known, unknown, 0, constraints)
            self.assertAlmostEqual(probs.existence(subject, action_id), expected, places=9,
                                   msg=f"set {action_id}")

    def test_a_verified_claim_vouches_for_what_it_covers(self):
        find = self._ids()
        verified = find(lambda d: d["set_type"] == "Full house"
                        and (d.get("detail_1"), d.get("detail_2")) == (3, 0))
        three_queens = find(lambda d: d == {"set_type": "Three of a kind", "detail_1": 3})
        four_queens = find(lambda d: d == {"set_type": "Four of a kind", "detail_1": 3})
        subject = table(known=((0, 1), (1, 2)), unknown=8, constraints=((verified, 0, True),))
        self.assertEqual(probs.existence(subject, three_queens), 1.0)
        # Three Queens are vouched for, and one wildcard makes the fourth.
        self.assertEqual(probs.existence(subject, four_queens, wildcards=1), 1.0)
        self.assertLess(probs.existence(subject, four_queens), 1.0)

    def test_a_refuted_straight_stays_refuted(self):
        """The case a per-atom summary cannot hold: a five-rank claim ruled false
        says only that one of the five is missing, not which."""
        straight = next(a for a in range(sets.anchors(32).check)
                        if sets.set_details(a, 32)["set_type"] == "Straight 1")
        subject = table(deck_size=32, known=((7, 0), (3, 0)), unknown=7,
                        constraints=((straight, 0, False),))
        self.assertEqual(probs.existence(subject, straight), 0.0)
        # Unrefuted, the same claim is merely unlikely.
        self.assertGreater(probs.existence(table(deck_size=32, known=((7, 0), (3, 0)), unknown=7),
                                           straight), 0.0)

    def test_a_refutation_still_allows_what_it_does_not_cover(self):
        straight = next(a for a in range(sets.anchors(32).check)
                        if sets.set_details(a, 32)["set_type"] == "Straight 1")
        subject = table(deck_size=32, known=((7, 0), (3, 0)), unknown=7,
                        constraints=((straight, 0, False),))
        # A wildcard covers the one rank the refutation says is missing.
        self.assertGreater(probs.existence(subject, straight, wildcards=1), 0.0)

    def test_a_verdict_the_table_already_proves_changes_nothing(self):
        # Constrained, beliefs come from counting deals; unconstrained, from the
        # closed forms. A verdict every deal passes has to leave them as they were.
        known = ((0, 1), (3, 2))
        proven = of_a_kind(24, "High card", 3)
        plain = table(known=known, unknown=4)
        told = table(known=known, unknown=4, constraints=((proven, 0, True),))
        for action_id in range(88):
            self.assertAlmostEqual(probs.existence(told, action_id), probs.existence(plain, action_id),
                                   places=9, msg=f"set {action_id}")

    def test_the_ladder_agrees_with_the_single_vectors(self):
        find = self._ids()
        verified = find(lambda d: d == {"set_type": "Pair", "detail_1": 2})
        subject = table(known=((0, 1),), unknown=5, constraints=((verified, 0, True),))
        rungs = probs.turn_beliefs(subject, 2)[0]
        for wildcards in range(3):
            self.assertEqual(rungs[wildcards], probs.existence_vector(subject, wildcards))


class TestConditioningOnAGuess(unittest.TestCase):
    """An opponent's guess is fed in as one more constraint, but it is an assumption
    rather than a fact, so it may turn out to be one no deal supports."""

    def test_conditioning_matches_enumeration(self):
        known, unknown = ((0, 1), (1, 2)), 4
        guess = state.Guess(9, False, "them")
        subject = table(known=known, unknown=unknown)
        vector = probs.turn_beliefs(subject, 0, (guess,))[1][0][0]
        for action_id in range(88):
            expected = brute(action_id, 24, known, unknown, 0, ((guess.set_id, int(guess.jokered), True),))
            self.assertAlmostEqual(vector[action_id], expected, places=9, msg=f"set {action_id}")

    def test_the_round_s_verdicts_are_carried_along(self):
        verified = next(a for a in range(88)
                        if sets.set_details(a, 24) == {"set_type": "Pair", "detail_1": 2})
        known, unknown = ((0, 1),), 4
        guess = state.Guess(11, False, "them")
        subject = table(known=known, unknown=unknown, constraints=((verified, 0, True),))
        vector = probs.turn_beliefs(subject, 0, (guess,))[1][0][0]
        for action_id in range(88):
            expected = brute(action_id, 24, known, unknown, 0,
                             ((verified, 0, True), (guess.set_id, int(guess.jokered), True)))
            self.assertAlmostEqual(vector[action_id], expected, places=9, msg=f"set {action_id}")

    def test_an_impossible_guess_cannot_be_conditioned_on(self):
        # Every card of the claimed rank is already visible elsewhere.
        subject = table(known=((1, 0), (1, 1), (1, 2), (1, 3)), unknown=1)
        four_of_them = next(a for a in range(88)
                            if sets.set_details(a, 24) == {"set_type": "Four of a kind", "detail_1": 0})
        self.assertIsNone(probs.turn_beliefs(subject, 0, (state.Guess(four_of_them, False, "them"),))[1][0])

    def test_no_guess_is_nothing_to_condition_on(self):
        self.assertIsNone(probs.turn_beliefs(table(unknown=3), 0, (None,))[1][0])

    def test_the_ladder_and_its_conditionals_come_from_one_draw(self):
        """Asked together, they count the same sampled deals, so P(set) is never below
        P(guess) * P(set | guess): the deals holding both are among those holding the
        set. Two separate draws break it by sampling noise alone."""
        verdict = (of_a_kind(40, "Pair", 5), 0, True)
        subject = table(deck_size=40, known=((0, 0), (1, 1), (2, 2), (5, 3), (7, 0), (9, 1)), unknown=8,
                        constraints=(verdict,))
        guess = state.Guess(of_a_kind(40, "Pair", 3), False, "them")
        ladder, (conditional,) = probs.turn_beliefs(subject, 1, (guess,))
        p_guess = ladder[0][guess.set_id]  # the guess is assumed without a wildcard
        for wildcards in range(2):
            for action_id, (alone, given) in enumerate(zip(ladder[wildcards], conditional[wildcards])):
                self.assertLessEqual(p_guess * given, alone + 1e-12, f"set {action_id}")

    def test_each_wildcard_count_has_a_conditional_of_its_own(self):
        """A claim made without a wildcard is weighed against what the guess implies
        without one, however many the turn could have loaded."""
        subject = table(known=((0, 1),), unknown=5)
        guess = state.Guess(11, False, "them")
        _, (conditional,) = probs.turn_beliefs(subject, 1, (guess,))
        _, (alone,) = probs.turn_beliefs(subject, 0, (guess,))
        self.assertEqual(conditional[0], alone[0])
        self.assertNotEqual(conditional[1], conditional[0])


def of_a_kind(deck_size, set_type, rank):
    return next(a for a in range(sets.anchors(deck_size).check)
                if sets.set_details(a, deck_size) == {"set_type": set_type, "detail_1": rank})


class TestSampledPath(unittest.TestCase):
    """Past the draw budget the deals are sampled. The estimate has to stay close to
    the enumeration, has to be the same answer twice, and has to keep the verdicts
    however few sampled deals agree with them."""

    def _big(self, constraints=()):
        # 34 cards unseen and 8 of them dealt out: far past the budget.
        return table(deck_size=40, known=((0, 0), (1, 1), (2, 2), (5, 3), (7, 0), (9, 1)), unknown=8,
                     constraints=constraints)

    def test_close_to_the_enumeration(self):
        # 20,349 deals: enumerated by default, sampled under a smaller budget.
        known, unknown = ((0, 1), (1, 2), (4, 0)), 5
        variants = (((of_a_kind(24, "Pair", 2), 0, True),),)
        [(exact_matched, (exact,))], exhaustive = deals.tallies(24, known, unknown, variants, 0)
        [(matched, (sampled,))], sampled_exhaustive = deals.tallies(
            24, known, unknown, variants, 0, n_target=20_000, draw_cap=20_000, seed=0)
        self.assertTrue(exhaustive)
        self.assertFalse(sampled_exhaustive)
        worst = max(abs(s / matched - e / exact_matched) for s, e in zip(sampled, exact))
        self.assertLess(worst, 0.05, f"worst difference {worst:.3f}")

    def test_the_same_state_gives_the_same_answer(self):
        subject = self._big(((of_a_kind(40, "Pair", 3), 0, True),))
        probs._beliefs.cache_clear()
        first = probs.existence_vector(subject)
        probs._beliefs.cache_clear()
        second = probs.existence_vector(subject)
        self.assertEqual(first, second)

    def test_a_verdict_few_sampled_deals_agree_with_is_kept(self):
        """A verdict was true of the deal actually dealt, so the deals agreeing with
        it are the ones to believe, however few of them the sample holds."""
        four = of_a_kind(40, "Four of a kind", 3)
        probs._beliefs.cache_clear()
        self.assertEqual(probs.existence(self._big(((four, 0, True),)), four), 1.0)

    def test_a_guess_few_sampled_deals_support_is_not_conditioned_on(self):
        guess = state.Guess(of_a_kind(40, "Four of a kind", 3), False, "them")
        probs._beliefs.cache_clear()
        self.assertIsNone(probs.turn_beliefs(self._big(), 0, (guess,))[1][0])


class TestVectors(unittest.TestCase):
    def test_sets_at_or_below_the_bar_are_zeroed(self):
        vector = probs.existence_vector(table(known=((0, 0),), unknown=4), above=10)
        self.assertEqual(vector[:11], [0.0] * 11)
        self.assertGreater(sum(vector[11:]), 0)

    def test_generic_vector_counts_every_passive_card(self):
        game_state = {
            "rules": {"deck_size": 24},
            "history": [],
            "common_hand": [{"id": 0, "class": state.CardClass.OPEN_PASSIVE, "rank": 2, "suit": 1}],
            "hands": [
                {"nickname": "me", "hand": [{"id": 1, "class": state.CardClass.OPEN_PASSIVE, "rank": 4, "suit": 0},
                                            {"id": 2, "class": state.CardClass.OPEN_UNUSED_JOKER}]},
                {"nickname": "them", "hand": [{"id": 3, "class": state.CardClass.HIDDEN_PASSIVE},
                                              {"id": 4, "class": state.CardClass.HIDDEN_ACTIVE}]},
            ],
        }
        # Two passive cards in hands; the joker and the opponent's active are not cards
        # any set can be built from, and only the common card's rank is known.
        expected = probs.existence(table(known=((2, 1),), unknown=2), 0)
        self.assertAlmostEqual(probs.generic_vector(game_state)[0], expected, places=12)

    def test_certain_floor_is_the_highest_guaranteed_set(self):
        self.assertEqual(probs.certain_floor([1.0, 1.0, 0.4, 0.0]), 1)
        self.assertEqual(probs.certain_floor([0.5, 0.2]), 0)

    def test_the_bet_floor_strikes_out_more_than_the_certain_ones(self):
        # A claim the public cards make 70% likely is nearly as empty as one they
        # guarantee, and the agent should not be spending a turn on either.
        vector = [1.0, 0.8, 0.5, 0.2]
        self.assertEqual(probs.certain_floor(vector), 0)
        self.assertEqual(probs.certain_floor(vector, 0.70), 1)

    def _heard(self, history):
        return {"rules": {"deck_size": 24}, "history": history, "common_hand": [],
                "hands": [{"nickname": n, "hand": [{"id": 10 * i + j, "class": state.CardClass.HIDDEN_PASSIVE}
                                                   for j in range(3)]}
                          for i, n in enumerate(("me", "them"))]}

    def test_being_told_a_guess_lifts_what_it_would_imply(self):
        # A pair of nines claimed makes three of a kind nines a far shorter step than
        # it looks to somebody told nothing.
        history = [{"type": 0, "player": "them", "set_id": 6, "jokered": False, "joker_card_id": None,
                    "trapped": False}]
        plain = probs.generic_vector(self._heard(history))
        told = probs.generic_vector(self._heard(history), told=True)
        self.assertGreater(told[30], plain[30])
        self.assertAlmostEqual(told[6], 1.0, places=9)

    def test_with_nothing_claimed_it_is_the_plain_vector(self):
        empty = self._heard([])
        self.assertEqual(probs.generic_vector(empty, told=True), probs.generic_vector(empty))

    def test_a_guess_no_deal_allows_is_heard_as_nothing(self):
        # Three of a rank, claimed after a pair of it was refuted: hearing it takes
        # none of the verdicts away.
        pair, three = of_a_kind(24, "Pair", 2), of_a_kind(24, "Three of a kind", 2)
        history = [bet("them", pair), oracle("me", False), bet("them", three)]
        told = probs.generic_vector(self._heard(history), told=True)
        self.assertEqual(told[pair], 0.0)


if __name__ == "__main__":
    unittest.main()
