"""How likely a claimed set is to exist, given everything this seat can see or has
been told.

The unseen cards are ordinary cards only — active cards are a separate class and
are counted out of the pool by `state.read` — so the deck holds no wildcards and a
set is filled from the draw alone. Wildcards enter as `wildcards`: one when the
guess being weighed is jokered, which the rules make a property of that one guess
rather than of a hand.

Whatever the round's oracle verdicts have settled travels on the table as
constraints, and every belief here is an expectation over the deals that satisfy
them. With no verdicts yet, that is the whole residual deck and the closed forms
below answer directly; once there are verdicts, the deals are counted in
`deals.py`. The three vectors an agent uses — its own, the public one, and one
conditioned on an opponent's guess — differ only in which cards they treat as
known and which constraints they carry.
"""

import math
from functools import lru_cache
from typing import Tuple

from shared.rules import deals, sets, state


@lru_cache(maxsize=8192)
def _binom(n, k):
    if k < 0 or n < k:
        return 0
    return math.comb(n, k)


def _at_least(good, pool, draws, needed):
    """P(the draw contains at least `needed` of the `good` cards in `pool`)."""
    if needed <= 0:
        return 1.0
    total = _binom(pool, draws)
    if not total:
        return 0.0
    short = sum(_binom(good, i) * _binom(pool - good, draws - i) for i in range(needed))
    return 1.0 - short / total


def _both(good1, good2, pool, draws, need1, need2, wildcards):
    """P(two ranks are each filled, wildcards covering whatever the draw misses).

    The wildcards are shared between the two, so the shortfalls are summed rather
    than tested apart.
    """
    total = _binom(pool, draws)
    if not total:
        return 0.0
    rest = pool - good1 - good2
    hits = 0
    for i in range(min(draws, good1) + 1):
        for j in range(min(draws - i, good2) + 1):
            if max(0, need1 - i) + max(0, need2 - j) > wildcards:
                continue
            hits += _binom(good1, i) * _binom(good2, j) * _binom(rest, draws - i - j)
    return hits / total


def _all_present(missing, copies, pool, draws, wildcards):
    """P(at most `wildcards` of `missing` elements stay absent from the draw).

    Each absent element has the same `copies` cards left in the pool — 4 for a rank
    nobody has shown, 1 for a named card — so the count of elements still absent
    after the draw comes out of inclusion-exclusion over which of them the draw
    misses, rather than out of a sum over every way to hit them.
    """
    if missing <= wildcards:
        return 1.0
    total = _binom(pool, draws)
    if not total:
        return 0.0
    # absent[i] = sum over i-subsets of P(none of their cards are drawn)
    absent = [_binom(missing, i) * _binom(pool - copies * i, draws) / total for i in range(missing + 1)]
    probability = 0.0
    for j in range(wildcards + 1):
        probability += sum((-1) ** (i - j) * _binom(i, j) * absent[i] for i in range(j, missing + 1))
    return min(1.0, max(0.0, probability))


def _unconstrained(action_id, deck_size, known, unknown, wildcards):
    details = sets.set_details(action_id, deck_size)
    if not details:
        return 0.0
    ranks = sets.anchors(deck_size).ranks
    set_type = details["set_type"]

    by_rank = [0] * ranks
    by_suit = [0] * 4
    for rank, suit in known:
        by_rank[rank] += 1
        by_suit[suit] += 1
    pool = deck_size - len(known)

    if set_type in sets.OF_A_KIND:
        rank = details["detail_1"]
        needed = sets.OF_A_KIND[set_type] - by_rank[rank] - wildcards
        return _at_least(4 - by_rank[rank], pool, unknown, needed)

    if set_type == "Flush":
        suit = details["detail_1"]
        needed = 5 - by_suit[suit] - wildcards
        return _at_least(ranks - by_suit[suit], pool, unknown, needed)

    if set_type in ("Two pairs", "Full house"):
        high, low = details["detail_1"], details["detail_2"]
        want_high = 3 if set_type == "Full house" else 2
        need1 = max(0, want_high - by_rank[high])
        need2 = max(0, 2 - by_rank[low])
        if need1 + need2 <= wildcards:
            return 1.0
        return _both(4 - by_rank[high], 4 - by_rank[low], pool, unknown, need1, need2, wildcards)

    if "Straight flush" in set_type:
        suit = details["detail_1"]
        missing = sum(1 for rank in details["details"] if (rank, suit) not in known)
        return _all_present(missing, 1, pool, unknown, wildcards)

    # Any other straight: a rank counts as present whatever suit showed up.
    missing = sum(1 for rank in details["details"] if not by_rank[rank])
    return _all_present(missing, 4, pool, unknown, wildcards)


def _closed_form(deck_size, known, unknown, up_to):
    total = sets.anchors(deck_size).check
    return tuple(tuple(_unconstrained(action_id, deck_size, frozenset(known), unknown, wildcards)
                       for action_id in range(total))
                 for wildcards in range(up_to + 1))


@lru_cache(maxsize=20000)
def _beliefs(deck_size: int, known: Tuple[Tuple[int, int], ...], unknown: int,
             variants: Tuple[Tuple[Tuple[int, int, bool], ...], ...], up_to: int):
    """P(each set exists) for 0..`up_to` wildcards, once per constraint set.

    The first variant is the one the round's verdicts alone allow; any others add a
    guess being assumed true. Unconstrained, the closed forms answer directly.
    Constrained, one draw of deals answers every variant, and a variant no deal
    supports comes back as None.
    """
    if not any(variants):
        return tuple(_closed_form(deck_size, known, unknown, up_to) for _ in variants)

    # Seeded from the question being asked, so a belief is a function of the state:
    # two calls about the same table agree, and a puzzling decision can be replayed.
    counted = deals.tallies(deck_size, known, unknown, variants, up_to,
                            seed=hash((deck_size, known, unknown, variants)) & 0xFFFFFFFF)
    if counted is None:
        deals.warn(f"no sampled deal satisfies the round's verdicts "
                   f"{list(variants[0])}; falling back to ignoring them")
        return tuple(_closed_form(deck_size, known, unknown, up_to) for _ in variants)

    results, exhaustive = counted
    out = []
    for slot, (matched, per_wildcard) in enumerate(results):
        if not matched:
            if slot == 0 and exhaustive:
                # Every verdict was true of the deal that was actually dealt, and
                # this seat's own cards are part of that deal, so some deal always
                # satisfies them. None doing so means the verdicts have been read
                # differently from the way the engine meant them.
                deals.warn(f"no deal satisfies the round's verdicts "
                           f"{list(variants[0])}; falling back to ignoring them")
                out.append(_closed_form(deck_size, known, unknown, up_to))
            else:
                out.append(None)
            continue
        out.append(tuple(tuple(count / matched for count in vector.tolist())
                         for vector in per_wildcard))
    return tuple(out)


def _key(known):
    return tuple(sorted((int(rank), int(suit)) for rank, suit in known))


def zeroed(vector, above):
    """A belief vector with everything at or below `above` struck out."""
    vector = list(vector)
    if above is not None:
        for action_id in range(min(above + 1, len(vector))):
            vector[action_id] = 0.0
    return vector


def turn_beliefs(table: state.Table, up_to: int, guesses=(), above: int = None):
    """Everything one turn needs to weigh, from a single draw of deals.

    Returns the ladder — P(each set exists) for 0..`up_to` wildcards — and one
    conditional per guess, a ladder of its own, or None when no deal supports that
    guess.
    """
    variants = (table.constraints,) + tuple(
        table.constraints + ((int(g.set_id), int(g.jokered), True),) for g in guesses if g is not None)
    rungs = _beliefs(table.deck_size, _key(table.known), table.unknown, variants, int(up_to))
    ladder = [zeroed(vector, above) for vector in rungs[0]]

    conditionals, slot = [], 1
    for guess in guesses:
        if guess is None:
            conditionals.append(None)
            continue
        vectors = rungs[slot]
        slot += 1
        conditionals.append(None if vectors is None else [zeroed(v, above) for v in vectors])
    return ladder, conditionals


def existence_vector(table: state.Table, wildcards: int = 0, above: int = None):
    """P(each set exists), with `wildcards` free fills. Sets at or below `above` are
    zeroed: they are not legal bets."""
    return turn_beliefs(table, int(wildcards), above=above)[0][int(wildcards)]


def existence(table: state.Table, action_id: int, wildcards: int = 0) -> float:
    """P(one named set exists), with `wildcards` free fills."""
    action_id = int(action_id)
    assert 0 <= action_id < table.check_action_id, action_id
    return existence_vector(table, wildcards)[action_id]


def generic_vector(game_state, above: int = None, told: bool = False, wildcards: int = 0):
    """P(each set exists) knowing only the public cards and the round's verdicts —
    the plausibility of a claim to somebody holding nothing, which is also what
    makes a set a certainty for everyone at the table — with `wildcards` free fills.

    `told` puts the standing guess among the things that somebody knows. It is not a
    fact the way a verdict is, but it is public, and a claim raised on top of it is
    one everybody who heard it finds natural. What may legally be claimed is not read
    from this: a guess nobody has tested would otherwise strike claims out by being
    made, and a seat could shrink the table's options by talking. A guess no deal
    allows is heard as nothing.
    """
    deck_size = int(game_state["rules"].get("deck_size", sets.DEFAULT_DECK_SIZE))
    known = state.passive_cards(game_state["common_hand"])
    unknown = sum(state.passive_count(hand["hand"]) for hand in game_state["hands"])
    constraints = state.verdict_constraints(game_state["history"])
    standing = state.standing_guess(game_state["history"]) if told else None
    variants = (constraints,) if standing is None else (
        constraints, constraints + ((int(standing.set_id), int(standing.jokered), True),))
    rungs = _beliefs(deck_size, _key(known), unknown, variants, int(wildcards))
    vectors = rungs[0] if rungs[-1] is None else rungs[-1]
    return zeroed(vectors[int(wildcards)], above)


def standing_probability(table: state.Table) -> float:
    """P(the guess now standing exists), which is what a check is betting against.

    A verdict on it is already among the constraints, so a verified guess comes out
    at exactly 1 and a refuted one — should anybody re-claim it — at exactly 0,
    without either being a special case here.
    """
    if table.standing is None:
        return 0.0
    return existence(table, table.standing.set_id, int(table.standing.jokered))


def certain_floor(vector, threshold=1.0):
    """The highest set the public cards already make at least `threshold` likely.
    Bets below it claim nothing, so bet selection starts above it.

    At 1.0 that is only what the table already guarantees. Lowering it weeds out
    claims that are not certain but are close enough that making them says almost
    nothing about the hand behind them.
    """
    floor = 0
    for action_id, probability in enumerate(vector):
        if probability >= threshold:
            floor = action_id
    return floor


def credible_above(vector, bar, threshold=1.0):
    """Whether some set above `bar` is at least `threshold` likely: whether a seat
    whose floor is `threshold` still has a claim it would make as credible."""
    return any(probability >= threshold for probability in vector[bar + 1:])
