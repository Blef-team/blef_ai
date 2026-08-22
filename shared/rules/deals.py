"""Counting the deals this seat can still be in, and what holds across them.

The only unknown in a round is which cards the opponents were dealt. Everything
public is a test on that: an oracle's verdict says a named claim is true, or that
it is false, of the cards actually on the table. So a belief is an expectation over
the deals that pass every such test — enumerated when there are few enough of them
to count, sampled when there are not.

A verdict is a fact rather than a reading of anybody's intent, so it filters deals
outright. An opponent's guess can be fed in the same way, as the weaker
assumption that it is true.
"""

import math
import sys
from functools import lru_cache
from itertools import combinations, islice

import numpy as np

from shared.rules import sets

def warn(message):
    print(f"WARNING: {message}", file=sys.stderr)


@lru_cache(maxsize=len(sets.DECK_SIZES))
def _specs(deck_size):
    """Every set grouped by the shape of its existence test, so a batch of deals is
    scored with a handful of array operations instead of one per set."""
    thresholds, pairs, houses, straights, flushes, flush_straights = [], [], [], [], [], []
    for action_id in range(sets.anchors(deck_size).check):
        details = sets.set_details(action_id, deck_size)
        kind = details["set_type"]
        if kind in sets.OF_A_KIND:
            thresholds.append((action_id, details["detail_1"], sets.OF_A_KIND[kind]))
        elif kind == "Two pairs":
            pairs.append((action_id, details["detail_1"], details["detail_2"]))
        elif kind == "Full house":
            houses.append((action_id, details["detail_1"], details["detail_2"]))
        elif kind == "Flush":
            flushes.append((action_id, details["detail_1"]))
        elif "Straight flush" in kind:
            flush_straights.append((action_id, details["detail_1"], tuple(details["details"])))
        else:
            straights.append((action_id, tuple(details["details"])))
    return tuple(thresholds), tuple(pairs), tuple(houses), tuple(straights), tuple(flushes), tuple(flush_straights)


def holds(action_id, deck_size, presence, by_rank, by_suit, wildcards):
    """Whether one claim holds, across a batch of deals."""
    details = sets.set_details(action_id, deck_size)
    kind = details["set_type"]
    if kind in sets.OF_A_KIND:
        return by_rank[:, details["detail_1"]] + wildcards >= sets.OF_A_KIND[kind]
    if kind == "Two pairs":
        return (np.maximum(0, 2 - by_rank[:, details["detail_1"]])
                + np.maximum(0, 2 - by_rank[:, details["detail_2"]])) <= wildcards
    if kind == "Full house":
        return (np.maximum(0, 3 - by_rank[:, details["detail_1"]])
                + np.maximum(0, 2 - by_rank[:, details["detail_2"]])) <= wildcards
    if kind == "Flush":
        return by_suit[:, details["detail_1"]] + wildcards >= 5
    if "Straight flush" in kind:
        suit = details["detail_1"]
        held = sum(presence[:, rank, suit].astype(np.int64) for rank in details["details"])
        return (len(details["details"]) - held) <= wildcards
    absent = sum((by_rank[:, rank] == 0).astype(np.int64) for rank in details["details"])
    return absent <= wildcards


def _holds_all(deck_size, presence, by_rank, by_suit, wildcards):
    """Whether every set holds, across a batch of deals: (deals, sets) of bool."""
    thresholds, pairs, houses, straights, flushes, flush_straights = _specs(deck_size)
    out = np.zeros((by_rank.shape[0], sets.anchors(deck_size).check), dtype=bool)
    for action_id, rank, needed in thresholds:
        out[:, action_id] = by_rank[:, rank] + wildcards >= needed
    for action_id, high, low in pairs:
        out[:, action_id] = (np.maximum(0, 2 - by_rank[:, high]) + np.maximum(0, 2 - by_rank[:, low])) <= wildcards
    for action_id, over, under in houses:
        out[:, action_id] = (np.maximum(0, 3 - by_rank[:, over]) + np.maximum(0, 2 - by_rank[:, under])) <= wildcards
    for action_id, ranks in straights:
        absent = np.zeros(by_rank.shape[0], dtype=np.int64)
        for rank in ranks:
            absent += (by_rank[:, rank] == 0)
        out[:, action_id] = absent <= wildcards
    for action_id, suit in flushes:
        out[:, action_id] = by_suit[:, suit] + wildcards >= 5
    for action_id, suit, ranks in flush_straights:
        held = np.zeros(by_rank.shape[0], dtype=np.int64)
        for rank in ranks:
            held += presence[:, rank, suit]
        out[:, action_id] = (len(ranks) - held) <= wildcards
    return out


def _counts(draw_ranks, draw_suits, ranks, known_presence, known_by_rank, known_by_suit):
    """Rank counts, suit counts and per-card presence for a batch of deals."""
    rows, drawn = draw_ranks.shape
    if drawn:
        flat = (np.repeat(np.arange(rows), drawn) * (ranks * 4)
                + draw_ranks.ravel().astype(np.int64) * 4
                + draw_suits.ravel().astype(np.int64))
        grid = np.bincount(flat, minlength=rows * ranks * 4).reshape(rows, ranks, 4)
    else:
        grid = np.zeros((rows, ranks, 4), dtype=np.int64)
    by_rank = grid.sum(axis=2) + known_by_rank[None, :]
    by_suit = grid.sum(axis=1) + known_by_suit[None, :]
    presence = (grid > 0) | known_presence[None, :, :]
    return presence, by_rank, by_suit


def tallies(deck_size, known, unknown, variants, up_to,
            n_target=5_000, draw_cap=50_000, min_positives=100, batch=5_000, seed=None):
    """How often each set holds across the deals passing each set of constraints.

    `variants` is one or more constraint sets, each a tuple of (set_id, wildcards,
    holds) triples; the deals are drawn once and tested against all of them, since
    drawing and counting a deal costs more than asking another question of it. The
    first variant sets the stop rule.

    Returns (results, exhaustive), where results[i] is (matched, tallies) for
    variant i and tallies[w] counts, for w wildcards, the deals in which each set
    holds. `exhaustive` says whether every deal was examined or a sample of them.

    A `matched` of zero is meaningful only when exhaustive: it says no deal satisfies
    that variant. That is impossible for verdicts, which were true of the deal
    actually dealt, but perfectly possible for an opponent's guess, which may be a
    lie. Sampled, a variant after the first with fewer
    than `min_positives` matches is reported as unmatched; the first keeps whatever
    matched, and None is returned only when nothing did.

    The budget is set in deals rather than in precision. Constraints stack, so the
    share of deals surviving them can fall to a few per cent, and a target set in
    surviving deals would then quietly cost the whole cap. What a decision needs is
    enough precision to rank its options, which a couple of thousand deals gives
    several times over.
    """
    ranks = sets.anchors(deck_size).ranks
    total_sets = sets.anchors(deck_size).check
    known = set(known)
    residual = [c for c in ((r, s) for r in range(ranks) for s in range(4)) if c not in known]
    pool = len(residual)
    assert 0 <= unknown <= pool, (unknown, pool)
    drawn = unknown

    known_presence = np.zeros((ranks, 4), dtype=bool)
    for rank, suit in known:
        known_presence[rank, suit] = True
    known_by_rank = known_presence.sum(axis=1).astype(np.int64)
    known_by_suit = known_presence.sum(axis=0).astype(np.int64)
    residual_ranks = np.array([r for r, _ in residual], dtype=np.int16)
    residual_suits = np.array([s for _, s in residual], dtype=np.int16)

    matched = [0] * len(variants)
    counted = [[np.zeros(total_sets, dtype=np.float64) for _ in range(up_to + 1)]
               for _ in variants]

    def tally(index):
        presence, by_rank, by_suit = _counts(residual_ranks[index], residual_suits[index],
                                             ranks, known_presence, known_by_rank, known_by_suit)
        # Scored per surviving subset, but drawn and counted only once.
        for slot, constraints in enumerate(variants):
            keep = np.ones(by_rank.shape[0], dtype=bool)
            for set_id, jokers, expected in constraints:
                keep &= holds(set_id, deck_size, presence, by_rank, by_suit, jokers) == bool(expected)
                if not keep.any():
                    break
            rows = np.nonzero(keep)[0]
            if not rows.size:
                continue
            matched[slot] += int(rows.size)
            for wildcards in range(up_to + 1):
                counted[slot][wildcards] += _holds_all(deck_size, presence[rows], by_rank[rows],
                                                      by_suit[rows], wildcards).sum(axis=0)

    if math.comb(pool, drawn) <= draw_cap:
        if not drawn:
            tally(np.zeros((1, 0), dtype=np.int32))
        else:
            combos = combinations(range(pool), drawn)
            while True:
                flat = np.fromiter((i for combo in islice(combos, batch) for i in combo), dtype=np.int32)
                if not flat.size:
                    break
                tally(flat.reshape(-1, drawn))
        return [(m, c) for m, c in zip(matched, counted)], True

    rng = np.random.default_rng(seed)
    seen = 0
    while matched[0] < n_target and seen < draw_cap:
        rows = min(batch, draw_cap - seen)
        tally(np.argpartition(rng.random((rows, pool)), drawn - 1, axis=1)[:, :drawn])
        seen += rows
    if not matched[0]:
        return None
    return [(m if slot == 0 or m >= min_positives else 0, c)
            for slot, (m, c) in enumerate(zip(matched, counted))], False
