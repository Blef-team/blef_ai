"""Action-id layout: which set a bet's `set_id` claims, per deck.

Ported from the engine's `get_set_details_from_action_id`; `tests/test_rules_sets.py`
holds the two together. The check anchor is one past the last set.
"""

from functools import lru_cache
from itertools import combinations
from typing import Dict, NamedTuple

DECK_SIZES = (24, 32, 40)
DEFAULT_DECK_SIZE = 24

# The sets made of one rank, by how many cards of it each needs.
OF_A_KIND = {"High card": 1, "Pair": 2, "Three of a kind": 3, "Four of a kind": 4}

_TIER_ORDER_SMALL = (
    "High card", "Pair", "Two pairs", "Straight", "Three of a kind",
    "Full house", "Flush", "Four of a kind", "Straight flush",
)
# Flush outranks a full house on the larger decks, where five of a suit is rarer.
_TIER_ORDER_LARGE = (
    "High card", "Pair", "Two pairs", "Straight", "Three of a kind",
    "Flush", "Full house", "Four of a kind", "Straight flush",
)


def _windows(ranks, size=5):
    return {f"Straight {i + 1}": list(range(i, i + size)) for i in range(ranks - size + 1)}


@lru_cache(maxsize=len(DECK_SIZES))
def _layout(deck_size: int):
    """(ranks, straights, straight flushes, tier order) for a deck."""
    if deck_size == 24:
        straights = {
            "Small straight": list(range(5)),
            "Big straight": list(range(1, 6)),
            "Great straight": list(range(6)),
        }
        return 6, straights, dict(straights), _TIER_ORDER_SMALL
    if deck_size == 32:
        # The great straight and the great straight flush are appended to the end
        # of their tiers, so every id below them keeps its meaning.
        straights = _windows(8)
        straights["Great straight"] = list(range(8))
        flush_straights = {k.replace("Straight", "Straight flush"): v for k, v in _windows(8).items()}
        flush_straights["Great straight flush"] = list(range(8))
        return 8, straights, flush_straights, _TIER_ORDER_LARGE
    if deck_size == 40:
        straights = _windows(10)
        flush_straights = {k.replace("Straight", "Straight flush"): v for k, v in straights.items()}
        return 10, straights, flush_straights, _TIER_ORDER_LARGE
    raise ValueError(f"Unsupported deck size: {deck_size}")


@lru_cache(maxsize=len(DECK_SIZES))
def _tiers(deck_size: int):
    """Each tier as (name, width, first action id), in seniority order."""
    ranks, straights, flush_straights, order = _layout(deck_size)
    widths = {
        "High card": ranks,
        "Pair": ranks,
        "Two pairs": (ranks * (ranks - 1)) // 2,
        "Straight": len(straights),
        "Three of a kind": ranks,
        "Flush": 4,
        "Full house": ranks * (ranks - 1),
        "Four of a kind": ranks,
        "Straight flush": len(flush_straights) * 4,
    }
    tiers, start = [], 0
    for name in order:
        tiers.append((name, widths[name], start))
        start += widths[name]
    return tuple(tiers), start


class Anchors(NamedTuple):
    deck_size: int
    ranks: int
    check: int


@lru_cache(maxsize=len(DECK_SIZES))
def tier_ranges(deck_size: int = DEFAULT_DECK_SIZE):
    """(first action id, one past the last) for each tier, in seniority order."""
    return tuple((start, start + width) for _, width, start in _tiers(deck_size)[0])


@lru_cache(maxsize=len(DECK_SIZES))
def anchors(deck_size: int = DEFAULT_DECK_SIZE) -> Anchors:
    ranks, _, _, _ = _layout(deck_size)
    _, total = _tiers(deck_size)
    return Anchors(deck_size=deck_size, ranks=ranks, check=total)


@lru_cache(maxsize=4096)
def set_details(action_id: int, deck_size: int = DEFAULT_DECK_SIZE) -> Dict[str, object]:
    """Descriptor for one set, or None past the last one.

    `detail_1`/`detail_2` are ranks (or a suit, for a flush); `details` lists the
    ranks of a straight. Ranks are indices from the deck's lowest, suits 0-3.
    """
    action_id = int(action_id)
    ranks, straights, flush_straights, _ = _layout(deck_size)
    for name, width, start in _tiers(deck_size)[0]:
        if action_id >= start + width:
            continue
        offset = action_id - start
        if name in OF_A_KIND:
            return {"set_type": name, "detail_1": offset}
        if name == "Two pairs":
            pairs = list(combinations(reversed(range(ranks)), 2))
            high, low = pairs[len(pairs) - 1 - offset]
            return {"set_type": name, "detail_1": high, "detail_2": low}
        if name == "Straight":
            straight_name, details = list(straights.items())[offset]
            return {"set_type": straight_name, "details": details}
        if name == "Full house":
            over = offset // (ranks - 1)
            under = offset % (ranks - 1)
            if under >= over:
                under += 1
            return {"set_type": name, "detail_1": over, "detail_2": under}
        if name == "Flush":
            return {"set_type": name, "detail_1": offset}
        # Straight flush: suit varies fastest.
        flush_name, details = list(flush_straights.items())[offset // 4]
        return {"set_type": "Straight flush", "detail_1": offset % 4, "details": details}
    return None
