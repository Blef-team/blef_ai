"""Moves in the shape the engine's /play endpoint takes.

A move is one staged joker load at most plus one final action. Every final
action ends the turn except the oracle, which publishes a verdict and hands the
turn back to the same player.

Dealt powers name the card being spent; bought ones carry no card id, so an
economy game's joker loads are bare entries and one entry means one joker.
"""

# A guess instance carries at most this many jokers: the engine's rule
# (RuleValues.MAX_JOKERS_PER_GUESS), mirrored because the engine refuses the
# whole turn of a move proposing more.
MAX_JOKERS_PER_GUESS = 1


def _jokers(card_ids, count):
    if card_ids:
        return [{"kind": "joker_load", "card_id": int(i)} for i in card_ids]
    return [{"kind": "joker_load"} for _ in range(count)]


def bet(set_id, joker_card_ids=(), jokers=0):
    return {"sub_actions": _jokers(joker_card_ids, jokers),
            "final_action": {"kind": "bet", "set_id": int(set_id)}}


def check():
    return {"sub_actions": [], "final_action": {"kind": "check"}}


def repeat(card_id=None, joker_card_ids=(), jokers=0):
    """`card_id` is the repeat card being spent, absent when the repeat is bought
    or free."""
    final = {"kind": "repeat"}
    if card_id is not None:
        final["card_id"] = int(card_id)
    return {"sub_actions": _jokers(joker_card_ids, jokers), "final_action": final}


def oracle(card_id=None):
    final = {"kind": "oracle"}
    if card_id is not None:
        final["card_id"] = int(card_id)
    return {"sub_actions": [], "final_action": final}


def last_resort(table):
    """The move left when no bet is worth making: challenge the standing guess, or
    claim the deck's lowest set when a round has to be opened."""
    return check() if table.standing else bet(0)


def minimum_raise(table, bar):
    """The smallest bet that clears the bar, or the fallback above when clearing it
    would run past the deck's highest set."""
    lowest = bar + 1
    if lowest >= table.check_action_id:
        return last_resort(table)
    return bet(lowest)
