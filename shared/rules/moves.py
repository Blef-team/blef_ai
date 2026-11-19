"""Moves in the shape the engine's /play endpoint takes.

A move is the powers staged onto the guess it makes — at most one joker and one
trap — plus one final action. Every final action ends the turn except the
oracle, which publishes a verdict and hands the turn back to the same player.

Dealt powers name the card being spent; bought ones carry no card id, so an
economy game's staged powers are bare entries and one entry means one use.
"""

def _joker(jokered, card_id):
    """`card_id` is the dealt joker being spent, absent when the joker is bought."""
    if not jokered:
        return []
    if card_id is None:
        return [{"kind": "joker_load"}]
    return [{"kind": "joker_load", "card_id": int(card_id)}]


def _trap(set_trap=False):
    """A trap is bought, never dealt, so asking for one is a bare entry."""
    return [{"kind": "trap_set"}] if set_trap else []


def bet(set_id, jokered=False, joker_card_id=None, trap=False):
    return {"sub_actions": _joker(jokered, joker_card_id) + _trap(trap),
            "final_action": {"kind": "bet", "set_id": int(set_id)}}


def check():
    return {"sub_actions": [], "final_action": {"kind": "check"}}


def repeat(card_id=None, jokered=False, joker_card_id=None, trap=False):
    """`card_id` is the repeat card being spent, absent when the repeat is bought
    or free.

    A repeat inherits the standing guess's joker, and the engine refuses one of
    its own on top of an inherited one, and the whole turn goes. So `jokered` may
    be set only when the standing guess is not jokered.
    """
    final = {"kind": "repeat"}
    if card_id is not None:
        final["card_id"] = int(card_id)
    return {"sub_actions": _joker(jokered, joker_card_id) + _trap(trap), "final_action": final}


def skip(card_id=None):
    final = {"kind": "skip"}
    if card_id is not None:
        final["card_id"] = int(card_id)
    return {"sub_actions": [], "final_action": final}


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
