"""Reading a game state: what this seat knows, and what the round's guesses are.

Ranks and suits are taken only from the viewer's own hand, a teammate's, and the
common hand. An opponent's cards contribute their `class` and nothing else — how
many of their cards are passive is public, which is all the count below needs.
"""

from typing import Dict, NamedTuple, Optional, Tuple

from shared.rules import sets


class CardClass:
    HIDDEN_PASSIVE = 0
    HIDDEN_ACTIVE = 1
    OPEN_PASSIVE = 2
    OPEN_UNUSED_JOKER = 3
    OPEN_USED_JOKER = 4
    OPEN_UNUSED_SKIP = 5
    OPEN_USED_SKIP = 6
    OPEN_UNUSED_REPEAT = 7
    OPEN_USED_REPEAT = 8
    OPEN_UNUSED_ORACLE = 9
    OPEN_USED_ORACLE = 10

    PASSIVE = (HIDDEN_PASSIVE, OPEN_PASSIVE)
    UNUSED_BY_KIND = {
        "jokers": OPEN_UNUSED_JOKER,
        "skips": OPEN_UNUSED_SKIP,
        "repeats": OPEN_UNUSED_REPEAT,
        "oracles": OPEN_UNUSED_ORACLE,
    }


class EventClass:
    BET = 0
    CHECK = 1
    LOST = 2
    REPEAT = 3
    ORACLE = 4
    SKIP = 5


class Guess(NamedTuple):
    set_id: int
    jokers: int
    player: str


class Table(NamedTuple):
    deck_size: int
    check_action_id: int
    known: Tuple[Tuple[int, int], ...]   # (rank, suit) this seat may count towards a set
    unknown: int                         # opponents' passive cards, ranks unknown
    my_actives: Dict[str, Tuple[int, ...]]  # kind -> ids of unused active cards held
    economy: bool
    amber: int
    prices: Dict[str, int]               # kind -> what its next use costs
    price_step: int                      # what each use adds to its kind's price
    standing: Optional[Guess]            # target of a check, an oracle or a repeat
    ladder: Optional[Guess]              # the bar a bet has to clear
    free_repeat: bool                    # repeating the standing guess costs nothing
    constraints: Tuple[Tuple[int, int, bool], ...]  # (set_id, jokers, holds) per verdict
    own_claim_under_standing: bool       # a refutation would leave a claim of ours refuted too


def joker_count(event) -> int:
    """Wildcards backing a guess. The count is authoritative in both modes; the
    card ids are a dealt-mode extra, and empty when the jokers were bought."""
    if not event:
        return 0
    if event.get("joker_count") is not None:
        return int(event["joker_count"])
    return len(event.get("joker_card_ids") or [])


def surviving_guesses(history):
    """Guess instances still in play. Bets and repeats push; an oracle verdict of
    'does not exist' annuls the top one and rewinds the turn to its author."""
    stack = []
    for event in history:
        kind = event["type"]
        if kind in (EventClass.BET, EventClass.REPEAT):
            stack.append(event)
        elif kind == EventClass.ORACLE and not event["exists"] and stack:
            stack.pop()
    return stack


def _as_guess(event):
    if event is None:
        return None
    return Guess(set_id=int(event["set_id"]), jokers=joker_count(event), player=event["player"])


def standing_guess(history):
    stack = surviving_guesses(history)
    return _as_guess(stack[-1]) if stack else None


def ladder_guess(history):
    """The most recent surviving guess made without jokers. A jokered guess is a
    branch: checkable and repeatable while it stands, but it binds nobody's bet."""
    for event in reversed(surviving_guesses(history)):
        if not joker_count(event):
            return _as_guess(event)
    return None


def verdict_constraints(history):
    """Every oracle verdict this round, as tests the true deal has to pass.

    A verdict speaks about the cards rather than about the guess, so it goes on
    ruling long after the guess it answered has been raised past or annulled: a
    refuted claim stays false if somebody re-claims it, and a verified one keeps
    vouching for whatever it implies.
    """
    out = []
    for index, event in enumerate(history):
        if event["type"] != EventClass.ORACLE:
            continue
        target = standing_guess(history[:index])
        if target is None:
            continue
        out.append((int(target.set_id), int(target.jokers), bool(event["exists"])))
    return tuple(out)


def _implies(first, second, deck_size):
    """Whether every deal holding guess `first` holds `second`: the same set on no
    fewer wildcards, or the same rank needing no more cards of it."""
    if first.set_id == second.set_id:
        return second.jokers >= first.jokers
    one, other = sets.set_details(first.set_id, deck_size), sets.set_details(second.set_id, deck_size)
    if one["set_type"] not in sets.OF_A_KIND or other["set_type"] not in sets.OF_A_KIND:
        return False
    return (one["detail_1"] == other["detail_1"]
            and sets.OF_A_KIND[other["set_type"]] - second.jokers
            <= sets.OF_A_KIND[one["set_type"]] - first.jokers)


def own_claim_under_standing(game_state, nickname):
    """Whether refuting the standing guess would also refute one of ours.

    The standing guess can be a re-claim of the one beneath it: any guess that holds
    on every deal the one beneath holds on, such as a repeat, or four of a rank on a
    joker over three of it. Refuting it then refutes the one beneath too. If that
    one is ours, a verdict of "it does not exist" annuls the top, leaves our own
    refuted claim standing, and hands the turn to somebody who can now check it for
    a certain win.
    """
    stack = surviving_guesses(game_state["history"])
    if len(stack) < 2:
        return False
    standing, beneath = _as_guess(stack[-1]), _as_guess(stack[-2])
    deck_size = int(game_state["rules"].get("deck_size", sets.DEFAULT_DECK_SIZE))
    if not _implies(beneath, standing, deck_size):
        return False
    teams = _teams(game_state["players"])
    team = teams[nickname]
    return beneath.player == nickname or (team is not None and teams[beneath.player] == team)


def last_turn_ending_event(history):
    """Consulting the oracle ends no turn, so it does not count as something that
    happened between a teammate's guess and the response to it."""
    for event in reversed(history):
        if event["type"] != EventClass.ORACLE:
            return event
    return None


def _teams(players):
    return {p["nickname"]: p["team"] for p in players}


def free_ally_repeat(game_state, nickname):
    """True when the standing guess is a teammate's and nobody has acted since."""
    history = game_state["history"]
    stack = surviving_guesses(history)
    if not stack or stack[-1] is not last_turn_ending_event(history):
        return False
    author = stack[-1]["player"]
    if author == nickname:
        return False
    teams = _teams(game_state["players"])
    team = teams[nickname]
    return team is not None and teams[author] == team


def passive_cards(hand):
    """(rank, suit) of every card whose rank this hand exposes."""
    return tuple((int(c["rank"]), int(c["suit"])) for c in hand
                 if c["class"] == CardClass.OPEN_PASSIVE)


def passive_count(hand):
    """How many of a hand's cards are ordinary cards, revealed or not."""
    return sum(1 for c in hand if c["class"] in CardClass.PASSIVE)


def unused_actives(hand):
    """kind -> ids of the unused active cards in a hand this seat can see."""
    held = {kind: [] for kind in CardClass.UNUSED_BY_KIND}
    for card in hand:
        for kind, cls in CardClass.UNUSED_BY_KIND.items():
            if card["class"] == cls:
                held[kind].append(int(card["id"]))
    return {kind: tuple(ids) for kind, ids in held.items()}


def is_economy(rules):
    return int(rules.get("economy", 0)) == 1


def kind_enabled(rules, kind):
    """The per-kind rule counts cards when powers are dealt and is a flag when
    they are bought."""
    return int(rules.get(kind, 0)) > 0


def read(game_state, nickname=None) -> Table:
    rules = game_state["rules"]
    deck_size = int(rules.get("deck_size", sets.DEFAULT_DECK_SIZE))
    me = nickname or game_state["cp_nickname"]
    players = game_state["players"]
    teams = _teams(players)
    my_team = teams[me]
    allies = {n for n, t in teams.items() if my_team is not None and t == my_team and n != me}

    known = list(passive_cards(game_state["common_hand"]))
    unknown = 0
    my_actives = {kind: () for kind in CardClass.UNUSED_BY_KIND}
    for hand in game_state["hands"]:
        cards = hand["hand"]
        owner = hand["nickname"]
        if owner == me:
            known.extend(passive_cards(cards))
            my_actives = unused_actives(cards)
        elif owner in allies:
            known.extend(passive_cards(cards))
        else:
            unknown += passive_count(cards)

    me_player = next(p for p in players if p["nickname"] == me)
    history = game_state["history"]
    return Table(
        deck_size=deck_size,
        check_action_id=sets.anchors(deck_size).check,
        known=tuple(known),
        unknown=unknown,
        my_actives=my_actives,
        economy=is_economy(rules),
        amber=int(me_player["amber"]),
        prices=dict(game_state["power_prices"]),
        price_step=int(game_state["amber_price_step"]),
        standing=standing_guess(history),
        ladder=ladder_guess(history),
        free_repeat=free_ally_repeat(game_state, me),
        constraints=verdict_constraints(history),
        own_claim_under_standing=own_claim_under_standing(game_state, me),
    )


def price(table: Table, kind: str) -> int:
    """Amber the next use of a kind costs this seat. Dealt powers cost none."""
    if not table.economy:
        return 0
    return int(table.prices[kind])


def turn_cost(table: Table, kind: str, uses: int) -> int:
    """Amber a turn buying `uses` of one kind costs, at the table's current price.
    Each use advances that kind's ladder by a step, so the second is dearer than
    the first."""
    if not table.economy or uses <= 0:
        return 0
    first = int(table.prices[kind])
    return uses * first + table.price_step * (uses * (uses - 1)) // 2


def available(table: Table, rules, kind: str) -> int:
    """How many more uses of a kind this seat could pay for right now."""
    if not kind_enabled(rules, kind):
        return 0
    if not table.economy:
        return len(table.my_actives.get(kind, ()))
    uses = 0
    while turn_cost(table, kind, uses + 1) <= table.amber:
        uses += 1
    return uses
