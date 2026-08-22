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


class LostReason:
    CHECK = 0
    TIMER = 1
    LEAVE = 2
    TRAP = 3


class Guess(NamedTuple):
    set_id: int
    jokered: bool
    player: str
    trapped: bool = False


class Table(NamedTuple):
    deck_size: int
    check_action_id: int
    known: Tuple[Tuple[int, int], ...]   # (rank, suit) this seat may count towards a set
    unknown: int                         # opponents' passive cards, ranks unknown
    my_actives: Dict[str, Tuple[int, ...]]  # kind -> ids of unused active cards this seat may spend
    economy: bool
    amber: int
    prices: Dict[str, int]               # kind -> what its next use costs
    standing: Optional[Guess]            # target of a check, an oracle or a repeat
    ladder: Optional[Guess]              # the bar a bet has to clear
    constraints: Tuple[Tuple[int, int, bool], ...]  # (set_id, wildcards, holds) per verdict
    own_claim_under_standing: bool       # a refutation would leave a claim of ours refuted too


def is_jokered(event) -> bool:
    """Whether a joker backs a guess. The flag is authoritative in both modes; the
    card id is a dealt-mode extra, and null when the joker was bought."""
    return bool(event["jokered"])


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
    return Guess(set_id=int(event["set_id"]), jokered=is_jokered(event),
                 player=event["player"], trapped=bool(event["trapped"]))


def standing_guess(history):
    stack = surviving_guesses(history)
    return _as_guess(stack[-1]) if stack else None


def ladder_guess(history):
    """The most recent surviving guess made without a joker. A jokered guess is a
    branch: checkable and repeatable while it stands, but it binds nobody's bet."""
    for event in reversed(surviving_guesses(history)):
        if not is_jokered(event):
            return _as_guess(event)
    return None


def _sprang_a_trap(history, index):
    """Whether the claim at `index` is the one a trap ended the round on."""
    following = history[index + 1:]
    return (bool(following) and following[0]["type"] == EventClass.LOST
            and following[0]["reason"] == LostReason.TRAP)


def verdict_constraints(history):
    """Every verdict this round has produced, as tests the true deal has to pass.

    A verdict speaks about the cards rather than about the guess, so it goes on
    ruling long after the guess it answered has been raised past or annulled: a
    refuted claim stays false if somebody re-claims it, and a verified one keeps
    vouching for whatever it implies.

    Two things produce one. An oracle, which answers either way. And a trap,
    which judges the claim made under it the instant it is made — so a claim
    still sitting in a live round is one the engine has already found to exist.
    Only that half ever reaches a seat still deciding: a claim it did not find
    ends the round on the spot, so nobody plays on with it.
    """
    out = []
    for index, event in enumerate(history):
        kind = event["type"]
        if kind == EventClass.ORACLE:
            target = standing_guess(history[:index])
            if target is None:
                continue
            out.append((int(target.set_id), int(target.jokered), bool(event["exists"])))
        elif kind in (EventClass.BET, EventClass.REPEAT):
            answered = standing_guess(history[:index])
            if answered is None or not answered.trapped:
                continue
            claim = _as_guess(event)
            out.append((int(claim.set_id), int(claim.jokered), not _sprang_a_trap(history, index)))
    return tuple(out)


def _implies(first, second, deck_size):
    """Whether every deal holding guess `first` holds `second`: the same set on no
    fewer wildcards, or the same rank needing no more cards of it."""
    if first.set_id == second.set_id:
        return second.jokered or not first.jokered
    one, other = sets.set_details(first.set_id, deck_size), sets.set_details(second.set_id, deck_size)
    if one["set_type"] not in sets.OF_A_KIND or other["set_type"] not in sets.OF_A_KIND:
        return False
    return (one["detail_1"] == other["detail_1"]
            and sets.OF_A_KIND[other["set_type"]] - second.jokered
            <= sets.OF_A_KIND[one["set_type"]] - first.jokered)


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


def _teams(players):
    return {p["nickname"]: p["team"] for p in players}


def run_members(players, nickname):
    """The nicknames of the teammates adjacent to `nickname` in turn order,
    itself included. Mirrors the engine's run_members: a player with no team,
    or with opponents either side, is a run of one."""
    ring = [p for p in players if int(p["n_cards"]) > 0]
    total = len(ring)
    index = next((i for i, p in enumerate(ring) if p["nickname"] == nickname), None)
    if index is None:
        return {nickname}
    team = ring[index]["team"]
    if team is None:
        return {nickname}
    members = {nickname}
    for direction in (1, -1):
        for step in range(1, total):
            seat = ring[(index + direction * step) % total]
            if seat["team"] != team:
                break
            members.add(seat["nickname"])
    return members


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
    return bool(rules.get("economy", False))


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
    # A run answers through one seat and hands are re-dealt every round, so a
    # power card held by a member who is not driving would simply be destroyed.
    # Whoever drives spends the whole run's, which is what the engine allows.
    run = run_members(players, me)
    pooled = {kind: [] for kind in CardClass.UNUSED_BY_KIND}
    for hand in game_state["hands"]:
        cards = hand["hand"]
        owner = hand["nickname"]
        if owner == me or owner in allies:
            known.extend(passive_cards(cards))
        else:
            unknown += passive_count(cards)
        if owner in run:
            for kind, ids in unused_actives(cards).items():
                pooled[kind].extend(ids)
    my_actives = {kind: tuple(ids) for kind, ids in pooled.items()}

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
        standing=standing_guess(history),
        ladder=ladder_guess(history),
        constraints=verdict_constraints(history),
        own_claim_under_standing=own_claim_under_standing(game_state, me),
    )


def price(table: Table, kind: str) -> int:
    """Amber the next use of a kind costs this seat. Dealt powers cost none."""
    if not table.economy:
        return 0
    return int(table.prices[kind])


def available(table: Table, rules, kind: str, committed: int = 0) -> int:
    """How many more uses of a kind this seat could pay for right now. A turn
    buys each kind at most once, so a bought kind is one use or none.

    `committed` is amber the same turn has already promised elsewhere. A turn's
    purchases are charged as one all-or-nothing sum, so a kind weighed against
    the whole purse can be affordable alone and unaffordable beside the rest of
    its own turn.
    """
    if not kind_enabled(rules, kind):
        return 0
    if not table.economy:
        return len(table.my_actives.get(kind, ()))
    return int(price(table, kind) <= table.amber - committed)
