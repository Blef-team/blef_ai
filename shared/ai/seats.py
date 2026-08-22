"""Where this seat sits among its opponents.

Teammates seated together act as one player: one member drives the run for a
whole round and the rest take no turn. A player with no team, or with opponents
either side, is a run of one.
"""


def opponents_before(game_state, nickname=None):
    """How many opposing runs act before this side is asked again.

    A claim is only as empty as whatever comes back around. Every run between us
    and our side's next turn has to raise above it, so a claim that says nothing
    standing alone can still leave us facing one that says plenty. One at a
    heads-up table, more as the table grows.

    A run takes one turn at its driver, so opponents seated together count once and
    a teammate sitting behind us is not counted at all.
    """
    players = [p for p in game_state["players"] if int(p["n_cards"]) > 0]
    me = nickname or game_state["cp_nickname"]
    index = next(i for i, p in enumerate(players) if p["nickname"] == me)
    total = len(players)
    if total < 2:
        return 1
    team = players[index]["team"]

    def ours(seat):
        return seat["nickname"] == me or (team is not None and seat["team"] == team)

    step = 1
    while step < total and ours(players[(index + step) % total]):
        step += 1
    count, previous = 0, None
    while step < total and not ours(players[(index + step) % total]):
        their_team = players[(index + step) % total]["team"]
        if their_team is None or their_team != previous:
            count += 1
        previous = their_team
        step += 1
    return max(1, count)
