"""Where a seat sits relative to its team, which decides who has to raise.

Teammates seated together act in a block: only the last of them faces an opponent's
reply, so the earlier ones raise by the minimum and leave the room to the last.
A player with no team, or with no adjacent teammate, is on their own.
"""

from typing import NamedTuple

ALONE = "alone"
FIRST = "first"
MIDDLE = "middle"
LAST = "last"


class Seat(NamedTuple):
    role: str
    block: int          # allied seats acting in a row, this one included
    last_ally: str      # the seat that will face the reply (this one, if alone)


def read(game_state, nickname=None):
    players = [p for p in game_state["players"] if int(p["n_cards"]) > 0]
    me = nickname or game_state["cp_nickname"]
    index = next(i for i, p in enumerate(players) if p["nickname"] == me)
    team = players[index]["team"]
    if team is None:
        return Seat(ALONE, 1, me)

    ahead = behind = 0
    for step in range(1, len(players)):
        if players[(index + step) % len(players)]["team"] != team:
            break
        ahead += 1
    for step in range(1, len(players)):
        if players[(index - step) % len(players)]["team"] != team:
            break
        behind += 1

    if not ahead and not behind:
        return Seat(ALONE, 1, me)
    if behind:
        return Seat(LAST if not ahead else MIDDLE, 1 + ahead + behind, me)
    return Seat(FIRST, 1 + ahead, players[(index + ahead) % len(players)]["nickname"])
