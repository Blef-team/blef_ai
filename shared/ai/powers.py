"""Deciding whether to spend a power, in the currency the rest of the agent uses.

Every option is scored as the probability that the move survives a check, so a
power has to argue for itself in the same units as a bet:

  check   the standing guess does not exist
  bet     the claim we would make is true
  repeat  the standing guess does exist — the exact complement of checking
  oracle  worth what the uncertainty is worth, which is most at even odds

Cost enters as one factor. A dealt power is free but finite; a bought one is
scaled by how much of the purse it takes, so the same thresholds serve both.
"""

import random

from shared.ai.weights import normalise
from shared.rules import moves, state

JOKER_GAIN = 0.12          # existence a joker must buy before it is worth loading
JOKER_MAX_LOAD = 2         # jokers considered for one guess
REPEAT_MULT = 1.2          # repeat-vs-check appetite (higher -> repeat more)
ORACLE_UNCERTAINTY = 0.2   # min(p, 1-p) above which a verdict is worth buying
THRIFT = 1.0               # how sharply a bought power's price raises its threshold


def cost_factor(table, kind, thrift=THRIFT):
    """How much dearer a power's threshold is for what it costs. 1.0 when the power
    is a card in hand; higher as its price eats into the purse."""
    if not table.economy:
        return 1.0
    price = state.price(table, kind)
    if price <= 0:
        return 1.0
    return 1.0 + thrift * (price / max(table.amber, price))


def affordable(table, rules, kind, uses=1):
    return state.available(table, rules, kind) >= uses


def consult_oracle(table, rules, p_standing, threshold=ORACLE_UNCERTAINTY, thrift=THRIFT):
    """Whether to buy a verdict on the standing guess.

    Nothing here stops a second verdict on the same guess: a verdict already given
    puts that guess at 1 or 0, leaving no uncertainty for a further one to buy.
    """
    if table.standing is None:
        return False
    if table.own_claim_under_standing:
        # Asking here can only lose the round: a verdict of "it does not exist"
        # refutes our own claim underneath along with the one asked about, and
        # hands the turn to somebody who can then check us for a certain win.
        return False
    if not affordable(table, rules, "oracles"):
        return False
    uncertainty = min(p_standing, 1.0 - p_standing)
    return uncertainty > threshold * cost_factor(table, "oracles", thrift)


def joker_ceiling(table, rules, max_load=JOKER_MAX_LOAD):
    """The most jokers worth weighing: what could be paid for, capped. A belief about
    loading a joker this seat cannot buy is work for nothing."""
    return max(0, min(max_load, state.available(table, rules, "jokers")))


def joker_load(table, rules, success_at, gain=JOKER_GAIN, thrift=THRIFT, max_load=JOKER_MAX_LOAD):
    """How many jokers to load onto the guess we are about to make.

    `success_at(j)` gives the expected existence of the bet we would choose with
    j wildcards. Each joker has to buy more existence than it costs, so a claim
    that was already going to be true is left unbacked.
    """
    ceiling = joker_ceiling(table, rules, max_load)
    if ceiling <= 0:
        return 0
    required = gain * cost_factor(table, "jokers", thrift)
    best, best_value = 0, success_at(0)
    for count in range(1, ceiling + 1):
        value = success_at(count) - count * required
        if value > best_value:
            best, best_value = count, value
    return best


def pick(table, rules, p_standing, success_of_bet, can_check, can_repeat,
         check_mult, check_exp, repeat_mult=REPEAT_MULT, thrift=THRIFT):
    """Which of check, bet and repeat to play, sampled from their prospects."""
    arms = []
    if can_check:
        arms.append(("check", 1.0 - p_standing))
    arms.append(("bet", success_of_bet * check_mult))
    if can_repeat:
        arms.append(("repeat", p_standing * repeat_mult / cost_factor(table, "repeats", thrift)))

    weights = [max(0.0, prospect) ** check_exp for _, prospect in arms]
    if sum(weights) == 0:
        return "check" if can_check else "bet"
    return random.choices([name for name, _ in arms], weights=normalise(weights), k=1)[0]


def repeat_available(table, rules):
    """A repeat needs a guess to copy, and either a teammate's guess to inherit
    for nothing or the means to pay for one."""
    if table.standing is None:
        return False
    return table.free_repeat or affordable(table, rules, "repeats")


def oracle_move(table):
    return moves.oracle(None if table.economy else table.my_actives["oracles"][0])


def repeat_move(table):
    if table.free_repeat or table.economy:
        return moves.repeat()
    return moves.repeat(card_id=table.my_actives["repeats"][0])


def bet_move(table, set_id, jokers=0):
    if not jokers:
        return moves.bet(set_id)
    if table.economy:
        return moves.bet(set_id, jokers=jokers)
    return moves.bet(set_id, joker_card_ids=table.my_actives["jokers"][:jokers])
