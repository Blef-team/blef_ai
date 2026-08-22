"""Deciding whether to spend a power, in the currency the rest of the agent uses.

Every option is scored as the probability that the move survives a check, so a
power has to argue for itself in the same units as a bet:

  check   the standing guess does not exist
  bet     the claim we would make is true
  repeat  the standing guess does exist — the exact complement of checking
  oracle  worth how much a positive verdict raises the claim about to be made
  trap    the seat after us answers a claim of theirs, and gets it wrong

Cost enters as one factor. A dealt power is free but finite; a bought one is
scaled by how much of the purse it takes, so the same thresholds serve both.
"""

import random

from shared.ai.weights import normalise
from shared.rules import moves, state

JOKER_GAIN = 0.12          # existence a joker must buy before it is worth loading
REPEAT_MULT = 1.2          # repeat-vs-check appetite (higher -> repeat more)
ORACLE_GAIN = 0.05         # existence a positive verdict must add to our claim before it is worth buying
THRIFT = 1.0               # how sharply a bought power's price raises its threshold
TRAP_APPETITE = 0.9        # how often a trap-worthy guess actually sets one
TRAP_CAUTION = 3.0         # exponent on claiming under a trap (higher -> claim less)


def spend_factor(table, amount, purse=None, thrift=THRIFT):
    """How much dearer an option's threshold is for the amber it spends. 1.0 when
    it spends nothing; higher as the spend eats into the purse. Spending nothing
    has to cost nothing, or a free option would be discounted against a bought one
    for no reason."""
    if not table.economy or amount <= 0:
        return 1.0
    available = table.amber if purse is None else purse
    return 1.0 + thrift * (amount / max(available, amount))


def cost_factor(table, kind, thrift=THRIFT, committed=0):
    """How much dearer one power's threshold is for what it costs, against a purse
    the turn may already have promised elsewhere."""
    return spend_factor(table, state.price(table, kind), table.amber - committed, thrift)


def affordable(table, rules, kind, committed=0):
    return state.available(table, rules, kind, committed) > 0


def staged_cost(table, **staged):
    """Amber a turn has already promised to the powers it staged, given as
    kind=whether it is staged. Whatever a turn stages first is spent before
    anything decided after it, so that later decision is the one that has to
    see this."""
    return sum(state.price(table, kind) for kind, on in staged.items() if on)


def consult_oracle(table, rules, verdict_gain, threshold=ORACLE_GAIN, thrift=THRIFT):
    """Whether to buy a verdict on the standing guess.

    Asked only of a turn that has settled on claiming rather than challenging,
    which is what makes the question worth anything. A verdict of "it does not
    exist" annuls the guess and hands the turn to its author — it does not win the
    round, which a check against that same belief would. So a turn that was going
    to challenge gains nothing by asking first, and gives up the win it held.

    What is left to decide is whether a positive verdict moves the claim about to
    be made. Confirming what is already believed buys a number we already had.

    A second verdict on the same guess falls out of the same test rather than
    needing its own: the constraint is already in the beliefs, so asking again adds
    nothing to them.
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
    return verdict_gain > threshold * cost_factor(table, "oracles", thrift)


def can_load_joker(table, rules):
    """Whether a joker is worth weighing at all: a belief about loading one this
    seat cannot buy is work for nothing."""
    return affordable(table, rules, "jokers")


def joker_load(table, rules, success_at, gain=JOKER_GAIN, thrift=THRIFT,
               room=1.0, credible_left=False):
    """Whether to load a joker onto the guess we are about to make.

    `success_at(w)` gives the expected existence of the bet we would choose with
    w wildcards. The joker has to buy more existence than it costs, so a claim
    that was already going to be true is left unbacked.

    `room` is how cornered the seat after us is — 1.0 where nothing plausible is
    left above our claim, 0.0 where they can climb over it freely. What a joker
    buys is a claim that survives being challenged, and a claim nobody has to
    challenge is never worth backing: a round opened against an empty ladder gets
    raised past, not checked, and a jokered guess raises the bar for nobody, so
    the wildcard would buy nothing at all.

    `credible_left` is whether a claim above the bar is still as credible as this
    seat's own bet floor asks. A seat with one needs no wildcard and loads none,
    which keeps its jokers in step with the claims it is willing to make.
    """
    if credible_left or not can_load_joker(table, rules):
        return False
    required = gain * cost_factor(table, "jokers", thrift)
    base = success_at(0)
    return room * (success_at(1) - base) > required


def facing_trap(table):
    """Whether a claim made now answers for itself at once."""
    return table.standing is not None and table.standing.trapped


def pick(table, rules, p_standing, success_of_bet, can_check, can_repeat,
         check_mult, check_exp, repeat_mult=REPEAT_MULT, thrift=THRIFT,
         caution=TRAP_CAUTION, bet_spend=0, bluff_appeal=0.0):
    """Which of check, bet, bluff and repeat to play, sampled from their prospects.

    `bluff_appeal` is what a deliberate lie is worth on this board, already in the
    same units as the rest. Weighed beside the other arms, lying is a choice: a
    seat holding a claim it can nearly prove takes the proof, because the value
    arm outscores the lie. Zero weighs the arm out entirely.

    Every arm is discounted by what playing it costs, `bet_spend` being the amber
    the bet would stage. An arm scored on its benefit alone always beats one scored
    net of its price, however much dearer it is — and two routes to the same claim
    are then decided by which is cheaper, without either being named.
    """
    # Under a trap a claim is judged the instant it is made, so both claiming
    # arms have to clear a far higher bar while challenging is untouched — it is
    # the one move a trap does not police. Raising each arm to a power is the
    # shape that says so: a near-certain claim is barely touched, a speculative
    # one is pushed most of the way down.
    trapped = facing_trap(table)
    claim = (lambda p: p ** caution) if trapped else (lambda p: p)

    arms = []
    if can_check:
        arms.append(("check", 1.0 - p_standing))
    arms.append(("bet", claim(success_of_bet) * check_mult / spend_factor(table, bet_spend, thrift=thrift)))
    if bluff_appeal > 0.0:
        # A lie is a claim: it takes the claiming multiplier the honest arm takes,
        # the same trap suppression, because a trap judges any claim the instant it
        # is made and is fatal to one we already believe is false, and the same
        # spend, since it carries the joker the honest claim would.
        arms.append(("bluff", claim(bluff_appeal) * check_mult
                     / spend_factor(table, bet_spend, thrift=thrift)))
    if can_repeat:
        arms.append(("repeat", claim(p_standing) * repeat_mult / cost_factor(table, "repeats", thrift)))

    weights = [max(0.0, prospect) ** check_exp for _, prospect in arms]
    if sum(weights) == 0:
        return "check" if can_check else "bet"
    return random.choices([name for name, _ in arms], weights=normalise(weights), k=1)[0]


def best_above(generic):
    """The most plausible claim from each rung upwards, in one pass rather than a
    slice per set. Entry `i` covers every set from `i` up, so the way out left above
    a guess is the entry just past it, and the last entry is that there is none."""
    out = [0.0] * (len(generic) + 1)
    for set_id in range(len(generic) - 1, -1, -1):
        out[set_id] = max(generic[set_id], out[set_id + 1])
    return out


def cornering(generic, set_id):
    """How little room the seat after us has to claim something true above ours.

    Read off the public vector rather than our own: what matters is the way out
    they can see, which is the most plausible claim left above ours."""
    return 1.0 - best_above(generic)[set_id + 1]


def set_trap(table, rules, p_own, p_generic, room,
             appetite=TRAP_APPETITE, thrift=THRIFT, committed=0):
    """Whether to trap the guess we are about to make.

    A trap polices the next claim rather than our own, so it pays exactly when
    the seat after us claims something that is not there. Working through what
    they can do settles which three things have to hold, and the score is their
    product because any one failing makes the other two worthless:

      p_generic high    they have to not simply challenge us. A claim the table
                        reads as weak draws a challenge, which is the one answer
                        a trap does not police — and if we were lying, it lands.
      1 - p_own high    a repeat of our own claim has to die too. Repeating is
                        the cheapest answer available to them, and it is safe
                        exactly when our claim is true. So a trap on something we
                        believe is wasted, and this is the term that says so.
      room              a raise has to die as well, which needs nothing plausible
                        left above us for them to climb to.

    Between them they place the trap where it belongs: on a claim we think is
    false while the table reads it as sound. It is also why the trap carries no
    signal about its author's honesty: the play it rewards is a bluff.
    """
    if not affordable(table, rules, "traps", committed=committed):
        return False
    chance = appetite * p_generic * (1.0 - p_own) * room / cost_factor(table, "traps", thrift, committed)
    return random.random() < chance


def repeat_available(table, rules):
    """A repeat needs a guess to copy and the means to pay for one. There is no
    ally to inherit from: a run commits one guess, so no seat ever follows a
    teammate's."""
    if table.standing is None:
        return False
    return affordable(table, rules, "repeats")


def oracle_move(table):
    return moves.oracle(None if table.economy else table.my_actives["oracles"][0])


def repeat_move(table):
    if table.economy:
        return moves.repeat()
    return moves.repeat(card_id=table.my_actives["repeats"][0])


def bet_move(table, set_id, jokered=False, trap=False):
    if table.economy:
        return moves.bet(set_id, jokered=jokered, trap=trap)
    # A trap is never dealt, so a dealt game's bet can only ever carry a joker.
    if not jokered:
        return moves.bet(set_id)
    return moves.bet(set_id, jokered=True, joker_card_id=table.my_actives["jokers"][0])
