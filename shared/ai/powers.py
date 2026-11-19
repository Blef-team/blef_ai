"""Deciding whether to spend a power, in the currency the rest of the agent uses.

Every final action is an arm, scored as what playing it is worth:

  check   the standing guess does not exist; the baseline, with no multiplier
  bet     the claim we would make is true
  bluff   the room a lie leaves the seat after us
  repeat  the standing guess does exist
  oracle  what the decision made again after the verdict is worth
  skip    a constant: the seat skips its turn

Every other arm has an appetite that multiplies it, and every power attached to
a claim a chance of being attached, so any of them can be turned off with a 0.
Cost enters as one factor: a dealt power is free but finite; a bought option is
divided by how much of the purse it takes.
"""

import random
from typing import NamedTuple

from shared.ai.weights import normalise
from shared.rules import moves, state

JOKER_APPETITE = 3.5       # the chance of loading a joker per unit of existence it adds
REPEAT_MULT = 1.65         # repeat-vs-check appetite (higher -> repeat more)
ORACLE_MULT = 0.9          # oracle-vs-check appetite
ANNULMENT_WORTH = 1.0      # what a verdict of "it does not exist" is worth to the seat that asked
SKIP_MULT = 0.75           # skip-vs-check appetite
THRIFT = 0.9               # how sharply a bought option's price divides it
TRAP_APPETITE = 0.12       # how often a trap-worthy guess actually sets one
TRAP_CAUTION = 3.0         # exponent on claiming under a trap (higher -> claim less)


def spend_factor(table, amount, purse=None, thrift=THRIFT):
    """How much an option is divided by for the amber it spends. 1.0 when it
    spends nothing; higher as the spend eats into the purse. Spending nothing
    has to cost nothing, or a free option would be discounted against a bought one
    for no reason."""
    if not table.economy or amount <= 0:
        return 1.0
    available = table.amber if purse is None else purse
    return 1.0 + thrift * (amount / max(available, amount))


def cost_factor(table, kind, thrift=THRIFT, committed=0):
    """How much one power's option is divided by for what it costs, against a purse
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


def can_load_joker(table, rules, committed=0):
    """Whether a joker is worth weighing at all: a belief about loading one this
    seat cannot buy is work for nothing."""
    return affordable(table, rules, "jokers", committed)


def joker_chance(table, rules, success_at, appetite=JOKER_APPETITE, thrift=THRIFT,
                 room=1.0, credible_left=False, committed=0):
    """The chance of loading a joker, decided before the arm and the claim.

    `success_at(w)` gives the expected existence of the claim we would choose with
    w wildcards, so what a wildcard adds is known before any one claim is.

    `room` is how cornered the seat after us is — 1.0 where nothing plausible is
    left above our claim, 0.0 where they can climb over it freely. What a joker
    buys is a claim that survives being challenged, and a claim nobody has to
    challenge is never worth backing: a jokered guess raises the bar for nobody.

    `credible_left` is whether a claim above the bar is still as credible as this
    seat's own bet floor asks. A seat with one needs no wildcard and loads none,
    which keeps its jokers in step with the claims it is willing to make.
    """
    if appetite <= 0.0 or credible_left or not can_load_joker(table, rules, committed):
        return 0.0
    gain = room * (success_at(1) - success_at(0))
    return min(1.0, max(0.0, appetite * gain / cost_factor(table, "jokers", thrift, committed)))


def facing_trap(table):
    """Whether a claim made now answers for itself at once."""
    return table.standing is not None and table.standing.trapped


class Repeat(NamedTuple):
    survival: float
    spend: int
    jokered: bool            # carries a joker of ours


def repeat_option(table, rules, p_standing, p_jokered, loaded, committed=0):
    """The repeat this turn would make, or None. A repeat inherits the standing
    guess's joker; a loaded joker of ours goes on only where there is none to
    inherit, and only if the purse covers both."""
    if table.standing is None or not affordable(table, rules, "repeats", committed):
        return None
    price = state.price(table, "repeats")
    if (loaded and not table.standing.jokered
            and affordable(table, rules, "jokers", committed + price)):
        return Repeat(p_jokered, price + state.price(table, "jokers"), True)
    return Repeat(p_standing, price, False)


def skip_available(table, rules, committed=0):
    """A skip needs a card to spend, or a price the table will sell one at."""
    if table.economy and "skips" not in table.prices:
        return False
    return affordable(table, rules, "skips", committed)


def arms(table, rules, p_standing, success_of_bet, can_check, repeat, bet_mult,
         repeat_mult=REPEAT_MULT, thrift=THRIFT, caution=TRAP_CAUTION, bet_spend=0,
         bluff_room=0.0, bluff_mult=0.0, oracle_worth=None, oracle_mult=ORACLE_MULT,
         skip_mult=SKIP_MULT, committed=0):
    """Every final action this turn can play, with its prospect: what it is worth,
    times its appetite, divided by what it spends.

    `bluff_room` is what a deliberate lie is worth on this board. Weighed beside
    the other arms, lying is a choice: a seat holding a claim it can nearly prove
    takes the proof, because the value arm outscores the lie. It carries the joker
    the honest claim would, so it pays the bet's spend.

    `oracle_worth` is what asking is worth, or None where asking is no option.

    Every arm is discounted by what playing it costs. An arm scored on its benefit
    alone always beats one scored net of its price, however much dearer it is —
    and two routes to the same claim are then decided by which is cheaper, without
    either being named.
    """
    # Under a trap a claim is judged the instant it is made, so every claiming
    # arm has to clear a far higher bar while challenging is untouched — it is
    # the one move a trap does not police. Raising each arm to a power is the
    # shape that says so: a near-certain claim is barely touched, a speculative
    # one is pushed most of the way down.
    claim = (lambda p: p ** caution) if facing_trap(table) else (lambda p: p)
    purse = table.amber - committed
    out = []
    if can_check:
        out.append(("check", 1.0 - p_standing))
    out.append(("bet", claim(success_of_bet) * bet_mult / spend_factor(table, bet_spend, purse, thrift)))
    if bluff_room > 0.0:
        out.append(("bluff", claim(bluff_room) * bluff_mult / spend_factor(table, bet_spend, purse, thrift)))
    if repeat is not None:
        out.append(("repeat", claim(repeat.survival) * repeat_mult
                    / spend_factor(table, repeat.spend, purse, thrift)))
    if oracle_worth is not None:
        out.append(("oracle", oracle_worth * oracle_mult / cost_factor(table, "oracles", thrift, committed)))
    if skip_mult > 0.0 and skip_available(table, rules, committed):
        out.append(("skip", skip_mult / cost_factor(table, "skips", thrift, committed)))
    return out


def draw(options, exponent, can_check):
    """Which arm to play, sampled from the prospects raised to `exponent`. When
    nothing has any prospect, the move left is a check, or a bet on an opening."""
    weights = [max(0.0, prospect) ** exponent for _, prospect in options]
    if sum(weights) == 0:
        return "check" if can_check else "bet"
    return random.choices([name for name, _ in options], weights=normalise(weights), k=1)[0]


def worth(options, exponent):
    """What a decision is worth by its own reckoning: each arm's prospect weighted
    by how often it would be drawn."""
    weights = [max(0.0, prospect) ** exponent for _, prospect in options]
    total = sum(weights)
    if total == 0.0:
        return 0.0
    return sum(w * prospect for w, (_, prospect) in zip(weights, options)) / total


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


def trap_chance(table, rules, p_generic, room,
                appetite=TRAP_APPETITE, thrift=THRIFT, committed=0):
    """The chance of trapping the claim we are about to make, or None when the
    seat cannot pay for one.

    A trap polices what answers our claim: a raise or a repeat made under it
    loses the round at once unless it holds. It pays when the seat after us has
    no safe way past, and the score is a product because either half failing
    makes the trap worthless:

      p_generic high    they have to not simply challenge us. A claim the table
                        reads as weak draws a challenge, the one answer a trap
                        does not police.
      room              a raise has to die, which needs nothing plausible left
                        above us for them to climb to.

    What a trap leaves the seat after us is above all the challenge, so it goes
    on claims of ours that survive one, never on a lie.
    """
    if not affordable(table, rules, "traps", committed=committed):
        return None
    return appetite * p_generic * room / cost_factor(table, "traps", thrift, committed)


def set_trap(table, rules, p_generic, room,
             appetite=TRAP_APPETITE, thrift=THRIFT, committed=0):
    """Whether to trap the claim we are about to make: `trap_chance`, drawn."""
    chance = trap_chance(table, rules, p_generic, room, appetite, thrift, committed)
    if chance is None:
        return False
    return random.random() < chance


def oracle_move(table):
    return moves.oracle(None if table.economy else table.my_actives["oracles"][0])


def skip_move(table):
    return moves.skip(None if table.economy else table.my_actives["skips"][0])


def repeat_move(table, jokered=False, trap=False):
    if table.economy:
        return moves.repeat(jokered=jokered, trap=trap)
    # A trap is never dealt, so a dealt game's repeat can only ever carry a joker.
    return moves.repeat(card_id=table.my_actives["repeats"][0], jokered=jokered,
                        joker_card_id=table.my_actives["jokers"][0] if jokered else None)


def bet_move(table, set_id, jokered=False, trap=False):
    if table.economy:
        return moves.bet(set_id, jokered=jokered, trap=trap)
    # A trap is never dealt, so a dealt game's bet can only ever carry a joker.
    if not jokered:
        return moves.bet(set_id)
    return moves.bet(set_id, jokered=True, joker_card_id=table.my_actives["jokers"][0])
