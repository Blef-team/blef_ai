"""The one turn the heuristic agents play, and the dials that tell them apart.

The turn is a belief in what exists, sharpened into claims to sample. Jokers are
settled first, the bet's and the repeat's each on what a wildcard would add to
it; then every final action is weighed as an arm; then a claim is named, and a
trap attached to it. What feeds the
belief and the choice — the table's plausibility prior, the conditionals on
earlier guesses, a lie set beside the honest claim — is a dial.
"""

import random
from typing import NamedTuple, Optional

from shared.ai import powers, seats
from shared.ai.weights import NOISE, blend, by_category, deception, elementwise_mul, normalise
from shared.rules import moves, probabilities as probs, sets, state


class Dials(NamedTuple):
    alpha: float              # exponent on blended existence in the sampling weights
    beta: float               # exponent on the generic (hand-unaware) plausibility prior; 0 leaves it out
    bet_mult: float           # bet-vs-check appetite (higher -> check less)
    check_exp: float          # exponent sharpening the choice between arms
    lam_opp: float = 0.0      # weight on the conditional for the opponent's last meaningful guess
    lam_second: float = 0.0   # weight on the conditional for the second-last meaningful guess, inside
                              # the 1-lam_opp self slice: our own in 1v1, another opponent's at 3+
    joker_appetite: float = powers.JOKER_APPETITE
    repeat_mult: float = powers.REPEAT_MULT
    oracle_mult: float = powers.ORACLE_MULT
    annulment_worth: float = powers.ANNULMENT_WORTH
    skip_mult: float = powers.SKIP_MULT
    thrift: float = powers.THRIFT
    trap_appetite: float = powers.TRAP_APPETITE
    bluff_mult: float = 0.0   # lie-vs-check appetite; a lie is worth the room it leaves; 0 never lies
    bluff_exp: float = 0.0    # exponent on the credibility gap
    bet_floor_p: float = 1.0  # generic probability at or above which a claim says too little to make
    category_first: bool = False     # commit to a set category before a set within it
    implied_honestly: bool = False   # a raise the standing claim would guarantee is weighed by our own cards
    credit_claim: bool = False       # what the table would credit is read in the light of the standing guess
    floor_spans_table: bool = False  # the floor counts every opposing seat before our next turn, not one


def sampling_weights(blended, bet_probs_generic, alpha, beta, ranges=()):
    """Blended existence sharpened by alpha, weighted by the generic plausibility prior.

    With ranges, a category is scored by the same two terms a single set is, so
    committing to a category is the same question asked of the claim it would produce.
    """
    n = len(blended)
    if len(bet_probs_generic) != n:
        raise ValueError("Bet probability arrays are not of equal length")
    weights = normalise([blended[i] ** alpha * bet_probs_generic[i] ** beta for i in range(n)])
    if not ranges:
        return weights
    return by_category(weights, ranges, ((blended, alpha), (bet_probs_generic, beta)))


def meaningful_guesses(game_state, nickname):
    """The round's guesses worth conditioning on, most recent first.

    A guess is meaningful unless its author's own teammate answered it, which makes
    it a raise teed up within one side rather than a claim anybody stood behind.
    Only surviving guesses count: an annulled one was withdrawn from the table.
    """
    teams = {p["nickname"]: p["team"] for p in game_state["players"]}
    my_team = teams[nickname]
    mine = {n for n, t in teams.items() if my_team is not None and t == my_team} or {nickname}

    history = game_state["history"]
    surviving = state.surviving_guesses(history)
    positions = {id(event): index for index, event in enumerate(history)}
    out = []
    for event in reversed(surviving):
        follower = history[positions[id(event)] + 1] if positions[id(event)] + 1 < len(history) else None
        if follower is not None:
            author_team, follower_team = teams[event["player"]], teams[follower["player"]]
            if author_team is not None and author_team == follower_team:
                continue
        out.append((state.Guess(int(event["set_id"]), state.is_jokered(event), event["player"]),
                    event["player"] in mine))
    return out


class View(NamedTuple):
    """What one turn weighs, read once: this seat's beliefs and the table's."""
    game_state: dict
    table: state.Table
    rules: dict
    bar: int                 # the ladder: a bet has to clear it
    reach: int               # where the sets worth claiming start
    ranges: tuple
    generic: list            # the public reading, struck at the bar
    credited: list           # what the table would credit, for naming a claim
    ladder: list             # own beliefs per wildcard count, struck at reach
    conds: tuple             # per wildcard count: on the opponent's guess, the second-last, the standing one
    p_standing: float
    p_jokered: Optional[float]   # the standing guess with a wildcard of ours, where it has none
    joker_room: float
    credible_left: bool
    opponent_is_standing: bool
    committed: int = 0       # amber already promised: the oracle, in the decision made after its verdict
    verified: bool = False   # the decision made after a verdict of "it exists"


def read_view(game_state, d):
    me = game_state["cp_nickname"]
    rules = game_state["rules"]
    table = state.read(game_state, me)
    # A bet has to clear the ladder — the last surviving guess made without a
    # joker — which is not always the guess a check would target.
    bar = table.ladder.set_id if table.ladder else -1
    ranges = sets.tier_ranges(table.deck_size) if d.category_first else ()
    ceiling = int(powers.can_load_joker(table, rules))

    p_jokered = None
    if table.standing is not None and not table.standing.jokered and ceiling:
        # One draw answers both: the guess as made, and with a wildcard of ours.
        rungs = probs.turn_beliefs(table, 1)[0]
        p_standing, p_jokered = rungs[0][table.standing.set_id], rungs[1][table.standing.set_id]
    else:
        p_standing = probs.standing_probability(table)

    # What to condition on: the last meaningful opponent guess, and the
    # second-last meaningful guess by anyone — our own in 1v1, another
    # opponent's at a bigger table.
    guesses = meaningful_guesses(game_state, me)
    opponent = next((guess for guess, is_own in guesses if not is_own), None)
    second = guesses[1][0] if len(guesses) > 1 else None

    generic = probs.generic_vector(game_state, above=bar)
    # What the table would credit, having heard the standing guess. Only which
    # claim to name is asked of it: a lie raised on a guess reads as credible to
    # everyone but the seat that made it, and that seat is the one about to check.
    credited = probs.generic_vector(game_state, above=bar, told=True) if d.credit_claim else generic
    # Below 1, not only what the table already guarantees: a claim it reads as very
    # likely says almost nothing about the hand making it either.
    bet_floor = probs.certain_floor(generic, d.bet_floor_p)
    # A claim that says nothing alone still leaves the seats after us one to raise
    # over: the floor sits a rung lower, or, spanning the table, one rung per
    # opposing seat before our side's next turn.
    before = seats.opponents_before(game_state, me) if d.floor_spans_table else 1
    reach = max(bar, bet_floor - before)

    ladder, conds = probs.turn_beliefs(
        table, ceiling,
        (opponent if d.lam_opp > 0 else None, second if d.lam_second > 0 else None, table.standing),
        above=reach)
    standing = table.standing
    return View(
        game_state=game_state, table=table, rules=rules, bar=bar, reach=reach, ranges=ranges,
        generic=generic, credited=credited, ladder=ladder, conds=tuple(conds),
        p_standing=p_standing, p_jokered=p_jokered,
        joker_room=powers.cornering(generic, reach),
        credible_left=probs.credible_above(generic, bar, d.bet_floor_p),
        opponent_is_standing=(opponent is not None and standing is not None
                              and (opponent.set_id, opponent.jokered, opponent.player)
                              == (standing.set_id, standing.jokered, standing.player)))


def success_under(v, d, vector):
    """What the claim we would choose is worth against a given belief."""
    weights = sampling_weights(vector, v.credited, d.alpha, d.beta, v.ranges)
    return sum(elementwise_mul(weights, vector))


def joker_chance(v, d):
    """Hand-aware only: whether one more wildcard makes our own claim true does
    not turn on what an opponent's claim implies."""
    return powers.joker_chance(v.table, v.rules, lambda wildcards: success_under(v, d, v.ladder[wildcards]),
                               d.joker_appetite, d.thrift, v.joker_room, v.credible_left, v.committed)


def repeat_joker_chance(v, d):
    """The same question asked of the standing guess, which is what a repeat claims:
    a guess known to hold has nothing for a wildcard to add."""
    if v.p_jokered is None or not powers.affordable(v.table, v.rules, "repeats", v.committed):
        return 0.0
    return powers.joker_chance(v.table, v.rules, lambda wildcards: (v.p_standing, v.p_jokered)[wildcards],
                               d.joker_appetite, d.thrift, v.joker_room, v.credible_left,
                               v.committed + state.price(v.table, "repeats"))


def drawn(chance):
    return chance >= 1.0 or (chance > 0.0 and random.random() < chance)


class Branch(NamedTuple):
    """The turn once the bet's joker is decided."""
    loaded: bool
    own: list
    weights: list
    success: float
    generic_loaded: list
    bluffing: tuple
    bluff_room: float        # the room the lie this hand would tell leaves; 0 is no lie


def branch(v, d, loaded):
    wildcards = int(loaded)
    own = v.ladder[wildcards]
    cond_opponent, cond_second, _ = (None if c is None else c[wildcards] for c in v.conds)
    # The self slice holds belief in the second-last meaningful guess.
    blended = blend(blend(own, cond_second, d.lam_second), cond_opponent, d.lam_opp)
    # A raise the standing guess would guarantee carries no evidence: conditioning
    # on the guess makes it true by assumption, while the check arm prices the same
    # guess as false. Our own cards are what to weigh it by.
    if d.implied_honestly and cond_opponent is not None:
        blended = [o if c >= 1.0 - NOISE else b for b, o, c in zip(blended, own, cond_opponent)]
    weights = sampling_weights(blended, v.credited, d.alpha, d.beta, v.ranges)
    # blended (not self-only) so trusting the guess makes a build-on-it raise
    # look more attractive, not less.
    success = sum(elementwise_mul(weights, blended))
    # The table's reading at the wildcard count the claim is made with.
    generic_loaded = (probs.generic_vector(v.game_state, above=v.bar, wildcards=wildcards) if loaded
                      else v.generic)
    # The lie is its own policy, struck out at the same floor as the beliefs it is
    # compared with, and empty unless the table credits some claim above what this
    # hand accounts for. It is worth the room it leaves the seat after us: a lie
    # with nothing plausible above it invites the check it was told to avoid.
    # Under a trap a claim is judged the moment it is made, so there is no lie.
    bluffing, bluff_room = (), 0.0
    if d.bluff_mult > 0 and not powers.facing_trap(v.table):
        bluffing = deception(probs.zeroed(generic_loaded, v.reach), blended, d.bluff_exp, d.beta)
        room = powers.best_above(v.generic)[1:]
        bluff_room = sum(w * r for w, r in zip(bluffing, room))
    return Branch(loaded, own, weights, success, generic_loaded, bluffing, bluff_room)


def oracle_worth(v, d):
    """What asking about the standing guess is worth, or None where asking is no
    option: each verdict's chance times what is left after it.

    After "it exists" the whole decision is made again with the guess certain and
    the oracle paid for, a repeat among its lines. "It does not exist" annuls the
    guess and hands the turn to its author, which is worth `annulment_worth`.
    A verdict on a guess this seat already knows the truth of adds nothing. Asked
    about a guess that re-claims one of our own, a "no" refutes ours too and hands
    the turn to somebody who can check it for a certain win.
    """
    table = v.table
    if v.verified or d.oracle_mult <= 0.0 or table.standing is None:
        return None
    if table.own_claim_under_standing or not 0.0 < v.p_standing < 1.0:
        return None
    if not powers.affordable(table, v.rules, "oracles", v.committed):
        return None
    return v.p_standing * verified_worth(v, d) + (1.0 - v.p_standing) * d.annulment_worth


def verified_worth(v, d):
    """What the decision made after a verdict of "it exists" is worth. Its beliefs
    are the conditional on the standing guess this turn already drew; the table's
    reading is left as it was heard."""
    cond_opponent, cond_second, cond_standing = v.conds
    if cond_standing is None:
        # No deal drawn supports the guess: a "yes" is as good as impossible.
        return 0.0
    after = v._replace(
        ladder=cond_standing,
        conds=(cond_standing if v.opponent_is_standing else cond_opponent, cond_second, cond_standing),
        p_standing=1.0,
        p_jokered=None if v.p_jokered is None else 1.0,
        committed=v.committed + state.price(v.table, "oracles"),
        verified=True)
    chance = joker_chance(after, d)
    total = 0.0
    for loaded, share in ((False, 1.0 - chance), (True, chance)):
        if share > 0.0:
            total += share * powers.worth(arms(after, d, branch(after, d, loaded), False), d.check_exp)
    return total


def arms(v, d, b, repeat_loaded):
    """Every final action this turn can play, with its prospect."""
    table = v.table
    return powers.arms(
        table, v.rules, v.p_standing, b.success, table.standing is not None,
        powers.repeat_option(table, v.rules, v.p_standing, v.p_jokered, repeat_loaded, v.committed),
        d.bet_mult, d.repeat_mult, d.thrift, bet_spend=powers.staged_cost(table, jokers=b.loaded),
        bluff_room=b.bluff_room, bluff_mult=d.bluff_mult, oracle_worth=oracle_worth(v, d),
        oracle_mult=d.oracle_mult, skip_mult=d.skip_mult, committed=v.committed)


def decide(game_state, d):
    v = read_view(game_state, d)
    table, rules = v.table, v.rules
    can_check = table.standing is not None
    if can_check and v.p_standing == 0:
        return moves.check()

    loaded, repeat_loaded = drawn(joker_chance(v, d)), drawn(repeat_joker_chance(v, d))
    b = branch(v, d, loaded)
    chosen = powers.draw(arms(v, d, b, repeat_loaded), d.check_exp, can_check)
    if chosen == "check":
        return moves.check()
    if chosen == "oracle":
        return powers.oracle_move(table)
    if chosen == "skip":
        return powers.skip_move(table)
    if chosen == "repeat":
        repeat = powers.repeat_option(table, rules, v.p_standing, v.p_jokered, repeat_loaded)
        # Priced like a bet's trap, on the standing set at the wildcards the repeat
        # carries, read off the unstruck public vector since that set sits at the bar.
        standing = table.standing
        generic = probs.generic_vector(game_state, wildcards=int(standing.jokered or repeat.jokered))
        trap = powers.set_trap(table, rules, generic[standing.set_id],
                               powers.cornering(v.generic, standing.set_id), d.trap_appetite, d.thrift,
                               repeat.spend)
        return powers.repeat_move(table, repeat.jokered, trap)
    if not any(b.weights) and b.bluff_room == 0.0:
        # Nothing above the bar is worth claiming and the round has to be opened.
        return moves.minimum_raise(table, v.bar)

    naming = b.bluffing if chosen == "bluff" else b.weights
    set_id = random.choices(range(len(naming)), weights=naming, k=1)[0]
    # Never on a lie: a trap invites a check, and a check is what a lie loses to.
    trap = chosen != "bluff" and powers.set_trap(
        table, rules, b.generic_loaded[set_id],
        powers.cornering(v.generic, set_id), d.trap_appetite, d.thrift,
        powers.staged_cost(table, jokers=loaded))
    return powers.bet_move(table, set_id, loaded, trap)


class HeuristicAgent:
    """An agent playing `decide` with its class's `DIALS`; keyword arguments
    override single dials for one call, so evals can pit configs in one process."""
    DIALS = None

    @classmethod
    def determine_action(cls, game_state, **overrides):
        return decide(game_state, cls.DIALS._replace(**overrides))
