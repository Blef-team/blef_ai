"""The one turn the heuristic agents play, and the dials that tell them apart.

The turn is a belief in what exists, sharpened into claims to sample, weighed
against checking and repeating, with the powers bought on top. What feeds the
belief and the choice — the table's plausibility prior, the conditionals on
earlier guesses, a lie set beside the honest claim — is a dial.
"""

import random
from typing import NamedTuple

from shared.ai import powers, seats
from shared.ai.weights import NOISE, blend, by_category, deception, elementwise_mul, normalise
from shared.rules import moves, probabilities as probs, sets, state


class Dials(NamedTuple):
    alpha: float              # exponent on blended existence in the sampling weights
    beta: float               # exponent on the generic (hand-unaware) plausibility prior; 0 leaves it out
    check_mult: float         # bet-vs-check aggression (higher -> check less)
    check_exp: float          # exponent sharpening the check-vs-bet choice
    lam_opp: float = 0.0      # weight on the conditional for the opponent's last meaningful guess
    lam_second: float = 0.0   # weight on the conditional for the second-last meaningful guess, inside
                              # the 1-lam_opp self slice: our own in 1v1, another opponent's at 3+
    joker_gain: float = powers.JOKER_GAIN
    repeat_mult: float = powers.REPEAT_MULT
    oracle_gain: float = powers.ORACLE_GAIN
    thrift: float = powers.THRIFT
    trap_appetite: float = powers.TRAP_APPETITE
    bluff_mult: float = 0.0   # brings a lie's worth -- the room it leaves -- onto the scale of a
                              # survival probability; 0 never lies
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


def decide(game_state, d):
    me = game_state["cp_nickname"]
    rules = game_state["rules"]
    table = state.read(game_state, me)
    # A bet has to clear the ladder — the last surviving guess made without a
    # joker — which is not always the guess a check would target.
    bar = table.ladder.set_id if table.ladder else -1
    ranges = sets.tier_ranges(table.deck_size) if d.category_first else ()

    prob_standing_exists = probs.standing_probability(table)

    # What to condition on: the last meaningful opponent guess, and the
    # second-last meaningful guess by anyone — our own in 1v1, another
    # opponent's at a bigger table.
    # A guess names the wildcards backing it, so whose it is makes no
    # difference to the test of whether it is true.
    guesses = meaningful_guesses(game_state, me)
    opponent = next((guess for guess, is_own in guesses if not is_own), None)
    second = guesses[1][0] if len(guesses) > 1 else None

    bet_probs_generic = probs.generic_vector(game_state, above=bar)
    # What the table would credit, having heard the standing guess. Only which
    # claim to name is asked of it: a lie raised on a guess reads as credible to
    # everyone but the seat that made it, and that seat is the one about to check.
    credited = (probs.generic_vector(game_state, above=bar, told=True) if d.credit_claim
                else bet_probs_generic)
    # Below 1, not only what the table already guarantees: a claim it reads as very
    # likely says almost nothing about the hand making it either.
    bet_floor = probs.certain_floor(bet_probs_generic, d.bet_floor_p)

    # A claim that says nothing alone still leaves the seats after us one to raise
    # over: the floor sits a rung lower, or, spanning the table, one rung per
    # opposing seat before our side's next turn.
    before = seats.opponents_before(game_state, me) if d.floor_spans_table else 1
    reach = max(bar, bet_floor - before)

    ceiling = int(powers.can_load_joker(table, rules))
    ladder, (cond_opponent, cond_second, cond_standing) = probs.turn_beliefs(
        table, ceiling,
        (opponent if d.lam_opp > 0 else None, second if d.lam_second > 0 else None, table.standing),
        above=reach)

    def success_under(vector):
        """What the claim we would choose is worth against a given belief."""
        weights = sampling_weights(vector, credited, d.alpha, d.beta, ranges)
        return sum(elementwise_mul(weights, vector))

    # Hand-aware only: whether one more wildcard makes our own claim true does
    # not turn on what an opponent's claim implies.
    loaded = powers.joker_load(table, rules, lambda wildcards: success_under(ladder[wildcards]),
                               d.joker_gain, d.thrift,
                               room=powers.cornering(bet_probs_generic, reach),
                               credible_left=probs.credible_above(bet_probs_generic, bar, d.bet_floor_p))

    bet_probs_betting = ladder[int(loaded)]
    cond_opponent, cond_second, cond_standing = (
        None if c is None else c[int(loaded)] for c in (cond_opponent, cond_second, cond_standing))
    # The self slice holds belief in the second-last meaningful guess.
    blended = blend(blend(bet_probs_betting, cond_second, d.lam_second), cond_opponent, d.lam_opp)
    # A raise the standing guess would guarantee carries no evidence: conditioning
    # on the guess makes it true by assumption, while the check arm prices the same
    # guess as false. Our own cards are what to weigh it by.
    if d.implied_honestly and cond_opponent is not None:
        blended = [own if c >= 1.0 - NOISE else b
                   for b, own, c in zip(blended, bet_probs_betting, cond_opponent)]
    weights = sampling_weights(blended, credited, d.alpha, d.beta, ranges)
    # blended (not self-only) so trusting the guess makes a build-on-it raise
    # look more attractive, not less.
    success_prob_of_bet = sum(elementwise_mul(weights, blended))

    # The table's reading at the wildcard count the claim is made with.
    generic_loaded = (probs.generic_vector(game_state, above=bar, wildcards=int(loaded)) if loaded
                      else bet_probs_generic)

    # The lie is its own policy, struck out at the same floor as the beliefs it is
    # compared with, and empty unless the table credits some claim above what this
    # hand accounts for. It is worth the room it leaves the seat after us: a lie
    # with nothing plausible above it invites the check it was told to avoid.
    # Under a trap a claim is judged the moment it is made, so there is no lie.
    bluffing, bluff_appeal = (), 0.0
    if d.bluff_mult > 0 and not powers.facing_trap(table):
        bluffing = deception(probs.zeroed(generic_loaded, reach), blended, d.bluff_exp, d.beta)
        room = powers.best_above(bet_probs_generic)[1:]
        bluff_appeal = sum(w * r for w, r in zip(bluffing, room)) * d.bluff_mult

    # Both sides of the gain are read at the wildcard count the claim is made with.
    verdict_gain = (0.0 if cond_standing is None
                    else max(0.0, success_under(cond_standing) - success_under(bet_probs_betting)))

    can_check = table.standing is not None
    if can_check and prob_standing_exists == 0:
        return moves.check()

    # Nothing above the bar is worth claiming: inheriting the standing guess beats
    # inventing a worse one, and is weighed against checking it where checking is allowed.
    if not any(weights) and bluff_appeal == 0.0:
        if powers.pick(table, rules, prob_standing_exists, 0.0, can_check,
                       powers.repeat_available(table, rules),
                       d.check_mult, d.check_exp, d.repeat_mult, d.thrift) == "repeat":
            return powers.repeat_move(table)
        return moves.check() if can_check else moves.minimum_raise(table, bar)

    chosen = powers.pick(table, rules, prob_standing_exists, success_prob_of_bet,
                         can_check, powers.repeat_available(table, rules),
                         d.check_mult, d.check_exp, d.repeat_mult, d.thrift,
                         bet_spend=powers.staged_cost(table, jokers=loaded),
                         bluff_appeal=bluff_appeal)
    if chosen == "check":
        return moves.check()

    # The oracle ends nobody's turn, so it is bought before the claim it
    # informs — and only once that claim is settled, because what a verdict is
    # worth is how much it changes it.
    if powers.consult_oracle(table, rules, verdict_gain, d.oracle_gain, d.thrift):
        return powers.oracle_move(table)

    if chosen == "repeat":
        return powers.repeat_move(table)

    naming = bluffing if chosen == "bluff" else weights
    set_id = random.choices(range(len(naming)), weights=naming, k=1)[0]
    # Priced on our own belief, not the blended one, and never on a lie: the answer
    # a lie invites is a check, the one answer a trap cannot police.
    trap = chosen != "bluff" and powers.set_trap(
        table, rules, bet_probs_betting[set_id], generic_loaded[set_id],
        powers.cornering(bet_probs_generic, set_id), d.trap_appetite, d.thrift,
        powers.staged_cost(table, jokers=loaded))
    return powers.bet_move(table, set_id, loaded, trap)


class HeuristicAgent:
    """An agent playing `decide` with its class's `DIALS`; keyword arguments
    override single dials for one call, so evals can pit configs in one process."""
    DIALS = None

    @classmethod
    def determine_action(cls, game_state, **overrides):
        return decide(game_state, cls.DIALS._replace(**overrides))
