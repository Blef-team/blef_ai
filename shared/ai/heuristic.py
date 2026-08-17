"""The one turn the heuristic agents play, and the dials that tell them apart.

The turn is a belief in what exists, sharpened into claims to sample, weighed
against checking and repeating, with the powers bought on top. What feeds the
belief and the choice — the table's plausibility prior and the conditionals
on earlier guesses — is a dial.
"""

import random
from typing import NamedTuple

from shared.ai import powers, seats
from shared.ai.weights import blend, elementwise_mul, normalise
from shared.rules import moves, probabilities as probs, state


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
    oracle_uncertainty: float = powers.ORACLE_UNCERTAINTY
    thrift: float = powers.THRIFT


def sampling_weights(blended, bet_probs_generic, alpha, beta):
    """Blended existence sharpened by alpha, weighted by the generic plausibility prior."""
    n = len(blended)
    if len(bet_probs_generic) != n:
        raise ValueError("Bet probability arrays are not of equal length")
    return normalise([blended[i] ** alpha * bet_probs_generic[i] ** beta for i in range(n)])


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
        out.append((state.Guess(int(event["set_id"]), state.joker_count(event), event["player"]),
                    event["player"] in mine))
    return out


def decide(game_state, d):
    me = game_state["cp_nickname"]
    rules = game_state["rules"]
    table = state.read(game_state, me)
    seat = seats.read(game_state, me)
    # A bet has to clear the ladder — the last surviving guess made without
    # jokers — which is not always the guess a check would target.
    bar = table.ladder.set_id if table.ladder else -1

    prob_standing_exists = probs.standing_probability(table)

    # The oracle ends nobody's turn, so it is decided before anything else and
    # the agent is asked again with the verdict in hand.
    if powers.consult_oracle(table, rules, prob_standing_exists, d.oracle_uncertainty, d.thrift):
        return powers.oracle_move(table)

    # A middle ally otherwise raises by the minimum, which claims something
    # nobody has a reason to believe. Adopting the ally's guess costs nothing
    # and says the same thing they did. Seats that weigh their options reach
    # the repeat through `pick` instead.
    if table.free_repeat and seat.role == seats.MIDDLE:
        return powers.repeat_move(table)
    if seat.role == seats.MIDDLE:
        return moves.minimum_raise(table, bar)

    # What to condition on: the last meaningful opponent guess, and the
    # second-last meaningful guess by anyone — our own in 1v1, another
    # opponent's at a bigger table.
    # A guess names the wildcards backing it, so whose it is makes no
    # difference to the test of whether it is true.
    guesses = meaningful_guesses(game_state, me)
    opponent = next((guess for guess, is_own in guesses if not is_own), None)
    second = guesses[1][0] if len(guesses) > 1 else None

    bet_probs_generic = probs.generic_vector(game_state, above=bar)
    bet_floor = probs.certain_floor(bet_probs_generic)

    if seat.role == seats.FIRST:
        # The first ally looks ahead to the situation the last one will face, and
        # weighs from the last ally's seat: theirs is the hand backing the claim.
        reach = max(bar + seat.block - 1, bet_floor - 1)
        if reach >= table.check_action_id - 1:
            return moves.last_resort(table)
        weighing = state.read(game_state, seat.last_ally)
    else:
        reach = max(bar, bet_floor - 1)
        weighing = table

    ladder, (cond_opponent, cond_second) = probs.turn_beliefs(
        weighing, powers.joker_ceiling(table, rules),
        (opponent if d.lam_opp > 0 else None, second if d.lam_second > 0 else None), above=reach)

    def success_at(jokers):
        """Expected existence of the bet we would choose with `jokers` loaded.
        Hand-aware only: whether one more wildcard makes our own claim true does
        not turn on what an opponent's claim implies."""
        vector = ladder[jokers]
        weights = sampling_weights(vector, bet_probs_generic, d.alpha, d.beta)
        return sum(elementwise_mul(weights, vector))

    loaded = powers.joker_load(table, rules, success_at, d.joker_gain, d.thrift)

    bet_probs_betting = ladder[loaded]
    cond_opponent, cond_second = (
        None if c is None else c[loaded] for c in (cond_opponent, cond_second))
    # The self slice holds belief in the second-last meaningful guess.
    blended = blend(blend(bet_probs_betting, cond_second, d.lam_second), cond_opponent, d.lam_opp)
    weights = sampling_weights(blended, bet_probs_generic, d.alpha, d.beta)
    # blended (not self-only) so trusting the guess makes a build-on-it raise
    # look more attractive, not less.
    success_prob_of_bet = sum(elementwise_mul(weights, blended))

    can_check = seat.role in {seats.ALONE, seats.FIRST} and table.standing is not None
    if can_check and prob_standing_exists == 0:
        return moves.check()

    # Nothing above the bar is worth claiming: inheriting the standing guess beats
    # inventing a worse one, and is weighed against checking it where checking is allowed.
    if not any(weights):
        if powers.pick(table, rules, prob_standing_exists, 0.0, can_check,
                       powers.repeat_available(table, rules),
                       d.check_mult, d.check_exp, d.repeat_mult, d.thrift) == "repeat":
            return powers.repeat_move(table)
        return moves.check() if can_check else moves.minimum_raise(table, bar)

    chosen = powers.pick(table, rules, prob_standing_exists, success_prob_of_bet,
                         can_check, powers.repeat_available(table, rules),
                         d.check_mult, d.check_exp, d.repeat_mult, d.thrift)
    if chosen == "check":
        return moves.check()
    if chosen == "repeat":
        return powers.repeat_move(table)

    if seat.role == seats.FIRST:
        return moves.minimum_raise(table, bar)
    set_id = random.choices(range(len(weights)), weights=weights, k=1)[0]
    return powers.bet_move(table, set_id, loaded)


class HeuristicAgent:
    """An agent playing `decide` with its class's `DIALS`; keyword arguments
    override single dials for one call, so evals can pit configs in one process."""
    DIALS = None

    @classmethod
    def determine_action(cls, game_state, **overrides):
        return decide(game_state, cls.DIALS._replace(**overrides))
