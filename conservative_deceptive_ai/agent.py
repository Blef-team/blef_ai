"""A conservative agent that sometimes claims what it knows it cannot back.

The Bayesian agent samples claims it believes, sharpened, under a prior for what
the table finds plausible. That makes it readable: by the middle of a round the
sets it can support are few, and a claim it cannot support scores near zero, so it
stops making them exactly where a person would start.

This one keeps that policy and sets a second one beside it — claims chosen for the
gap between what the table would credit and what this hand can back — and puts the
two to the same choice that decides between claiming and challenging. Lying is
therefore a move it takes when the board offers one, not a quota it fills: a seat
holding a claim it can nearly prove takes the proof, because the honest arm
outscores the lie rather than being overruled by a share.
"""

from shared.ai import heuristic

LAM_OPP = 0.75     # weight on the conditional for the opponent's LAST bet (C1)
LAM_SECOND = 1.0   # weight on the conditional for the SECOND-last meaningful bet (C4), inside the
                   # 1-LAM_OPP self slice: 1.0 => the slice is fully that conditional, 0 => pure hand-aware.
                   # In 1v1 the second-last meaningful bet is our own; in 3+ player games it's another opponent.
ALPHA = 4.0        # exponent on blended existence in the sampling weights
BETA = 2.0         # exponent on the generic (hand-unaware) plausibility prior
BET_MULT = 1.4     # bet-vs-check appetite (higher -> check less)
CHECK_EXP = 4.0    # exponent sharpening the check-vs-bet choice
BLUFF_MULT = 1.54  # lie-vs-check appetite; a lie is worth the room it leaves (1.1 x the bet's 1.4 before the rename)
BET_FLOOR = 0.5    # generic probability at or above which a claim says too little to be worth making
CATEGORY_FIRST = True  # commit to a set category before a set within it, so size earns nothing on its own
IMPLIED_HONESTLY = True  # a raise the standing claim would guarantee is weighed by our own cards
CREDIT_THE_CLAIM = True  # what the table would credit is read in the light of the standing guess


class ConservativeDeceptiveAgent(heuristic.HeuristicAgent):
    """
        Autonomous AI Agent class to play Blef.
        Conservative agent that conditions on opponents' bets via Bayesian
        set-existence probabilities, and weighs beside them claims chosen for how
        far the table's reading of them runs ahead of its own.
    """
    DIALS = heuristic.Dials(alpha=ALPHA, beta=BETA, bet_mult=BET_MULT, check_exp=CHECK_EXP,
                            lam_opp=LAM_OPP, lam_second=LAM_SECOND,
                            bluff_mult=BLUFF_MULT, bluff_exp=ALPHA, bet_floor_p=BET_FLOOR,
                            category_first=CATEGORY_FIRST, implied_honestly=IMPLIED_HONESTLY,
                            credit_claim=CREDIT_THE_CLAIM, floor_spans_table=True)


determine_action = ConservativeDeceptiveAgent.determine_action
