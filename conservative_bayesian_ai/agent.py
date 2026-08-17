from shared.ai import heuristic

LAM_OPP = 0.75     # weight on the conditional for the opponent's LAST bet (C1)
LAM_SECOND = 1.0   # weight on the conditional for the SECOND-last meaningful bet (C4), inside the
                   # 1-LAM_OPP self slice: 1.0 => the slice is fully that conditional, 0 => pure hand-aware.
                   # In 1v1 the second-last meaningful bet is our own; in 3+ player games it's another opponent.
ALPHA = 4.0        # exponent on blended existence in the sampling weights
BETA = 2.0         # exponent on the generic (hand-unaware) plausibility prior
CHECK_MULT = 1.5   # bet-vs-check aggression (higher -> check less)
CHECK_EXP = 4.0    # exponent sharpening the check-vs-bet choice


class ConservativeBayesianAgent(heuristic.HeuristicAgent):
    """
        Autonomous AI Agent class to play Blef.
        Conservative agent that conditions on opponents' bets via Bayesian
        set-existence probabilities (P(set | opponent bet true)).
    """
    DIALS = heuristic.Dials(alpha=ALPHA, beta=BETA, check_mult=CHECK_MULT, check_exp=CHECK_EXP,
                            lam_opp=LAM_OPP, lam_second=LAM_SECOND)


determine_action = ConservativeBayesianAgent.determine_action
