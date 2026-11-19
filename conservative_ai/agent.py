from shared.ai import heuristic

BET_MULT = 1.5     # bet-vs-check appetite (higher -> check less)
ALPHA = 3.0        # exponent sharpening the bet-selection weights (higher = more conservative/peaked)
CHECK_EXP = 3.0    # exponent sharpening the check-vs-bet choice


class ConservativeAgent(heuristic.HeuristicAgent):
    """
        Autonomous AI Agent class to play Blef.
        A simple, conservative agent: it peaks on the claims its own cards make
        most plausible, with no prior and no conditioning on anybody's guess.
    """
    DIALS = heuristic.Dials(alpha=ALPHA, beta=0.0, bet_mult=BET_MULT, check_exp=CHECK_EXP)


determine_action = ConservativeAgent.determine_action
