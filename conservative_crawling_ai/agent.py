from shared.ai import heuristic

BET_MULT = 1.5     # bet-vs-check appetite (higher -> check less)
ALPHA = 3.0        # exponent sharpening the bet-selection weights (higher = more conservative/peaked)
BETA = 2.0         # exponent on the generic (hand-unaware) plausibility prior
CHECK_EXP = 3.0    # exponent sharpening the check-vs-bet choice


class ConservativeCrawlingAgent(heuristic.HeuristicAgent):
    """
        Autonomous AI Agent class to play Blef.
        The conservative agent with a generic (hand-unaware) plausibility prior
        folded into bet selection ("crawling"); no opponent conditioning.
    """
    DIALS = heuristic.Dials(alpha=ALPHA, beta=BETA, bet_mult=BET_MULT, check_exp=CHECK_EXP)


determine_action = ConservativeCrawlingAgent.determine_action
