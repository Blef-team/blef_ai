# Rules-based Blef agents: tuning experiments and results

This document records experiments on the project's two rules-based agents, with their methods,
results, and conclusions. Results are kept here rather than in code comments, which should describe
mechanism only.

## Agents and methodology

**Agents under study.** Three heuristic agents share a common probability layer, in increasing
sophistication:

- the **conservative agent** (`conservative_ai`), which bets and checks using only its own-hand
  set-existence probabilities;
- the **conservative-crawling agent** (`conservative_crawling_ai`), the conservative agent with a
  generic (hand-unaware) plausibility prior folded into bet selection;
- the **conservative-Bayesian agent** (`conservative_bayesian_ai`), which additionally conditions on
  opponents' bets by estimating P(set *s* exists | an opponent's bet *B* is true) and blending that
  estimate into bet selection.

Section 1 studies the conservative-Bayesian agent; it was named "conservative-crawling" while these
experiments were run, before being renamed to reflect the opponent-conditioning it had grown. Section 2
covers the conservative agent. The revived conservative-crawling agent above has not been separately
evaluated here.

**Reference opponents.** Two trained agents serve as fixed benchmarks: a **CFR** agent
(counterfactual-regret model, checkpoint V3.2x4) and an **NFSP** agent (neural fictitious self-play,
evaluated with its greedy policy, which is stronger than its sampling policy).

**Metric.** Whole-game win-rate. In 1v1 this is the head-to-head win-rate; in 4-player free-for-all
(FFA, two of each type) we report a *type win-share* — the fraction of games won by a given agent type,
where >0.5 means that type is stronger. Seats are rotated across games for fairness. Uncertainty is
given as ±SE or in units of σ.

**Rule sets.** "Standard" = 24-card deck, no jokers. "Pro" = 32-card deck with one joker, four blanks,
and common cards (approximated as a fixed two).

**Eval harnesses.** The scripts behind Sections 1 and 2 were not preserved: `config_eval.py` (Bayesian-agent
configs vs self or CFR, 1v1), `perun_eval.py` (Bayesian agent vs NFSP across standard/pro × 1v1/4p),
`dazhbog_eval.py` (conservative agent vs self/CFR/Bayesian agent), `opening_profile.py` and `cliff_probe.py`
(descriptive opening profiles), and `validate_conditional.py` (probability-layer
validation).

---

## 1. Conservative-Bayesian agent

### 1.1 Opponent-conditional probabilities and constant tuning

The agent's distinctive mechanism is the opponent-bet conditional P(s | B), blended into bet selection
with weight `LAM_OPP`. With the conditional enabled (`LAM_OPP = 0.75`) and the sampling/decision
constants tuned (`alpha = 4`, `beta = 2`, `check_mult = 1.5`, `check_exp = 4`), the agent beat both
reference opponents across all tested settings, improving on the original constants by roughly +13 to
+25 percentage points against NFSP. Reference win-rates for this configuration:

- vs CFR (1v1): ≈ 0.362–0.366 (run-to-run noise ≈ 0.005);
- vs NFSP: standard-1v1 0.388, standard-4p 0.386, pro-1v1 0.527, pro-4p 0.422.

A one-at-a-time sweep of the constants around this configuration (evaluated vs self and CFR, and vs
NFSP where promising) found it close to a local optimum:

| change | result | conclusion |
|---|---|---|
| `alpha` 4.0 → 4.5 | small but consistent gain across self, CFR, and all four NFSP settings | mild improvement; not adopted |
| `alpha` 4.5 / 4.75 / 5.0 ladder | self-play monotonically up (an artifact of decisiveness against a fixed timid opponent); CFR weak and non-monotonic | inconclusive |
| `beta` 2.0 → 2.5 | +1.4σ vs CFR but −4σ vs NFSP pro-1v1 | CFR-overfit; rejected |
| `check_exp` 4 → 3.5 | −2.5σ vs CFR | do not lower |

### 1.2 Second-meaningful-bet conditional

The blend reserves a `1 − LAM_OPP` (= 0.25) "self" slice that originally used only own-hand
probabilities. We tested filling this slice with a second conditional, on the *second-most-recent
meaningful bet* — "meaningful" meaning a bet not immediately followed by the bettor's own teammate (a
teed-up team raise being a weaker standalone signal). By position, this second bet is the agent's own
previous bet in 1v1 and a different opponent's bet in games of three or more players. The blend becomes
0.75·P(s | last opponent bet) + 0.25·P(s | second meaningful bet); its weight is `LAM_SECOND`.

- In 4-player FFA the second bet is a distinct opponent's, and conditioning on it helped: NFSP
  standard-4p type-share rose from 0.386 to 0.425 (+0.039, ≈ 3.5σ); pro-4p was neutral (0.421).
- In 1v1 the second bet is the agent's own previous bet; this was neutral vs CFR (0.368 ≈ baseline) and
  within the neutral band vs NFSP. Conditioning instead on a *different opponent* in 1v1 was worse
  (0.358), which is why the rule keys on bet position rather than identity.

Conclusion: neutral in 1v1, a real gain in standard 4-player FFA. Adopted (`LAM_SECOND = 1.0`).

### 1.3 Opening-shape investigation (negative result)

**Motivation.** Descriptively, the Bayesian agent spreads its opening bet across many sets, whereas both
equilibrium reference agents concentrate on the highest *safe, non-signaling* set, walking a ladder
Ace-high → great straight (mid-game 60–80% for the references vs ≈ 2% for the Bayesian agent) → full
house → flush → straight flush (measured with `opening_profile.py`).

**Method.** We added a "frontier/cliff" term that boosts sets sitting far above the opponent's best
higher set. An initial multiplicative, safety-gated form was neutral against the reference agents
because it rarely changed the chosen bet (a safe high set is usually already the top pick). To actually
reshape the opening we then tried additive forms in several functional shapes — a gap term
`generic − best_higher`; `generic·(½ − bh)`; `(generic − ½)(½ − bh)`; a three-exponent
`generic^p·(τ − bh)^q·gap^r`; and a multiplicative `exp(γ·gapᵖ)`. These reproduced the equilibrium
opening ladder descriptively — one form matched CFR's great-straight onset, and conservative settings
kept the agent's probability of an unsafe opening below CFR's own (CFR's P(unsafe) is 0.65–0.71 at
mid hand totals).

**Result.** Applied to all bet selection, the term *hurt* monotonically with its strength (self-play /
vs-CFR win-rates of 0.237/0.267, 0.379/0.326, 0.485/0.340 for three settings — all below baseline).
Confining it to the opening bet only recovered the loss, identifying the harm as *mid-round
contamination*: the term had reshaped raises and the check-vs-bet decision, not just the opening. The
opening-only variant was at best marginally positive (≈ 0.507 self / 0.371–0.374 vs CFR for the
strongest form, only 1–2σ).

**Conclusion.** Opening shape is not a win-rate lever for this agent; all frontier machinery was removed.
The durable lesson is that the agent's mid-round raise and check-vs-bet logic is sensitive and co-tuned,
so reshaping bet selection globally perturbs it.

### 1.4 Cumulative effect vs the original agent

A head-to-head self-play comparison (24-card, 1v1, n = 4000, ±0.0079 SE) against the original agent
(no conditional; original constants `alpha 3, check_mult 1.2, check_exp 3`) decomposes the total
improvement:

| configuration | win-rate vs original | marginal contribution |
|---|---|---|
| tuned constants, conditional off | 0.660 | constant retuning alone: +16 pts |
| + last-opponent conditional | 0.714 | conditional: +5.4 pts |
| + second-meaningful-bet conditional | 0.720 | second conditional: +0.6 pt (1v1-neutral) |

The current agent beats the original 72.0% head-to-head in 24-card 1v1. The constant retuning is the
largest single contributor, the opponent-conditional adds a clear ≈ 5 points, and the second conditional
is neutral in 1v1 (consistent with its gain being confined to 4-player FFA).

### 1.5 Parameter re-sweep and exploitability consideration

After the changes above, the five tunable constants were re-swept one at a time around the current
configuration (`LAM_OPP 0.75`, `alpha 4`, `beta 2`, `check_mult 1.5`, `check_exp 4`, `LAM_SECOND 1.0`).
Each deviation was tested in 1v1 standard play both against the current configuration (self-play,
n = 4000) and against CFR (n = 4000); the two non-negative candidates were then confirmed against NFSP
across all four standard/pro setups (n = 3000). Significance of a difference is quoted in σ (SE of a
difference ≈ 0.011–0.013).

**vs CFR (1v1).** No deviation beat the current configuration. The best were `alpha 4.5` (exactly
neutral) and `check_mult 1.6` (+0.4σ); every other deviation was neutral-to-worse, and `LAM_OPP 1.0`
was −2.0σ.

**Self-play (vs current, 1v1).** Several deviations beat the current configuration — `alpha 4.5` (+3.0σ),
`check_mult 1.6` (+2.4σ), `check_exp 4.5` (+2.2σ), `LAM_OPP 1.0` (+1.9σ) — but every winner is a *more
aggressive/decisive* setting and every less-aggressive setting lost. This monotonic pattern indicates a
"decisiveness against a fixed opponent" artifact rather than genuine skill; `LAM_OPP 1.0` is the clearest
case, at +1.9σ in self-play but −2.0σ vs CFR.

**NFSP confirmation of the two non-negative candidates** (win-rate in 1v1, type-share in 4p; Δ in σ vs
the current config):

| setup | current | alpha 4.5 | check_mult 1.6 |
|---|---|---|---|
| std 1v1 | 0.385 | 0.389 (+0.3σ) | 0.386 (0σ) |
| std 4p | 0.392 | 0.414 (+1.7σ) | 0.401 (+0.8σ) |
| pro 1v1 | 0.497 | 0.544 (+3.7σ) | 0.504 (+0.5σ) |
| pro 4p | 0.402 | 0.436 (+2.7σ) | 0.408 (+0.5σ) |

`check_mult 1.6` was neutral against both trained opponents; its only positive signal was self-play (the
artifact), so it is not a real improvement. `alpha 4.5` was a genuine mild improvement against NFSP —
significant in three of four setups (up to +3.7σ) and never negative — while remaining neutral vs CFR,
reproducing an earlier finding that had flagged it as a mild but consistent keeper.

**Exploitability caveat and decision.** All three benchmark opponents (self, CFR, NFSP) are *fixed*
strategies and therefore cannot penalize information leakage. Both candidates — checking less
(`check_mult` up) and betting more sharply (`alpha` up) — tighten the correlation between the agent's
actions and its hand, revealing more about its cards over a round. Against an adaptive human who learns
the agent's tells over repeated play, that leakage is itself a cost the fixed-opponent evaluations cannot
measure; notably, `alpha 4.5`'s gain comes precisely from the sharper, more revealing play that would be
exploitable. The current configuration was therefore retained unchanged: `check_mult 1.6` shows no real
gain, and `alpha 4.5`'s small fixed-opponent edge is outweighed by its likely exploitability against the
intended opponents (humans). More generally, parameter changes that improve fixed-opponent win-rate by
making play sharper or less cautious should be treated with suspicion, as the benchmarks price only their
upside.

---

## 2. Conservative agent

### 2.1 Check-aggression constant

The conservative agent is intentionally simpler and weaker than the Bayesian agent. We tested making it
check less by raising its bet-vs-check multiplier `check_mult`:

| check_mult | self vs 1.2 | vs CFR | vs Bayesian agent |
|---|---|---|---|
| 1.2 | 0.498 | 0.288 | 0.274 |
| 1.35 | 0.524 | 0.290 | 0.325 |
| 1.5 | 0.535 | 0.306 | 0.354 |

1.5 was chosen: it is a clean modest gain (1.35 barely moved the result vs CFR), and the agent remains
distinctly weaker than the Bayesian agent (0.354 ≪ 0.5), as intended. Its sampling exponent `ALPHA` (= 3)
and check exponent `CHECK_EXP` (= 3) were also exposed as parameters for symmetry with the Bayesian
agent, without changing their values.
