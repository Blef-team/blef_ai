# Rules-based Blef agents: tuning experiments and results

This document records experiments on the project's rules-based agents, with their methods,
results, and conclusions. Results are kept here rather than in code comments, which should describe
mechanism only.

## Agents and methodology

**Agents under study.** Four heuristic agents share a common probability layer, in increasing
sophistication:

- the **conservative agent** (`conservative_ai`), which bets and checks using only its own-hand
  set-existence probabilities;
- the **conservative-crawling agent** (`conservative_crawling_ai`), the conservative agent with a
  generic (hand-unaware) plausibility prior folded into bet selection;
- the **conservative-Bayesian agent** (`conservative_bayesian_ai`), which additionally conditions on
  opponents' bets by estimating P(set *s* exists | an opponent's bet *B* is true) and blending that
  estimate into bet selection;
- the **conservative-deceptive agent** (`conservative_deceptive_ai`), the conservative-Bayesian agent with
  a bet floor that strikes out claims the public cards already make likely, a category step in bet
  selection, and a deliberately untruthful bet policy that competes with checking and honest betting as an
  arm of its own.

Section 1 studies the conservative-Bayesian agent; it was named "conservative-crawling" while these
experiments were run, before being renamed to reflect the opponent-conditioning it had grown. Section 2
covers the conservative agent, and Section 3 the conservative-deceptive agent. The revived
conservative-crawling agent above has not been separately evaluated here.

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
validation). Section 3 uses, in `scratch/` (gitignored), `arena.py` (whole games driven through the game engine's own round logic, with only its
database writes stubbed), `bench.py` and `paired.py` (win-rate runs that record every game and compare
configurations game by game on shared seeds), `morana.py` (serving the CFR agent's strategies
in-process), and `lies.py` and `lastsets.py` (per-game lying profile and bet timing).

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

---

## 3. Conservative-deceptive agent

The conservative-deceptive agent extends the conservative-Bayesian agent of Section 1. Three of its
additions change how it picks an honest bet: a *bet floor* that strikes out claims the public cards
already make likely (`BET_FLOOR`), a category step that scores a set category by the expected claim it
would produce before choosing a set within it (`CATEGORY_FIRST`), and a plausibility prior that has heard
the standing bet (`CREDIT_THE_CLAIM`). Two concern deception: a lying arm that competes with checking and
honest betting (`BLUFF_MULT`), and a rule that prices a raise the standing bet would guarantee by the
agent's own cards rather than by trusting the bettor (`IMPLIED_HONESTLY`). Its `check_mult` is 1.4. A seventh,
used in §3.7, relaxes the floor by one set for each further opposing seat that acts before its next turn,
which does nothing heads-up. All runs below use standard rules; "Bayesian" denotes the Section 1 agent at its adopted configuration.

### 3.1 Harness and validation

The earlier harnesses were not preserved, so a new one plays whole games through the game engine's own
round logic — dealing, turn order, set evaluation and card counts — with only its database writes
stubbed. Each seed is played in both seat orders, and a seed replays move for move, so configurations run
on the same seeds form matched pairs up to their first differing decision (typically a third of the way
into a game). The CFR agent's strategies are served in-process through a thin adapter; the local
strategies are checkpoint V3.2x4, as in Section 1.

Two controls precede every result. With all six of its additions neutralised the deceptive agent played
move for move as the Bayesian agent in these heads-up games, and it scored 0.4995 ± 0.0112 against it (n = 2000). The same neutral
agent scored 0.3630 ± 0.0076 against CFR (n = 4000), reproducing the 0.362–0.366 of §1.1 from a harness
that shares no code with the one that produced it. A rerun a day later reproduced 1294/4000 wins exactly.

### 3.2 Calibration of the probability layer

The check compares against P(standing bet exists | own cards), a quantity every agent in this document
shares. Measured against the actual deal on 1410 turns from test-stack games, it is close to calibrated
for likely bets and far too low for unlikely ones:

| rated | 0.00–0.05 | 0.05–0.15 | 0.15–0.30 | 0.30–0.50 | 0.50–0.70 | 0.70–0.90 | 0.90–1.00 |
|---|---|---|---|---|---|---|---|
| actually present | 0.393 | 0.490 | 0.594 | 0.684 | 0.724 | 0.752 | 0.949 |
| n | 84 | 151 | 239 | 339 | 246 | 117 | 234 |

Across all turns the mean rating was 0.480 against 0.687 present. The gap is the fact that somebody chose
to make the bet, which the rating does not condition on, and it depends on the bettor: bets by humans rated
below 0.30 (mean 0.128) were present 0.592 of the time (n = 191), bets by agents 0.481 (mean 0.163,
n = 283). A seat that checks every bet it rates unlikely is therefore checking near coin flips. The check
arm reads this hand-only rating; the opponent conditional of §1.1 enters bet selection, not the check.

### 3.3 The first configuration against the benchmarks

With the floor at its first setting, `BET_FLOOR = 2/3`, the deceptive agent lost to both reference points:

| opponent | setting | win-rate / type share | n |
|---|---|---|---|
| Bayesian | 1v1 | 0.406 ± 0.0078 | 4000 |
| Bayesian | 4-player FFA, two of each | 0.456 ± 0.0091 | 3000 |
| CFR | 1v1 | 0.3235 ± 0.0074 | 4000 |

Against CFR that is 3.9 points below the neutral control (≈ 3.7σ).

### 3.4 One-at-a-time decomposition

Each addition was restored alone onto the neutral agent (n = 2000 per cell; Δ against the neutral
control, σ from unpaired SEs):

| addition | vs Bayesian | Δ | vs CFR | Δ |
|---|---|---|---|---|
| lying arm (`BLUFF_MULT 1.2`) | 0.4275 | −7.2 pts (4.6σ) | 0.3270 | −3.6 pts (2.8σ) |
| implied raises priced by own cards | 0.4635 | −3.6 pts (2.3σ) | 0.3470 | −1.6 pts (1.2σ) |
| `check_mult 1.4` | 0.4850 | −1.5 pts (0.9σ) | 0.3680 | +0.5 pts (0.4σ) |
| credited prior | 0.5055 | +0.6 pts (0.4σ) | 0.3680 | +0.5 pts (0.4σ) |
| bet floor at 2/3 | 0.5100 | +1.1 pts (0.7σ) | 0.3940 | +3.1 pts (2.3σ) |
| category first | 0.5185 | +1.9 pts (1.2σ) | 0.3875 | +2.5 pts (1.8σ) |

The additions that pick a better honest claim are positive against both opponents and larger against CFR;
the two that handle deception are negative against both and roughly halve against CFR. That fits the
opponents: the Bayesian agent never bluffs, so declining to build on its bets forfeits rounds, whereas CFR
bluffs as part of its equilibrium strategy. The −3.6 that survives for the lying arm against CFR, which
bluffs by construction, is more plausibly a cost of how the agent lies than of whom it lies to; it has no
machinery for following through on a lie.

**Non-additivity.** The six deltas sum to −8.7 pts against the Bayesian agent (measured −9.3) but +1.4
against CFR (measured −3.9). Direct tests point at interactions without establishing them. The 2/3
agent without its lying arm scored 0.3550 against CFR (+3.1 over it, 2.4σ) and 0.4410 against the
Bayesian agent (+3.5, 2.6σ), well short of the one-at-a-time predictions of 0.4130 and 0.4845; the floor
and category step together scored 0.3850 against CFR where their deltas predict 0.4190 (−3.4, ≈ 1.7σ),
consistent with both striking out low categories and doing that job twice. Each of these sums several
±2-point estimates, so they read as ≈ 2σ suggestions, and a confirmation run of the floor alone
(n = 4000) came in at 0.3837, below its discovery sample's 0.3940.

### 3.5 Bet-floor strength

Tightening the floor of the 2/3 agent, paired against CFR on shared seeds (n = 5000 per cell; Δ
against `BET_FLOOR = 2/3` at 0.3258):

| change | win-rate | paired Δ |
|---|---|---|
| `BLUFF_MULT` 1.2 → 1.0 | 0.3328 | +0.7 pts (0.9σ) |
| `BET_FLOOR` 0.60 | 0.3358 | +1.0 pts (1.2σ) |
| `BET_FLOOR` 0.50 | 0.3534 | +2.8 pts (3.0σ) |
| `BET_FLOOR` 0.45 | 0.3638 | +3.8 pts (4.0σ) |
| `BET_FLOOR` 0.40 | 0.3520 | +2.6 pts (2.8σ) |

0.40–0.50 form a plateau (0.45 over 0.50: +1.0, 1.2σ; 0.40 over 0.50: −0.1, 0.2σ). Pairing narrowed the 95%
interval only modestly, to ≈ 1.5–1.8 pts against ≈ 1.85 unpaired.

The gain is not taken as evidence of skill. On standard rules nothing is face up, so the public probability
of a set depends only on the number of cards in play, and within a category it is equal across ranks and
suits: the floor lands on a category's *last* set — Ace-high, great straight, Ace-over-King full house,
spade flush, spade great straight flush — and that set becomes the lowest legal opening. A tighter floor
pushes a weaker agent into higher-variance openings that avoid a drawn-out contest with a stronger
opponent, pulling its win-rate towards 0.5: upwards against CFR, and presumably downwards against weaker
opponents. `BET_FLOOR` is therefore bounded below at 0.5 and chosen by behaviour (§3.6) rather than by
win-rate.

Lowering `BLUFF_MULT` removed lies without recovering their cost proportionately. In games against CFR at
`BET_FLOOR = 2/3` (80 per setting) lies per game fell from 4.0 at 1.2 to 2.5 at 1.0 and 1.1 at 0.8, while the
share of lies that were checked stayed at 19–24% throughout. A tighter floor trims lying by itself. Per game
against CFR at `BET_FLOOR = 0.5` (80 games per setting):

| setting | claims | lies | false claims | false and checked | lies checked |
|---|---|---|---|---|---|
| Bayesian agent | 27.6 | 0.0 | 6.6 (24%) | 3.7 | 0.0 |
| `BLUFF_MULT` 0.0 | 19.5 | 0.0 | 6.2 (32%) | 2.9 | 0.0 |
| 0.8 | 19.1 | 0.7 (3.6%) | 6.0 (31%) | 2.8 | 0.2 |
| 0.9 | 19.2 | 1.1 (5.5%) | 6.2 (32%) | 2.9 | 0.4 |
| 1.0 | 19.3 | 1.5 (7.6%) | 6.5 (33%) | 3.0 | 0.5 |
| 1.1 | 19.9 | 2.0 (10.3%) | 7.2 (36%) | 3.4 | 0.7 |
| 1.2 | 20.2 | 2.8 (13.7%) | 7.7 (38%) | 3.7 | 1.0 |

Adopted `BLUFF_MULT = 1.1`, about two lies a game. A player meets about as many false claims per game as from
the Bayesian agent and catches about as many, but in fewer claims: over a third of the agent's claims are
false against a quarter, and with the lying arm off its claims are still false 32% of the time.

### 3.6 Matching CFR's timing on last sets

**Method.** 1800 heads-up games against CFR (600 per floor at 2/3, 0.60 and 0.50) recorded every bet with
the cards in play and whether it opened the round; CFR's no-policy fallback, which opens on the spade great
straight flush, was excluded (7 bets). A controlled sweep of openings covered every distinct floor in
[0.50, 2/3] — 14 of them, since the floor moves only when a threshold crosses a set's probability —
weighted by how often each card count and split occurred in the recorded games.

**Result.** Share of bets on each last set, opening / raising:

| set | cards | CFR | 2/3 | 0.50 |
|---|---|---|---|---|
| great straight | 9 | 24 / 9 | 0 / 14 | 0 / 16 |
| | 10 | 61 / 21 | 1 / 18 | 26 / 10 |
| | 11 | 77 / 6 | 33 / 5 | 77 / 16 |
| | 12–13 | 69 / 0 | 77 / 9 | 78 / 10 |
| | 14 | 23 / 0 | 73 / 9 | 72 / 9 |
| | 15 | 11 / 0 | 71 / 4 | 0 / 0 |
| | 16–17 | 5 / 0 | 29 / 2 | 0 / 0 |
| Ace-high | 4–5 | 58 / 17 | 12 / 25 | 83 / 30 |
| | 6–8 | 22 / 0 | 71 / 16 | 72 / 16 |
| | 9 | 3 / 0 | 62 / 6 | 65 / 6 |
| spade flush | 18–19 | 16 / 11 | 11 / 9 | 59 / 31 |
| | 20–22 | 4 / 0 | 53 / 11 | 31 / 10 |
| spade great straight flush | 20–22 | 19 / 14 | 1 / 13 | 17 / 11 |

Weighted by card count, the distance to CFR's openings on these sets fell from 0.440 at 2/3 to 0.310 at
0.50 (great straight alone: 0.187 to 0.108), and 0.50 was the closest of the 14 floors on both measures.

**Conclusion.** Adopted `BET_FLOOR = 0.5`. It reproduces CFR's great-straight onset at 11 cards, stops the
agent opening the great straight at 15–17 cards, and matches the spade great straight flush at 20–22; it
overshoots Ace-high at 4–5 cards and the spade flush at 18–19. What no floor in range reaches is a single
pattern: CFR enters each last set about a card earlier than the floor allows (the great straight from 9
cards) and leaves it about a card earlier than the agent does (Ace-high at 6–9, the great straight at 14,
the spade flush at 20–22), and it stops raising onto the great straight at 12–14 cards where the agent
carries on. The floor governs when a last set becomes the opening; nothing in the agent governs when it
stops being one. Where §1.3 reshaped bet scoring to reach CFR's opening ladder, the floor reaches much of it
by masking which bets are legal; its win-rate gain is read as variance (§3.5) rather than as a reversal of
that negative result.

### 3.7 Last sets at a three-player table

**Method.** 2400 three-player free-for-all games against CFR, 600 per cell: `BET_FLOOR` 2/3 and 0.50, each
with two deceptive agents and one CFR seat and with one agent and two CFR seats, on the same seeds. CFR's
three-player strategies were served through the same adapter. Bets were recorded as in §3.6 and tagged by
how many players were still active; the tables use rounds with all three active, excluding CFR's no-policy
opening fallback (61 bets). With two opposing seats acting before its next turn, the agent's floor is
relaxed by one set for the second of them, so its lowest legal opening is the set below the one it opens
heads-up — King-high, the big straight, the heart flush, the heart great straight flush — and both sets are
shown.

**Result.** Share of openings on the set below / on the last set, with all three players active, beside
CFR's heads-up openings from the §3.6 games (whose hands total at most 22 cards, so its last two rows cover
20–22):

| set | cards | CFR heads-up | CFR | 2/3 | 0.50 |
|---|---|---|---|---|---|
| great straight | 9 | 10 / 24 | 48 / 0 | 1 / 1 | 1 / 0 |
| | 10 | 2 / 61 | 96 / 1 | 1 / 0 | 39 / 15 |
| | 11 | 2 / 77 | 0 / 98 | 37 / 18 | 56 / 31 |
| | 12–13 | 5 / 69 | 3 / 40 | 49 / 38 | 51 / 36 |
| | 14 | 10 / 23 | 3 / 4 | 41 / 39 | 43 / 39 |
| | 15 | 10 / 11 | 3 / 3 | 39 / 40 | 0 / 0 |
| | 16–17 | 5 / 5 | 1 / 1 | 18 / 15 | 0 / 0 |
| Ace-high | 3–5 | 17 / 58 | 16 / 58 | 17 / 17 | 40 / 35 |
| | 6–8 | 7 / 22 | 1 / 33 | 46 / 37 | 46 / 36 |
| | 9 | 5 / 3 | 0 / 0 | 34 / 35 | 34 / 37 |
| | 10 | 1 / 3 | 0 / 0 | 31 / 30 | 0 / 0 |
| spade flush | 16–17 | 3 / 4 | 4 / 3 | 1 / 1 | 6 / 5 |
| | 18–19 | 8 / 16 | 2 / 19 | 10 / 6 | 44 / 36 |
| | 20–24 | 4 / 4 | 1 / 1 | 24 / 24 | 15 / 13 |
| spade great straight flush | 20–24 | 8 / 19 | 25 / 1 | 8 / 5 | 21 / 14 |

Weighted by how often each card count occurred, the distance to CFR's openings, taken here from the recorded
games rather than from §3.6's controlled sweep (which put the heads-up figures at 0.440 and 0.310):

| floor | heads-up, last sets | heads-up, with the sets below | three active, last sets | three active, with the sets below |
|---|---|---|---|---|
| 2/3 | 0.384 | 0.391 | 0.251 | 0.511 |
| 0.50 | 0.294 | 0.318 | 0.172 | 0.415 |

Share of games won by the agents' seats (n = 600 per cell). The floors share seeds, but outcomes were
recorded only in aggregate, so σ is unpaired:

| table | 2/3 | 0.50 | by chance | Δ |
|---|---|---|---|---|
| two agents, one CFR | 0.5467 ± 0.0203 | 0.5733 ± 0.0202 | 0.667 | +2.7 pts (0.9σ) |
| one agent, two CFR | 0.1717 ± 0.0154 | 0.1683 ± 0.0153 | 0.333 | −0.3 pts (0.2σ) |

How boldly each opens, as the public probability of the claim opened (lower is bolder): the agent at 0.50
minus CFR, so positive means the agent opens a claim the table finds more likely. σ treats all of a game's
openings in a band as moving together:

| cards | three active | heads-up |
|---|---|---|
| 3–5 | +0.020 (4.6σ) | +0.006 (0.8σ) |
| 6–8 | +0.188 (30σ) | +0.104 (11σ) |
| 9 | +0.323 (39σ) | +0.198 (15σ) |
| 10 | −0.036 (7.9σ) | −0.058 (6.1σ) |
| 11 | −0.013 (2.3σ) | −0.097 (9.3σ) |
| 12–13 | +0.229 (33σ) | −0.047 (5.1σ) |
| 14 | +0.403 (44σ) | +0.137 (9.1σ) |
| 15 | −0.007 (1.4σ) | −0.155 (17σ) |
| 16–17 | −0.041 (9.4σ) | −0.139 (20σ) |
| 18–19 | −0.085 (14σ) | −0.157 (19σ) |
| 20–24 | −0.048 (7.0σ) | −0.041 (4.7σ) |
| weighted by card count | +0.082 ± 0.002 | −0.021 ± 0.003 |

Weighted the same way, an opening by the agent is bolder than one by CFR with probability 0.38 at three seats
and 0.52 heads-up; at 2/3 the mean differences are +0.162 and +0.075 and the probabilities 0.28 and 0.39.

**Conclusion.** The heads-up reading holds at three seats. 0.50 is closer to CFR's openings than 2/3 on
every measure. It enters the straights at 10 cards with CFR (92% of openings, spread over all three
straights, against CFR's 97%) where 2/3 still opens a high card 61% of the time. CFR still leaves each last
set before the agent does: high cards by 9 cards, where the agent opens Ace- or King-high about 70% of the
time at either floor, and straights by 14, where the agent at 0.50 still opens one of the top two 82% of the
time. The agent overshoots the top flushes at 18–19 cards as it did heads-up (80% of openings against CFR's
21%).

What changes is CFR's own ladder. With three players active it opens one set lower on the straights and the
straight flushes — the big straight at 9–10 cards where heads-up it opens the great straight, the heart
great straight flush rather than the spade one at 20–24 — then takes the great straight at 11 cards almost
without exception and leaves it sooner than heads-up. It does not shift on Ace-high or the spade flush. The
floor shifts all four, and the agent then spreads its openings over the two top sets where CFR commits to one
by card count, which is why counting the set below more than doubles the three-player distance (0.172 to
0.415 at 0.50) while barely moving the heads-up one (0.294 to 0.318).

On balance the agent at 0.50 opens more cautiously than CFR at three seats and about as boldly heads-up, but
not evenly. CFR moves into a category before its sets reach even odds — pairs at 6–8 cards, the big straight
at 9, trips at 12–13 and full houses at 14 at three seats — and stays there while they become likely; the agent
moves when the floor does, at even odds, so it is far more cautious just before each of CFR's moves and
somewhat bolder just after them and late in the game. A third seat widens the gap from both sides: the agent's
lowest opening drops a set, and CFR opens more boldly than heads-up at 9 and 12–15 cards. The losing side opens
each round and the agent loses more often, so at a given card count its openings likely come from larger
hands, which would tend to make them bolder; the recordings did not keep the opener's hand, so this is not
controlled.

The floor made no measurable difference to results at three seats. Both compositions favour CFR: a lone CFR
seat won 0.43–0.45 of games against two agents, and a lone agent 0.17 against two CFR seats. `BET_FLOOR`
stays at 0.5.

### 3.8 Two rules from play

Both are measured on what the agent does rather than on how often it wins: the whole-game harness of §3.1
plays without powers, so neither rule's effect on strength has been measured.

**A lie is worth the room it leaves.** The lying arm first valued a lie by how far the table would credit it.
Valued instead by the best claim still available above it, with `BLUFF_MULT` retuned to hold lies at 17%
of bets, lies with no claim left above them fell from 2.5% to 0.2%, and lies on the deck's top set from 1.0% to
0.14%. The geometric mean of credibility and room, measured beside it, let three times as many of those dead
ends through.

**No joker while a credible claim is left.** A jokered opening spends the joker for nothing, since it raises
the bar for nobody. A seat now loads no joker while some claim above the bar is still as credible as its own
bet floor asks: certain for the three simpler agents, 50% public for this one. On openings dealt by the
engine's `start_game` across decks, table sizes and hand sizes, with jokers dealt or bought, the agent's
jokered openings fell from 22.7% to 12.2%, almost all of them one-card deals whose only card is the joker,
and its jokered answers to an opponent's opening from 25.5% to 14.0%.
