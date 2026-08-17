# Blef AI

Artificial intelligence to beat humans at the game of **Blef**.

---

## Agents

The repository includes several agent implementations with different learning and reasoning approaches:

- **[cfr_ai/](cfr_ai)** – Counterfactual Regret Minimization (CFR) agent designed to approximate a Nash equilibrium through iterative self-play.
- **[nfsp_ai/](nfsp_ai)** – Neural Fictitious Self-Play agent (NFSP), combining reinforcement and supervised learning for Nash-style convergence.
- **[conservative_ai/](conservative_ai)** – Rule-based baseline using set probability computations for cautious play.
- **[conservative_crawling_ai/](conservative_crawling_ai)** – The conservative agent with a generic (hand-unaware) plausibility prior folded into bet selection.
- **[conservative_bayesian_ai/](conservative_bayesian_ai)** – The conservative agent extended to condition on opponents' bets via Bayesian set-existence probabilities (the strongest rule-based agent).

The three conservative agents play one shared turn, [`shared/ai/heuristic.py`](shared/ai/heuristic.py), each through dials of its own.

---

## Shared Modules

Common logic is centralized in **[shared/](shared)**, including:
- **[rules/](shared/rules)** – the rules as the engine implements them: the action-id layout per deck, reading a game state, set-existence probabilities, and the shape of a move
- [**ai/**](shared/ai)
- **[utils/](shared/utils)**

## Which agents run

The heuristic agents play the rules in `shared/rules/`, and the engine those rules come from is the only engine they talk to.

The trained agents — CFR and NFSP — and the embedding tooling do not run against it. A checkpoint's action space is fixed when it is trained, so a model cannot be pointed at a deck of a different size, and adapting each line means retraining it in an environment that implements these rules. Their test modules are listed in `tests/conftest.py` while that is outstanding.

`gpt_ai/` is not ported and is kept as it was: it imports modules that no longer exist.

---

## Tools

Utility scripts for development and analysis, mostly for the NFSP line, are under **[tools/](tools)** ([tools/README.md](tools/README.md)). Several, the card-embedding pretraining among them, import modules that no longer exist.

---

## Documentation and Tests

- **[docs/](docs)** – Guides for the NFSP control plane and the embedding systems; some of the modules they name no longer exist.
- **[tests/](tests)**
