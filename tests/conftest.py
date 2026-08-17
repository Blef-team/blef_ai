"""Test modules for code that does not run against the rules in `shared/rules/`.

NFSP fixes its action space when it trains, so a checkpoint cannot be pointed at
a deck of a different size; adapting it means retraining it in an environment
implementing these rules. The embedding tooling reads the datasets that training
produces.

An entry here means "not adapted yet", never "not expected to work". Remove one
as each line lands.
"""

collect_ignore = [
    # NFSP: training loop, personalities, checkpoint routing and the obs plumbing.
    "test_nfsp_run_local.py",
    "test_personalities.py",
    "test_personality_train.py",
    "test_production_agent_routing.py",
    "test_public_priors_filter.py",
    "test_sl_gate_and_mask.py",
    "test_trust_history_obs.py",
    "test_opponent_honesty_bias.py",
    "test_mc_commit.py",
    # Evaluation and embedding tooling.
    "test_eval_ladder.py",
    "test_card_embedding_pretraining.py",
    "test_history_embedding_dataset.py",
    "test_history_embedding_pretraining.py",
]
