import numpy as np
import pandas as pd
import pytest
 

from src.rl_agent import (build_policy, clean_transitions, evaluate_policies, recommend,
                          sample_counts, train_q, add_recommendation)
 
 
def make_transitions(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"state_id": rng.integers(0, 9, n), "action_id": rng.integers(0, 4, n),
                         "next_state_id": rng.integers(0, 9, n), "reward": rng.normal(0, 1, n).round(2)})
 
 
def test_q_update_matches_the_worked_example():           # S002, 2025-05: state 2, CRA Visit, reward 3.23, next state 8
    df = pd.DataFrame([dict(state_id=2, action_id=2, next_state_id=8, reward=3.23)])
    q, _ = train_q(df, epochs=1)
    assert q[2, 2] == pytest.approx(0.323)
    assert np.count_nonzero(q) == 1
 
 
def test_q_table_shape_and_values_are_finite():           # TC-08
    q, _ = train_q(make_transitions())
    assert q.shape == (9, 4) and np.isfinite(q).all()
 
 
def test_training_converges():
    df = pd.DataFrame([dict(state_id=0, action_id=0, next_state_id=0, reward=1.0)] * 20)
    q, changes = train_q(df)
    assert len(changes) == 200 and changes[-1] < changes[0] and changes[-1] < 1e-6
    assert q[0, 0] == pytest.approx(10.0, rel=1e-3)         # fixed point: 1 / (1 - 0.9)
 
 
def test_training_is_reproducible():
    trans = make_transitions()
    assert np.array_equal(train_q(trans)[0], train_q(trans)[0])
 
 
def test_policy_ignores_actions_with_too_few_rows():
    q, counts = np.zeros((9, 4)), np.zeros((9, 4), dtype=int)
    q[0], counts[0] = [0, 9.0, 4.0, 1.0], [8, 4, 5, 6]      # best Q has only 4 logged rows
    policy = build_policy(q, counts).set_index("state_id")
    assert policy.loc[0, "action_id"] == 2 and bool(policy.loc[0, "confident"])
 
 
def test_policy_without_support_recommends_no_action_with_low_confidence():
    q, counts = np.ones((9, 4)), np.zeros((9, 4), dtype=int)
    counts[1] = [1, 2, 3, 4]
    policy = build_policy(q, counts).set_index("state_id")
    assert policy.loc[1, "action_id"] == 0 and not bool(policy.loc[1, "confident"])
 
 
def test_policy_only_uses_supported_actions():            # TC-08
    trans = make_transitions()
    q, _ = train_q(trans)
    counts = sample_counts(trans)
    for r in build_policy(q, counts).to_dict("records"):
        if r["confident"]:
            assert counts[r["state_id"], r["action_id"]] >= 5
        else:
            assert r["action_id"] == 0
 
 
def test_sample_counts():
    df = pd.DataFrame({"state_id": [0, 0, 2], "action_id": [1, 1, 3]})
    counts = sample_counts(df)
    assert counts[0, 1] == 2 and counts[2, 3] == 1 and counts.sum() == 3
 
 
def test_matched_estimates_for_each_policy():
    trans = pd.DataFrame({"state_id": [0, 0, 1, 1], "action_id": [0, 1, 0, 2], "reward": [1.0, 3.0, 5.0, 7.0]})
    policy = pd.DataFrame({"state_id": range(9), "action_id": [1, 0] + [0] * 7, "confident": True})
    res = evaluate_policies(trans, policy).set_index("policy")
    assert res.loc["Always No Action", ["avg_reward", "matched_rows"]].tolist() == [3.0, 2]
    assert res.loc["Always Patient Outreach", ["avg_reward", "matched_rows"]].tolist() == [3.0, 1]
    assert res.loc["Always CRA Visit", ["avg_reward", "matched_rows"]].tolist() == [7.0, 1]
    assert res.loc["Always Site Training", "matched_rows"] == 0 and np.isnan(res.loc["Always Site Training", "avg_reward"])
    assert res.loc["Learned policy (Q-learning)", ["avg_reward", "matched_rows"]].tolist() == [4.0, 2]
    assert "Random" in res.index
 
 
def test_recommend_returns_action_q_values_and_row_counts():
    q, counts = np.zeros((9, 4)), np.zeros((9, 4), dtype=int)
    q[3], counts[3] = [0.5, 2.0, 1.0, 0.1], [6, 7, 8, 9]
    rec = recommend(q, counts, 3)
    assert rec["action_name"] == "Patient Outreach" and rec["confident"]
    assert rec["q_values"] == [0.5, 2.0, 1.0, 0.1] and rec["logged_rows"] == [6, 7, 8, 9]
 
 
def test_clean_transitions_handles_text_values():
    df = make_transitions().astype(str)
    df.loc[0, "reward"] = "nan"
    out = clean_transitions(df)
    assert len(out) == len(df) - 1 and out["state_id"].dtype.kind == "i"

def test_add_recommendation_maps_states_to_actions():
    policy = pd.DataFrame({"state_id": range(9), "action_id": [1, 0] + [0] * 7,
                           "confident": [True, False] + [True] * 7})
    out = add_recommendation(pd.DataFrame({"state_id": [0.0, 1.0, np.nan]}), policy)
    assert list(out["recommended_action"][:2]) == ["Patient Outreach", "No Action"]