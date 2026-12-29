"""Tabular Q-learning, trained offline from the logged transitions (Site Support Advisor)."""
import numpy as np
import pandas as pd
 
# ---------- Settings (change here, not in the code below) ----------
N_STATES = 9
ACTIONS = ["No Action", "Patient Outreach", "CRA Visit", "Site Training"]
N_ACTIONS = len(ACTIONS)
ALPHA, GAMMA, EPOCHS = 0.1, 0.9, 200          # learning rate, discount factor, passes
MIN_SAMPLES = 5                               # logged rows needed before an action may be recommended
SEED = 42                                     # fixed, so results are the same on every run
NUMERIC = ["state_id", "action_id", "next_state_id", "reward", "cost_usd"]
 
 
def clean_transitions(df):
    """Make columns numeric (text such as 'nan' becomes a missing value) and drop unusable rows."""
    df = df.copy()
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = ["state_id", "action_id", "next_state_id", "reward"]
    return df.dropna(subset=keep).astype({c: int for c in keep[:3]})
 
 
def train_q(transitions, alpha=ALPHA, gamma=GAMMA, epochs=EPOCHS, seed=SEED):
    """Returns the 9 x 4 Q-table and the average absolute change of the table per pass."""
    s = transitions["state_id"].to_numpy(int)
    a = transitions["action_id"].to_numpy(int)
    r = transitions["reward"].to_numpy(float)
    s_next = transitions["next_state_id"].to_numpy(int)
    q = np.zeros((N_STATES, N_ACTIONS))
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(epochs):
        before = q.copy()
        for i in rng.permutation(len(s)):                                   # shuffle each pass
            q[s[i], a[i]] += alpha * (r[i] + gamma * q[s_next[i]].max() - q[s[i], a[i]])
        changes.append(float(np.abs(q - before).mean()))
    return q, changes
 
 
def sample_counts(transitions):
    """How many logged rows support each (state, action)."""
    counts = np.zeros((N_STATES, N_ACTIONS), dtype=int)
    np.add.at(counts, (transitions["state_id"].to_numpy(int), transitions["action_id"].to_numpy(int)), 1)
    return counts
 
 
def build_policy(q, counts, min_samples=MIN_SAMPLES):
    """Best action per state among those with enough logged rows; else No Action (low confidence)."""
    rows = []
    for s in range(N_STATES):
        ok = np.where(counts[s] >= min_samples)[0]
        if len(ok) == 0:
            rows.append({"state_id": s, "action_id": 0, "confident": False})
        else:
            rows.append({"state_id": s, "action_id": int(ok[np.argmax(q[s, ok])]), "confident": True})
    return pd.DataFrame(rows)
 
 
def recommend(q, counts, state_id):
    """Everything the Action Advisor page needs for one state."""
    row = build_policy(q, counts).set_index("state_id").loc[state_id]
    action = int(row["action_id"])
    return {"action_id": action, "action_name": ACTIONS[action], "confident": bool(row["confident"]),
            "q_values": q[state_id].round(3).tolist(), "logged_rows": counts[state_id].tolist()}
 
 
def evaluate_policies(transitions, policy, seed=SEED):
    """Matched estimate: average logged reward on rows where the logged action equals the policy's choice."""
    rng = np.random.default_rng(seed)
    n = len(transitions)
    learned = policy.set_index("state_id")["action_id"].reindex(transitions["state_id"]).to_numpy()
    choices = {"Always No Action": np.zeros(n, int)}
    for a in range(1, N_ACTIONS):
        choices[f"Always {ACTIONS[a]}"] = np.full(n, a)
    choices["Random"] = rng.integers(0, N_ACTIONS, n)
    choices["Learned policy (Q-learning)"] = learned
    logged = transitions["action_id"].to_numpy()
    rows = []
    for name, chosen in choices.items():
        hit = logged == chosen
        rows.append({"policy": name,
                     "avg_reward": transitions.loc[hit, "reward"].mean() if hit.any() else np.nan,
                     "matched_rows": int(hit.sum())})
    return pd.DataFrame(rows)

def add_recommendation(df, policy):
    """Add the recommended action (and whether the policy is confident) for each row's state_id."""
    action = {int(s): ACTIONS[int(a)] for s, a in zip(policy["state_id"], policy["action_id"])}
    sure = {int(s): bool(c) for s, c in zip(policy["state_id"], policy["confident"])}
    known = df["state_id"].notna()
    out = df.copy()
    out["recommended_action"] = [action[int(s)] if k else None for s, k in zip(out["state_id"], known)]
    out["confident"] = [sure[int(s)] if k else None for s, k in zip(out["state_id"], known)]
    return out