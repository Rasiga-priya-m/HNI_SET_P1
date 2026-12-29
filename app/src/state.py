"""State of a site (pace bucket x trend bucket). Same rules as the Phase 1 gold_rl_transitions table."""
import pandas as pd
 
from src.regression import months_between
 
# ---------- Settings ----------
PACE_CAP, PACE_BEHIND, PACE_ON_TRACK, TREND_BAND = 3.0, 0.8, 1.0, 0.10
PACE_BUCKETS = ["Behind", "Borderline", "OnTrack"]
TREND_BUCKETS = ["Falling", "Flat", "Rising"]
 
 
def compute_state(row, planned_end_date):
    """Latest Gold row of a site -> state. Returns None while the site has no lag_1 yet."""
    if pd.isna(row["lag_1"]):
        return None
    months_left = max(1, months_between(row["month"], planned_end_date))
    remaining = row["remaining_to_target"]
    if remaining <= 0:
        pace = PACE_CAP
    else:
        pace = min(PACE_CAP, row["rolling_avg_3"] / (remaining / months_left))
    lag = row["lag_1"]
    trend = (row["enrolled"] - lag) / (1 if lag == 0 else lag)
    p = 0 if pace < PACE_BEHIND else 1 if pace < PACE_ON_TRACK else 2
    t = 0 if trend < -TREND_BAND else 1 if trend <= TREND_BAND else 2
    return {"pace_ratio": round(float(pace), 2), "pace_bucket": PACE_BUCKETS[p],
            "trend_pct": round(float(trend), 2), "trend_bucket": TREND_BUCKETS[t],
            "state_id": p * 3 + t}
 
 
def state_name(state_id):
    return f"{PACE_BUCKETS[state_id // 3]} / {TREND_BUCKETS[state_id % 3]}"
 
 
def add_states(df, planned_end_date):
    """Add the state columns to a table of Gold rows."""
    states = pd.DataFrame([compute_state(r, planned_end_date) or {} for r in df.to_dict("records")],
                          index=df.index)
    return df.join(states)