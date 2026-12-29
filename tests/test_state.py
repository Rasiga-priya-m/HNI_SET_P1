from pathlib import Path
 
import pandas as pd
import pytest
 
from src.state import add_states, compute_state, state_name
 
END = "2026-10-31"
KNOWN = Path(__file__).parent / "fixtures" / "known_states.csv"
 
 
def row(**change):
    return {**dict(month="2025-04", enrolled=4, lag_1=2, rolling_avg_3=3.0, remaining_to_target=52), **change}
 
 
def test_worked_example_ontrack_rising():                    # months_left 18, pace 3.00 / (52/18) = 1.04
    s = compute_state(row(), END)
    assert (s["state_id"], s["pace_bucket"], s["trend_bucket"]) == (8, "OnTrack", "Rising")
    assert s["pace_ratio"] == 1.04 and s["trend_pct"] == 1.0
 
 
def test_behind_and_flat():
    s = compute_state(row(enrolled=1, lag_1=1, rolling_avg_3=1.0, remaining_to_target=496), END)
    assert (s["state_id"], s["pace_bucket"], s["trend_bucket"]) == (1, "Behind", "Flat")
 
 
def test_target_already_met_gets_the_pace_cap():
    s = compute_state(row(remaining_to_target=0), END)
    assert s["pace_ratio"] == 3.0 and s["pace_bucket"] == "OnTrack"
 
 
def test_zero_lag_uses_one_as_divisor():
    assert compute_state(row(enrolled=3, lag_1=0), END)["trend_pct"] == 3.0
 
 
def test_months_left_is_at_least_one():
    s = compute_state(row(month="2026-12", rolling_avg_3=10.0, remaining_to_target=10), END)
    assert s["pace_ratio"] == 1.0
 
 
def test_no_state_without_lag_1():
    assert compute_state(row(lag_1=float("nan")), END) is None
 
 
@pytest.mark.parametrize("rolling, bucket", [(2.0, "Borderline"), (2.5, "OnTrack"), (1.9, "Behind")])
def test_pace_bucket_boundaries(rolling, bucket):             # 0.8 and 1.0 belong to the upper bucket
    s = compute_state(row(month="2026-02", rolling_avg_3=rolling, remaining_to_target=25), "2026-12-31")
    assert s["pace_bucket"] == bucket
 
 
@pytest.mark.parametrize("enrolled, bucket", [(11, "Flat"), (9, "Flat"), (12, "Rising"), (8, "Falling")])
def test_trend_bucket_boundaries(enrolled, bucket):           # exactly +-0.10 is Flat
    assert compute_state(row(enrolled=enrolled, lag_1=10), END)["trend_bucket"] == bucket
 
 
def test_state_names():
    assert state_name(0) == "Behind / Falling" and state_name(8) == "OnTrack / Rising"
 
 
def test_add_states_keeps_rows_and_adds_columns():
    df = pd.DataFrame([row(), row(lag_1=float("nan"))])
    out = add_states(df, END)
    assert len(out) == 2 and out.loc[0, "state_id"] == 8 and pd.isna(out.loc[1, "state_id"])
 
 
def test_state_matches_phase1_rl_transitions():              # Task 2.7: 10 known rows
    assert KNOWN.exists(), "Export tests/fixtures/known_states.csv from Databricks first"
    known = pd.read_csv(KNOWN)
    assert len(known) == 10
    for r in known.to_dict("records"):
        s = compute_state(r, r["planned_end_date"])
        assert (s["state_id"], s["pace_bucket"], s["trend_bucket"]) == \
               (r["state_id"], r["pace_bucket"], r["trend_bucket"]), f"{r['site_id']} {r['month']}"