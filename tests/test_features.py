import pytest
 
from common.features import build_features, build_rl_transitions
 
ENR = ("site_id string, month string, screened int, screen_failures int, enrolled int, "
       "dropouts int, is_gap_filled boolean")
SITES = "site_id string, country string, target_enrollment string, activation_date string"
INTV = "site_id string, month string, action_type string, cost_usd int"
 
 
def enrollment(spark, values, gaps=()):
    months = [f"2025-0{i}" for i in range(1, len(values) + 1)]
    rows = [dict(site_id="S001", month=m, screened=6, screen_failures=1, enrolled=v,
                 dropouts=0, is_gap_filled=m in gaps) for m, v in zip(months, values)]
    return spark.createDataFrame(rows, ENR)
 
 
def sites(spark, target="63"):
    return spark.createDataFrame([dict(site_id="S001", country="India", target_enrollment=target,
                                       activation_date="2025-01-15")], SITES)
 
 
def no_interventions(spark):
    row = dict(site_id="x", month="x", action_type="x", cost_usd=0)
    return spark.createDataFrame([row], INTV).limit(0)
 
 
by_month = lambda df: {r["month"]: r for r in df.collect()}
 
 
# ---------- Gold features ----------
def test_feature_columns_and_row_count(spark):
    out = build_features(enrollment(spark, [2, 3, 2, 4, 3]), sites(spark))
    assert len(out.columns) == 18 and out.count() == 5
 
 
def test_lag_values_match_hand_check(spark):                          # TC-04
    r = by_month(build_features(enrollment(spark, [2, 3, 2, 4, 3]), sites(spark)))
    apr = r["2025-04"]
    assert (apr["lag_1"], apr["lag_2"], apr["lag_3"]) == (2, 3, 2)
    assert float(apr["rolling_avg_3"]) == pytest.approx(3.00)
    assert (apr["cumulative_enrolled"], apr["remaining_to_target"], apr["months_since_activation"]) == (11, 52, 3)
    assert r["2025-01"]["lag_1"] is None
    assert r["2025-05"]["next_month_enrolled"] is None
 
 
def test_lag_1_equals_previous_month_enrolled(spark):
    rows = sorted(build_features(enrollment(spark, [2, 3, 2, 4, 3]), sites(spark)).collect(),
                  key=lambda r: r["month"])
    assert all(b["lag_1"] == a["enrolled"] for a, b in zip(rows, rows[1:]))
 
 
# ---------- Gold RL transitions ----------
def test_rl_state_next_state_and_reward(spark):
    feats = build_features(enrollment(spark, [2, 3, 2, 4, 3]), sites(spark))
    out = build_rl_transitions(feats, no_interventions(spark), end_month="2026-10")
    assert len(out.columns) == 14 and out.count() == 3                # 2025-02, 03, 04 only
    r = by_month(out)["2025-04"]
    assert (r["state_id"], r["next_state_id"], r["action_id"], r["action_name"]) == (8, 6, 0, "No Action")
    assert (r["pace_bucket"], r["trend_bucket"]) == ("OnTrack", "Rising")
    assert float(r["reward"]) == pytest.approx(0.0)
 
 
def test_rl_action_and_cost_reduce_reward(spark):
    feats = build_features(enrollment(spark, [2, 3, 2, 4, 3]), sites(spark))
    intv = spark.createDataFrame([dict(site_id="S001", month="2025-04",
                                       action_type="CRA Visit", cost_usd=1500)], INTV)
    out = build_rl_transitions(feats, intv, end_month="2026-10")
    assert out.count() == 3                                           # the join adds no rows
    r = by_month(out)["2025-04"]
    assert (r["action_id"], r["cost_usd"]) == (2, 1500)
    assert float(r["reward"]) == pytest.approx(-0.30)                 # (3 - 3.00) - 1500/5000
 
 
def test_rl_behind_and_flat_state(spark):
    feats = build_features(enrollment(spark, [1, 1, 1, 1, 1]), sites(spark, target="500"))
    r = by_month(build_rl_transitions(feats, no_interventions(spark), end_month="2026-10"))["2025-04"]
    assert (r["pace_bucket"], r["trend_bucket"], r["state_id"]) == ("Behind", "Flat", 1)
 
 
def test_gap_rows_are_not_used_as_transitions(spark):
    feats = build_features(enrollment(spark, [2, 3, 0, 4, 3], gaps=("2025-03",)), sites(spark))
    out = build_rl_transitions(feats, no_interventions(spark), end_month="2026-10")
    # 2025-02 is dropped (its next month is a gap), 2025-03 is the gap, 2025-05 has no next month
    assert sorted(by_month(out)) == ["2025-04"]
 