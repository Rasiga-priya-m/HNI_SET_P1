import numpy as np
import pandas as pd
import pytest
 

from common.features import build_features, build_rl_transitions
from src.regression import metrics, months_between, predict_next, prediction_rows, train_and_evaluate, site_status, time_split, training_rows, clean_features, next_month, site_series, projected_months
 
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


 # ---------- Regression: split, baseline, metrics, status (Phase 2) ----------
def make_features(n_sites=3, n_months=12, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for s in range(n_sites):
        df = pd.DataFrame({"site_id": f"S00{s + 1}", "country": ["India", "Germany"][s % 2],
                           "month": [f"2025-{m:02d}" for m in range(1, n_months + 1)]})
        df["enrolled"] = rng.integers(1, 8, n_months)
        df["screened"] = df["enrolled"] + rng.integers(1, 4, n_months)
        df["screen_failures"], df["dropouts"], df["target_enrollment"] = 1, 0, 100
        df["months_since_activation"] = range(n_months)
        for k in (1, 2, 3):
            df[f"lag_{k}"] = df["enrolled"].shift(k)
        df["rolling_avg_3"] = df["enrolled"].rolling(3, min_periods=1).mean()
        df["month_of_year"] = range(1, n_months + 1)
        df["cumulative_enrolled"] = df["enrolled"].cumsum()
        df["remaining_to_target"] = 100 - df["cumulative_enrolled"]
        df["is_gap_filled"] = False
        df["next_month_enrolled"] = df["enrolled"].shift(-1)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
 
 
def active_sites(*statuses):
    return pd.DataFrame({"site_id": [f"S00{i + 1}" for i in range(len(statuses))], "status": list(statuses)})
 
 
def test_training_rows_need_target_and_three_lags():
    assert len(training_rows(make_features())) == 3 * 8       # months 4 to 11 of 12, per site
 
 
def test_gap_filled_rows_are_not_used_for_training():
    f = make_features()
    f.loc[f.index[5], "is_gap_filled"] = True
    assert len(training_rows(f)) == 3 * 8 - 1
 
 
def test_time_split_has_no_leakage():                         # TC-07
    train, test = time_split(training_rows(make_features()))
    assert train["month"].max() < test["month"].min()
    assert test["month"].nunique() == 4
 
 
def test_time_split_needs_enough_months():
    with pytest.raises(ValueError):
        time_split(training_rows(make_features(n_months=7)))   # only 3 usable months
 
 
def test_metrics_hand_check():
    m = metrics(np.array([1, 2, 3]), np.array([1, 2, 5]))
    assert m["MAE"] == pytest.approx(2 / 3)
    assert m["RMSE"] == pytest.approx((4 / 3) ** 0.5)
    assert m["R2"] == pytest.approx(-1.0)
 
 
def test_train_and_evaluate_reports_model_and_baseline():
    model, table, comparison = train_and_evaluate(make_features())
    assert list(table["model"]) == ["Linear regression", "Baseline (next = this month)"]
    assert np.isfinite(table[["MAE", "RMSE", "R2"]].to_numpy()).all()
    assert (comparison["predicted"] >= 0).all()
 
 
def test_prediction_rows_are_latest_month_of_active_sites():
    rows = prediction_rows(make_features(), active_sites("Active", "Closed", "Active"))
    assert sorted(rows["site_id"]) == ["S001", "S003"]
    assert set(rows["month"]) == {"2025-12"} and rows["next_month_enrolled"].isna().all()
 
 
def test_predictions_are_not_negative_and_have_a_status():
    features = make_features()
    model, _, _ = train_and_evaluate(features)
    out = predict_next(model, prediction_rows(features, active_sites("Active", "Active", "Active")), "2026-12-31")
    assert (out["predicted_next_month"] >= 0).all()
    assert set(out["status"]) <= {"Target met", "On track", "At risk", "Behind"}
 
 
@pytest.mark.parametrize("remaining, predicted, months_left, expected", [
    (0, 5, 3, "Target met"), (-2, 0, 3, "Target met"),
    (10, 5, 2, "On track"),                                   # projected 2.0 <= 2
    (12, 5, 2, "At risk"),                                    # projected 2.4, within 1.5 x 2
    (20, 5, 2, "Behind"),                                     # projected 4.0 > 3
    (10, 0, 5, "Behind"),                                     # predicted enrollment is 0
    (10, 5, 0, "Behind"),                                     # no months left
])
def test_site_status_rule(remaining, predicted, months_left, expected):
    assert site_status(remaining, predicted, months_left) == expected
 
 
def test_months_between():
    assert months_between("2026-10", "2026-12-31") == 2
    assert months_between("2026-10", "2026-10-31") == 0

def test_clean_features_turns_text_into_numbers_and_flags():
    out = clean_features(make_features().astype(str))        # everything stored as text, 'nan' for missing
    assert out["lag_1"].isna().sum() == 3                    # first month of each of the 3 sites
    assert out["is_gap_filled"].dtype == bool
    assert len(training_rows(out)) == 3 * 8

def test_next_month_rolls_over_the_year():
    assert next_month("2025-04") == "2025-05" and next_month("2025-12") == "2026-01"
 
 
def test_site_series_has_actual_predicted_and_a_forecast_month():
    features = make_features()
    model, _, _ = train_and_evaluate(features)
    out = site_series(model, features, "S001")
    assert list(out.columns) == ["actual", "predicted"]
    assert out.index[-1] == "2026-01" and pd.isna(out["actual"].iloc[-1]) and pd.notna(out["predicted"].iloc[-1])
    assert pd.isna(out.loc["2025-04", "predicted"]) and pd.notna(out.loc["2025-05", "predicted"])

@pytest.mark.parametrize("remaining, predicted, expected", [(10, 5, 2.0), (0, 5, 0.0), (-3, 5, 0.0)])
def test_projected_months(remaining, predicted, expected):
    assert projected_months(remaining, predicted) == expected
 
 
def test_projected_months_is_missing_when_nothing_is_predicted():
    assert np.isnan(projected_months(10, 0)) 