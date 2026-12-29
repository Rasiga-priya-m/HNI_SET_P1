"""Regression: predict next-month enrollment."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
 
# ---------- Settings ----------
NUMERIC = ["lag_1", "lag_2", "lag_3", "rolling_avg_3", "month_of_year",
           "months_since_activation", "screened", "screen_failures", "dropouts"]
CATEGORICAL = ["country"]                      # one-hot encoded
FEATURES = NUMERIC + CATEGORICAL
TARGET = "next_month_enrolled"
TEST_MONTHS = 4                                # hold out the last 4 months with a known target
AT_RISK_FACTOR = 1.5

NUMERIC_COLUMNS = NUMERIC + [TARGET, "enrolled", "target_enrollment",
                             "cumulative_enrolled", "remaining_to_target"]
 
def clean_features(df):
    """Make numbers numeric ('nan' text becomes a real missing value) and the gap flag a boolean."""
    df = df.copy()
    for c in NUMERIC_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["is_gap_filled"] = df["is_gap_filled"].astype(str).str.lower().eq("true")
    return df
 
def training_rows(features):
    """Known target, no missing lags, not gap-filled."""
    rows = features[~features["is_gap_filled"].astype(bool)]
    return rows.dropna(subset=[TARGET] + NUMERIC).copy()
 
 
def time_split(rows, test_months=TEST_MONTHS):
    """Train on earlier months, test on the last `test_months` (no random split)."""
    months = sorted(rows["month"].unique())
    if len(months) <= test_months:
        raise ValueError(f"Need more than {test_months} months of training rows, found {len(months)}")
    is_test = rows["month"].isin(months[-test_months:])
    return rows[~is_test], rows[is_test]
 
 
def make_model():
    prep = ColumnTransformer([("country", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                             remainder="passthrough")
    return Pipeline([("prep", prep), ("model", LinearRegression())])
 
 
def metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}
 
 
def train_and_evaluate(features):
    """Returns (model, metrics table, test-row comparison). Baseline: next month = this month."""
    train, test = time_split(training_rows(features))
    model = make_model().fit(train[FEATURES], train[TARGET])
    predicted = np.clip(model.predict(test[FEATURES]), 0, None)       # enrollment cannot be negative
    baseline = test["enrolled"].to_numpy()
    actual = test[TARGET].to_numpy()
    table = pd.DataFrame([
        {"model": "Linear regression", **metrics(actual, predicted)},
        {"model": "Baseline (next = this month)", **metrics(actual, baseline)},
    ]).round(3)
    comparison = test[["site_id", "month"]].assign(actual=actual, predicted=predicted, baseline=baseline)
    return model, table, comparison
 
 
# ---------- Predictions and status (Task 2.4) ----------
def months_between(month, end_date):
    """Whole months from a 'YYYY-MM' month to the month of planned_end_date."""
    end = str(end_date)[:7]
    return (int(end[:4]) * 12 + int(end[5:7])) - (int(month[:4]) * 12 + int(month[5:7]))
 
 
def site_status(remaining, predicted, months_left):
    if remaining <= 0:
        return "Target met"
    if predicted <= 0:
        return "Behind"
    projected = remaining / predicted
    if projected <= months_left:
        return "On track"
    if projected <= AT_RISK_FACTOR * months_left:
        return "At risk"
    return "Behind"
 
 
def prediction_rows(features, sites):
    """Latest month of each Active site (target still unknown, full history available)."""
    active = sites.loc[sites["status"] == "Active", "site_id"]
    latest = features.sort_values("month").groupby("site_id").tail(1)
    rows = latest[latest["site_id"].isin(active) & latest[TARGET].isna()]
    return rows.dropna(subset=NUMERIC)
 
 
def predict_next(model, rows, planned_end_date):
    cols = ["site_id", "country", "month", "enrolled", "target_enrollment",
            "cumulative_enrolled", "remaining_to_target"]
    out = rows[cols].copy()
    if out.empty:
        return out.assign(predicted_next_month=[], projected_months=[], months_left=[], status=[])   # added projected_months=[]
    out["predicted_next_month"] = np.clip(model.predict(rows[FEATURES]), 0, None).round(2)
    out["projected_months"] = [projected_months(r, p) for r, p in                                     # added these two lines
                               zip(out["remaining_to_target"], out["predicted_next_month"])]
    out["months_left"] = [months_between(m, planned_end_date) for m in out["month"]]
    out["status"] = [site_status(r, p, m) for r, p, m in
                     zip(out["remaining_to_target"], out["predicted_next_month"], out["months_left"])]
    return out

STILL_ENROLLING = ["Behind", "At risk", "On track"]          # most urgent first
 
 
def split_target_met(predictions):
    """Sites that already met their target go to their own list."""
    met = predictions[predictions["status"] == "Target met"]
    return met, predictions[predictions["status"] != "Target met"]
 
 
def filter_status(predictions, status):
    return predictions if status == "All" else predictions[predictions["status"] == status]

def next_month(month):
    y, m = int(month[:4]), int(month[5:7])
    return f"{y + (m == 12)}-{m % 12 + 1:02d}"
 
 
def site_series(model, features, site_id):
    """Actual enrollment by month, and the model's prediction for each month (made from the month before)."""
    rows = features[features["site_id"] == site_id].sort_values("month")
    usable = rows.dropna(subset=NUMERIC)
    predicted = pd.Series(
        np.clip(model.predict(usable[FEATURES]), 0, None) if len(usable) else [],
        index=usable["month"].map(next_month), dtype=float)
    actual = rows.set_index("month")["enrolled"].astype(float)
    return pd.DataFrame({"actual": actual, "predicted": predicted}).sort_index()

def projected_months(remaining, predicted):
    """Months to reach the target at the predicted pace (0 if already met, missing if no enrollment is predicted)."""
    if remaining <= 0:
        return 0.0
    return round(remaining / predicted, 1) if predicted > 0 else np.nan 