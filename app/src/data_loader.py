import io
 
import pandas as pd
import streamlit as st
from azure.storage.blob import BlobServiceClient

from src.rl_agent import add_recommendation, build_policy, clean_transitions, sample_counts, train_q
from src.state import add_states

from src.regression import clean_features, predict_next, prediction_rows, train_and_evaluate 
# ---------- Settings (change here, not in the code below) ----------
FILES = {                                   # table name -> (container, blob)
    "features":    ("curated",    "site_month_features.parquet"),
    "transitions": ("curated",    "rl_transitions.parquet"),
    "sites":       ("curated",    "sites_clean.parquet"),
    "study":       ("curated",    "study_info.parquet"),
    "dq":          ("quarantine", "dq_summary.parquet"),
}
CACHE_SECONDS = 3600
 
 
class DataUnavailable(Exception):
    pass
 
 
@st.cache_resource
def _client():
    return BlobServiceClient.from_connection_string(st.secrets["azure"]["connection_string"])
 
 
@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Loading data from Azure Blob...")
def load_table(name: str) -> pd.DataFrame:
    container, blob = FILES[name]
    try:
        data = _client().get_blob_client(container, blob).download_blob().readall()
    except Exception as e:                                  # network, auth or missing file
        raise DataUnavailable(f"Could not load {blob} from '{container}'.") from e
    return pd.read_parquet(io.BytesIO(data))
 
 
def get_table(name: str) -> pd.DataFrame:
    """For pages: show a friendly message and stop instead of a Python error."""
    try:
        return load_table(name)
    except DataUnavailable as e:
        st.error(f"{e} Check your connection and the Azure settings, then reload the page.")
        st.stop()

@st.cache_resource(show_spinner="Training the model...")
def _train():
    features = clean_features(load_table("features"))
    model, metrics_table, comparison = train_and_evaluate(features)
    return features, model, metrics_table, comparison
 
 
def get_model_bundle():
    """(features, model, metrics table, held-out comparison). Trained once per app session."""
    try:
        return _train()
    except DataUnavailable as e:
        st.error(f"{e} Check your connection and the Azure settings, then reload the page.")
        st.stop()
 
 
def get_predictions():
    features, model, _, _ = get_model_bundle()
    sites, study = get_table("sites"), get_table("study")
    return predict_next(model, prediction_rows(features, sites), study["planned_end_date"].iloc[0])

@st.cache_resource(show_spinner="Training the Site Support Advisor...")
def _train_rl():
    trans = clean_transitions(load_table("transitions"))
    q, changes = train_q(trans)
    counts = sample_counts(trans)
    return q, changes, counts, build_policy(q, counts), trans
 
 
def get_rl():
    """(Q-table, training curve, logged-row counts, policy, transitions)."""
    try:
        return _train_rl()
    except DataUnavailable as e:
        st.error(f"{e} Check your connection and the Azure settings, then reload the page.")
        st.stop()
 
 
def get_site_states():
    """State and recommended action for every Active site with enough history (its latest Gold row)."""
    features = get_model_bundle()[0]
    sites, study = get_table("sites"), get_table("study")
    active = sites.loc[sites["status"] == "Active", "site_id"]
    latest = features.sort_values("month").groupby("site_id").tail(1)
    states = add_states(latest[latest["site_id"].isin(active)], study["planned_end_date"].iloc[0])
    states = add_recommendation(states.dropna(subset=["state_id"]), get_rl()[3])
    return states[["site_id", "pace_ratio", "pace_bucket", "trend_pct", "trend_bucket",
                   "state_id", "recommended_action", "confident"]]