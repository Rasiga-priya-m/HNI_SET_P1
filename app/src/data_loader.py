import io
 
import pandas as pd
import streamlit as st
from azure.storage.blob import BlobServiceClient
 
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