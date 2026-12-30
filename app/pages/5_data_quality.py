import pandas as pd
import plotly.express as px
import streamlit as st
 
from src.data_loader import get_model_bundle, get_table
 
st.set_page_config(page_title="Data quality", layout="wide")
st.title("Data quality")
st.caption("Results of the Phase 1 validation rules (rule IDs as in Section 4.2), read from the quarantine container.")
 
dq = get_table("dq")
dq["rows_rejected"] = pd.to_numeric(dq["rows_rejected"], errors="coerce")
 
st.subheader("Rejected rows by rule and file")
st.plotly_chart(px.bar(dq, x="rule", y="rows_rejected", color="file"))
st.dataframe(dq, hide_index=True)
st.caption("A row that breaks several rules is counted once under each rule.")
 
filled = get_model_bundle()[0].query("is_gap_filled")[["site_id", "country", "month"]]
st.subheader(f"Months filled in (rule E-07): {len(filled)}")
st.dataframe(filled.sort_values(["site_id", "month"]), hide_index=True)
st.caption("Missing months were filled with zeros and flagged in Phase 1. They are not rejected rows.")
 