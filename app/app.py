import pandas as pd
import streamlit as st
 
from src.data_loader import get_model_bundle, get_predictions, get_table
from src.regression import STILL_ENROLLING
 
st.set_page_config(page_title="Site Enrollment Tracker", layout="wide")
st.title("Site Enrollment Tracker")
st.caption("Overview")
 
features, *_ = get_model_bundle()
sites = get_table("sites")
preds = get_predictions()
 
enrolled = int(features["enrolled"].sum())
target = int(pd.to_numeric(sites["target_enrollment"], errors="coerce").sum())
 
left, right = st.columns(2)
left.metric("Total enrolled vs total target", f"{enrolled:,} / {target:,}", f"{enrolled / target:.0%} of target", delta_color="off")
right.metric("Predicted enrollment next month", f"{preds['predicted_next_month'].sum():.0f}")
st.progress(min(enrolled / target, 1.0))
 
st.subheader("Active sites by status")
counts = preds["status"].value_counts()
for col, name in zip(st.columns(4), ["Target met"] + STILL_ENROLLING):
    col.metric(name, int(counts.get(name, 0)))
active = int((sites["status"] == "Active").sum())
st.caption(f"{len(preds)} of {active} Active sites have enough history for a prediction.")
 
st.subheader("Enrollment by country")
st.bar_chart(features.groupby("country")["enrolled"].sum())
 