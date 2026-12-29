import streamlit as st
import pandas as pd
 
from src.data_loader import get_table
from src.regression import (STILL_ENROLLING, TEST_MONTHS, clean_features, filter_status, predict_next,
                            prediction_rows, split_target_met, train_and_evaluate)
 
st.set_page_config(page_title="Site Enrollment Tracker", layout="wide")
st.title("Site Enrollment Tracker")
 
features = clean_features(get_table("features"))
sites, study = get_table("sites"), get_table("study")
model, metrics_table, comparison = train_and_evaluate(features)
 
st.subheader(f"Model vs baseline (last {TEST_MONTHS} months held out)")
st.dataframe(metrics_table, hide_index=True)
 
preds = predict_next(model, prediction_rows(features, sites), study["planned_end_date"].iloc[0])
preds = preds.rename(columns={"month": "as_of_month"})
met, enrolling = split_target_met(preds)
 
st.subheader("Next-month prediction and status")
st.caption(f"Data as of {preds['as_of_month'].max()}. Predicting enrollment for the following month.")
 
counts = preds["status"].value_counts()
for col, name in zip(st.columns(4), ["Target met"] + STILL_ENROLLING):
    col.metric(name, int(counts.get(name, 0)))
 
st.markdown("#### Sites still enrolling")
choice = st.selectbox("Filter by status", ["All"] + STILL_ENROLLING)
order = {s: i for i, s in enumerate(STILL_ENROLLING)}
view = (filter_status(enrolling, choice)
        .sort_values("remaining_to_target", ascending=False)
        .sort_values("status", key=lambda s: s.map(order), kind="stable"))
st.caption(f"Showing {len(view)} of {len(enrolling)} sites")
st.dataframe(view, hide_index=True)
 
st.markdown(f"#### Target met sites ({len(met)})")
st.dataframe(
    met.assign(exceeded_by=-met["remaining_to_target"])
       [["site_id", "country", "target_enrollment", "cumulative_enrolled", "exceeded_by"]],
    hide_index=True)

from src.rl_agent import (ACTIONS, build_policy, clean_transitions, evaluate_policies,
                          sample_counts, train_q)
 
trans = clean_transitions(get_table("transitions"))
q, changes = train_q(trans)
counts = sample_counts(trans)
policy = build_policy(q, counts)
 
st.header("Site Support Advisor (Q-learning)")
st.caption(f"Learned from {len(trans)} logged site-months. Shows where the data points, not proof of cause.")
st.markdown("#### Q-table (rows = states 0 to 8, columns = actions)")
st.dataframe(pd.DataFrame(q, columns=ACTIONS).round(2))
st.markdown("#### Training curve (average absolute change per pass)")
st.line_chart(changes)
st.markdown("#### Policy")
st.dataframe(policy.assign(action=policy["action_id"].map(dict(enumerate(ACTIONS)))), hide_index=True)
st.markdown("#### Policy comparison (matched estimate)")
st.dataframe(evaluate_policies(trans, policy).round(3), hide_index=True)
st.markdown("#### Logged rows per state and action")
st.dataframe(pd.DataFrame(counts, columns=ACTIONS))

