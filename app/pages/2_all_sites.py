import streamlit as st
 
from src.data_loader import get_predictions, get_site_states
from src.regression import STILL_ENROLLING, filter_status, split_target_met
from src.rl_agent import ACTIONS
 
st.set_page_config(page_title="All sites", layout="wide")
st.title("All sites")
 
table = get_predictions().merge(get_site_states(), on="site_id", how="left")
met, enrolling = split_target_met(table)
 
c1, c2, c3 = st.columns(3)
country = c1.selectbox("Country", ["All"] + sorted(table["country"].unique()))
status = c2.selectbox("Status", ["All"] + STILL_ENROLLING)
action = c3.selectbox("Recommended action", ["All"] + ACTIONS)
 
view = filter_status(enrolling, status)
if country != "All":
    view = view[view["country"] == country]
if action != "All":
    view = view[view["recommended_action"] == action]
 
order = {s: i for i, s in enumerate(STILL_ENROLLING)}
view = view.sort_values(["status", "remaining_to_target"],
                        key=lambda c: c.map(order) if c.name == "status" else -c)
 
columns = ["site_id", "country", "predicted_next_month", "projected_months", "status", "recommended_action"]
st.caption(f"Showing {len(view)} of {len(enrolling)} sites still enrolling")
st.dataframe(view[columns], hide_index=True)
st.download_button("Download table as CSV", view[columns].to_csv(index=False).encode("utf-8"),
                   "all_sites.csv", "text/csv")
 
st.markdown(f"#### Target met sites ({len(met)})")
st.dataframe(met.assign(exceeded_by=-met["remaining_to_target"])
               [["site_id", "country", "target_enrollment", "cumulative_enrolled", "exceeded_by"]],
             hide_index=True)
 