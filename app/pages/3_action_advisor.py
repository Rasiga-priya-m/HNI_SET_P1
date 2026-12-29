import pandas as pd
import plotly.express as px
import streamlit as st
 
from src.data_loader import get_rl, get_site_states, get_table
from src.rl_agent import ACTIONS, MIN_SAMPLES, recommend
from src.state import state_name
 
st.set_page_config(page_title="Action Advisor", layout="wide")
st.title("Action Advisor (Site Support Advisor)")
st.caption("Learned offline from the logged interventions. It shows where the data points, not proof of cause.")
 
q, changes, counts, policy, _ = get_rl()
sites = get_table("sites")
states = get_site_states().set_index("site_id")
names = sites.set_index("site_id")["site_name"]
 
site = st.selectbox("Site", sorted(sites.loc[sites["status"] == "Active", "site_id"]),
                    format_func=lambda s: f"{s} - {names.get(s, '')}")
 
if site not in states.index:
    st.info("Not enough history yet: a site needs at least two months of data to have a state.")
else:
    s = states.loc[site]
    state_id = int(s["state_id"])
    rec = recommend(q, counts, state_id)
 
    a, b, c = st.columns(3)
    a.metric("Pace bucket", s["pace_bucket"])
    b.metric("Trend bucket", s["trend_bucket"])
    c.metric("State", f"{state_id}: {state_name(state_id)}")
 
    st.success(f"Recommended action: {rec['action_name']}")
    if not rec["confident"]:
        st.warning(f"Low confidence: no action has at least {MIN_SAMPLES} logged rows in this state, "
                   "so No Action is shown.")
 
    st.markdown("#### Q-values for this state")
    st.bar_chart(pd.Series(rec["q_values"], index=ACTIONS))
 
    st.markdown("#### Confidence: logged rows supporting each action")
    st.dataframe(pd.DataFrame({"action": ACTIONS, "logged_rows": rec["logged_rows"],
                               "enough_for_policy": [n >= MIN_SAMPLES for n in rec["logged_rows"]]}),
                 hide_index=True)
 
st.markdown("#### Q-table (9 states x 4 actions)")
fig = px.imshow(q, x=ACTIONS, y=[f"{i}: {state_name(i)}" for i in range(9)],
                text_auto=".2f", color_continuous_scale="Blues", aspect="auto")
st.plotly_chart(fig)
 
st.markdown("#### Training curve (average absolute change of the Q-table per pass)")
st.line_chart(changes)
 