import streamlit as st
 
from src.data_loader import get_model_bundle, get_predictions, get_table
from src.regression import TEST_MONTHS, site_series
 
st.set_page_config(page_title="Site detail", layout="wide")
st.title("Site detail")
 
features, model, _, _ = get_model_bundle()
sites = get_table("sites")
preds = get_predictions().set_index("site_id")
names = sites.set_index("site_id")["site_name"]
 
site = st.selectbox("Site", sorted(features["site_id"].unique()),
                    format_func=lambda s: f"{s} - {names.get(s, '')}")
rows = features[features["site_id"] == site].sort_values("month")
last = rows.iloc[-1]
 
a, b, c, d = st.columns(4)
a.metric("Country", last["country"])
b.metric("Enrolled / target", f"{int(last['cumulative_enrolled'])} / {int(last['target_enrollment'])}")
if site in preds.index:
    c.metric("Predicted next month", f"{preds.loc[site, 'predicted_next_month']:.1f}")
    d.metric("Status", preds.loc[site, "status"])
else:
    c.metric("Predicted next month", "n/a")
    d.metric("Status", "n/a")
    st.info("No prediction: the site is not Active or has too little history.")
 
st.subheader("Actual and predicted enrollment by month")
st.line_chart(site_series(model, features, site))
st.caption(f"Predicted = the forecast for a month, made from the month before. The model saw earlier months "
           f"in training, and only the last {TEST_MONTHS} months are held out. The last point is next month's forecast.")
 
st.subheader("Cumulative enrollment against the site target")
st.line_chart(rows.set_index("month")[["cumulative_enrolled"]].assign(target=rows["target_enrollment"].to_numpy()))
 