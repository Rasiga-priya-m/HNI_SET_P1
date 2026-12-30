import plotly.express as px
import streamlit as st
 
from src.data_loader import get_model_bundle, get_rl
from src.regression import TEST_MONTHS
from src.rl_agent import evaluate_policies
 
st.set_page_config(page_title="Model performance", layout="wide")
st.title("Model performance")
 
# ---------- Regression ----------
_, _, metrics_table, comparison = get_model_bundle()
st.header("Regression: next-month enrollment")
st.dataframe(metrics_table, hide_index=True)
 
m = metrics_table.set_index("model")
model_row, base_row = m.loc["Linear regression"], m.loc["Baseline (next = this month)"]
verdict = ("The model is more accurate than the simple guess." if model_row["MAE"] < base_row["MAE"]
           else "The model did not beat the simple guess, so use it with care.")
st.markdown(
    f"On the last {TEST_MONTHS} months, which the model never saw in training, its predictions were off by about "
    f"**{model_row['MAE']:.2f}** subjects on average (MAE). The simple guess 'next month equals this month' was off by "
    f"**{base_row['MAE']:.2f}**. {verdict} An R-squared of {model_row['R2']:.2f} means the model explains about "
    f"{max(model_row['R2'], 0):.0%} of the month-to-month variation. 0 would be no better than predicting the "
    f"average, and below 0 is worse than that.")
 
fig = px.scatter(comparison, x="actual", y="predicted", hover_data=["site_id", "month"],
                 labels={"actual": "Actual next-month enrollment", "predicted": "Predicted"})
top = float(max(comparison["actual"].max(), comparison["predicted"].max()))
fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=dict(dash="dash"))
st.plotly_chart(fig)
st.caption("Held-out months only. Points on the dashed line would be perfect predictions.")
 
# ---------- Reinforcement learning ----------
st.header("Reinforcement learning: policy comparison")
_, _, _, policy, trans = get_rl()
st.dataframe(evaluate_policies(trans, policy).round(3), hide_index=True)
st.caption("Matched estimate: for each policy, the average logged reward on the rows where the logged action is the one "
           "the policy would pick. A small number of matched rows means low confidence. This is learning from observed "
           "history, not a controlled experiment, so the recommendations show where the data points, not proof of cause.")
 