"""Predict segment (notebook 03): three numbers in, a segment out."""
import altair as alt
import pandas as pd
import streamlit as st

from common import SEGMENT_BADGE, metric_row, page_header  # looks: coloured header, cards, badges

from common import SEGMENT_ACTIONS, PERCENT, day, POUNDS, SEGMENT_SCALE, SEGMENTS, WHOLE, load_customers, load_meta, show_table
from scoring import predict_segment_only, segment_distances

meta, customers = load_meta(), load_customers()

hero = page_header("blue")
hero.title("Predict segment")
hero.write("The segment model of **notebook 03** (K-means) needs only three numbers: how recently, how often and how much a "
         "customer bought. They are put on a log scale and standardised, and the customer joins the segment with the "
         "closest centre.")

PREFIX = "seg_"
RFM = {"recency_days": "Days since the last order", "frequency": "Number of orders", "monetary": "Total spend so far (£)"}


def fill_example():
    example = meta["examples"][st.session_state[PREFIX + "example"]]
    for key in RFM:
        st.session_state[PREFIX + key] = float(example[key]) if key == "monetary" else int(example[key])


if PREFIX + "recency_days" not in st.session_state:
    st.session_state[PREFIX + "example"] = "Champions"
    fill_example()
st.selectbox("Start from a real customer of the segment", SEGMENTS, key=PREFIX + "example", on_change=fill_example)

with st.form(PREFIX + "form"):
    for column, key in zip(st.columns(3), RFM):
        if key == "monetary":
            column.number_input(RFM[key], min_value=0.0, step=10.0, format="%.2f", key=PREFIX + key)
        else:
            column.number_input(RFM[key], min_value=0, step=1, key=PREFIX + key)
    submitted = st.form_submit_button("Predict segment", type="primary", icon=":material/groups:")

if not submitted:
    st.info("Change the numbers and press **Predict segment**.", icon=":material/touch_app:")
    st.stop()

rfm = pd.DataFrame([{key: st.session_state[PREFIX + key] for key in RFM}])
if rfm["frequency"].iloc[0] < 1 or rfm["monetary"].iloc[0] <= 0:
    st.error("A customer needs at least one order and a total spend above £0.", icon=":material/error:")
    st.stop()

segment = predict_segment_only(rfm)
distances = segment_distances(rfm)
st.subheader(f"Segment: {segment}")
st.badge(segment, icon=":material/groups:", color=SEGMENT_BADGE[segment])
st.info(f"**{segment}:** {SEGMENT_ACTIONS[segment]}", icon=":material/groups:")

left, right = st.container(), st.container()        # stacked: the table needs the full width
with left:
    st.markdown("**This customer vs the typical customer of each segment**")
    typical = customers.groupby("segment").agg(recency=("recency_days", "median"), orders=("frequency", "median"),
                                               spend=("monetary", "median"), churn=("churned", "mean")).loc[SEGMENTS].reset_index()
    this = pd.DataFrame([{"segment": "This customer", "recency": rfm["recency_days"].iloc[0], "orders": rfm["frequency"].iloc[0],
                          "spend": rfm["monetary"].iloc[0], "churn": float("nan")}])
    show_table(pd.concat([this, typical], ignore_index=True),
               {"segment": ("", None), "recency": ("Days since last order", WHOLE), "orders": ("Orders", WHOLE),
                "spend": ("Spend", POUNDS), "churn": ("Actual churn", PERCENT)})
    st.caption(f"Typical = median of the customers in the snapshot of {day(meta['cutoff'])}.")
with right:
    st.markdown("**Distance to each segment centre** (shortest wins)")
    data = distances.rename("distance").rename_axis("segment").reset_index()
    chart = alt.Chart(data).mark_bar(size=18, cornerRadiusEnd=4).encode(
        y=alt.Y("segment:N", sort=SEGMENTS, title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X("distance:Q", title="Distance (standardised log scale)"),
        color=alt.Color("segment:N", scale=SEGMENT_SCALE, legend=None),
        tooltip=["segment", alt.Tooltip("distance:Q", format=".2f")])
    st.altair_chart(chart.properties(height=170), width="stretch")
    if distances.iloc[1] - distances.iloc[0] < 0.25:
        st.caption(f"Close call: {distances.index[1]} is almost as close. Customer behaviour is a continuum, and the segment "
                   "borders cut through it.")
