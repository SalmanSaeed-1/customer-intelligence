"""Retain now: the ranked list of customers, with filters and a download."""
import altair as alt
import pandas as pd
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import (INK, POUNDS, QUADRANTS, SEGMENT_SCALE, SEGMENTS, WHOLE, load_customers, load_meta, show_table,
                    snapshot_note)

customers, meta = load_customers(), load_meta()
overall = customers["churned"].mean()

hero = page_header("red")
hero.title("Retain now")
hero.write("Customers who are likely to leave **and** are expected to spend more than the typical customer if they buy. "
         "They are ordered by retention priority = churn probability × spend if they buy.")
snapshot_note()

# ---- filters, one row above everything they affect
columns = st.columns([2, 3, 2])
group = columns[0].selectbox("Group", QUADRANTS, index=0)
segments = columns[1].multiselect("Segments", SEGMENTS, default=SEGMENTS)
minimum = columns[2].number_input("Minimum spend if they buy (£)", min_value=0, value=0, step=100)

selected = customers[(customers["quadrant"] == group) & customers["segment"].isin(segments)
                     & (customers["spend_if_buy"] >= minimum)].sort_values("retention_priority", ascending=False)

if selected.empty:
    st.warning("No customer matches these filters.")
    st.stop()

numbers = metric_row("red", "n1")
numbers.metric("Customers in the list", f"{len(selected):,}", border=True, width=190)
numbers.metric("Actually churned", f"{selected['churned'].mean():.0%}", border=True, width=190, help=f"All customers: {overall:.0%}.")
numbers.metric("Median past spend", f"£{selected['monetary'].median():,.0f}", border=True, width=190,
                  help=f"All customers: £{customers['monetary'].median():,.0f}.")

# ---- list
columns_to_show = ["customer_id", "segment", "p_churn", "spend_if_buy", "retention_priority", "recency_days", "frequency", "monetary"]
shown = selected[columns_to_show].assign(p_churn=100 * selected["p_churn"])
show_table(shown, {"customer_id": ("Customer", "{:d}"), "segment": ("Segment", None), "p_churn": ("Churn probability", "{:.0f}%"),
                   "spend_if_buy": ("Spend if they buy", POUNDS), "retention_priority": ("Priority", WHOLE),
                   "recency_days": ("Days since order", WHOLE), "frequency": ("Orders", WHOLE), "monetary": ("Past spend", POUNDS)},
           {"p_churn": st.column_config.ProgressColumn("Churn probability", format="%.0f%%", min_value=0, max_value=100, width="small")}, height=380)
st.download_button("Download this list (CSV)", selected[columns_to_show].round(3).to_csv(index=False).encode("utf-8"),
                   file_name=f"{group.lower().replace(' ', '_')}_customers.csv", mime="text/csv", icon=":material/download:")

# ---- map of all customers
st.subheader("Where this list sits among all customers")
plot = customers[["customer_id", "segment", "p_churn", "spend_if_buy", "quadrant"]].copy()
points = alt.Chart(plot).mark_circle(size=22, opacity=0.45).encode(
    x=alt.X("p_churn:Q", title="Predicted churn probability", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("spend_if_buy:Q", title="Spend if they buy (£, log scale)", scale=alt.Scale(type="log", domain=[70, 50000], nice=False),
            axis=alt.Axis(format="~s", values=[100, 300, 1000, 3000, 10000, 30000])),
    color=alt.Color("segment:N", scale=SEGMENT_SCALE, title=None, legend=alt.Legend(orient="top", symbolOpacity=1)),
    tooltip=[alt.Tooltip("customer_id:Q", title="Customer", format="d"), "segment", "quadrant",
             alt.Tooltip("p_churn:Q", title="Churn probability", format=".0%"),
             alt.Tooltip("spend_if_buy:Q", title="Spend if they buy (£)", format=",.0f")],
)
risk_line = alt.Chart(pd.DataFrame({"x": [meta["churn_threshold"]]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q")
value_line = alt.Chart(pd.DataFrame({"y": [meta["value_cut"]]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="y:Q")
st.altair_chart((points + risk_line + value_line).properties(height=420), width="stretch")
st.caption("The dashed lines split the customers into the four groups. Retain now is the top right.")

st.warning("There is no data on retention offers, so nobody can say whether contacting these customers would pay off. "
           "The list shows who is at risk and what they might spend, not what an offer would save.", icon=":material/warning:")
