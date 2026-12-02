"""Overview: the customer base in a few numbers."""
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import (ACTIONS, PERCENT, POUNDS, QUADRANTS, SEGMENTS, WHOLE, day, load_customers, load_meta, segment_bars, show_table,
                    snapshot_note)

customers, meta = load_customers(), load_meta()
retain = customers[customers["quadrant"] == "Retain now"]

hero = page_header("violet")
hero.title("Customer intelligence")
hero.write(f"{len(customers):,} customers of a UK online gift retailer, as they looked on {day(meta['cutoff'])}: "
         "who they are, how likely they are to stop buying, and who to contact first.")
snapshot_note()

# ---- headline numbers
numbers = metric_row("violet", "n1")
numbers.metric("Customers", f"{len(customers):,}", border=True, width=190)
numbers.metric("Actual churn rate", f"{customers['churned'].mean():.0%}", border=True, width=190,
                  help="The actual churn rate: no purchase in the 90 days after the snapshot.")
numbers.metric("Retain now group", f"{len(retain):,}", border=True, width=190,
                  help="High churn risk and a high expected spend if they do buy.")
champions = customers[customers["segment"] == "Champions"]
numbers.metric("Champions' spend", f"{champions['monetary'].sum() / customers['monetary'].sum():.0%}", border=True, width=190,
                  help=f"Share of all past spend. Champions are {len(champions) / len(customers):.0%} of the customers.")

# ---- segments
st.subheader("The four segments")
by_segment = customers.groupby("segment").agg(
    customers=("customer_id", "size"), spend=("monetary", "sum"), churn_rate=("churned", "mean")).loc[SEGMENTS].reset_index()
by_segment["share"] = by_segment["customers"] / len(customers)
by_segment["spend_share"] = by_segment["spend"] / customers["monetary"].sum()
left, middle, right = st.columns(3)
left.altair_chart(segment_bars(by_segment, "share", "Share of customers", ".0%"), width="stretch")
middle.altair_chart(segment_bars(by_segment, "spend_share", "Share of past spend", ".0%"), width="stretch")
right.altair_chart(segment_bars(by_segment, "churn_rate", "Actual churn rate", ".0%"), width="stretch")

# ---- quadrants
st.subheader("What to do with them")
table = customers.groupby("quadrant").agg(
    customers=("customer_id", "size"), churn=("churned", "mean"), past_spend=("monetary", "median")).loc[QUADRANTS].reset_index()
table.insert(1, "action", table["quadrant"].map(ACTIONS))
show_table(table, {"quadrant": ("Group", None), "action": ("Suggested action", None), "customers": ("Customers", WHOLE),
                   "churn": ("Actual churn", PERCENT), "past_spend": ("Median spend", POUNDS)})
st.caption(f"High risk means a predicted churn probability of at least {meta['churn_threshold']:.0%}. High value means an expected "
           f"spend of at least £{meta['value_cut']:.0f} if the customer buys (the median of the training customers).")
