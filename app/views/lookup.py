"""Customer lookup: everything the models say about one customer."""
import streamlit as st

from common import GROUP_BADGE, SEGMENT_BADGE, metric_row, page_header  # looks: coloured header, cards, badges

from common import load_customers, load_meta, snapshot_note

customers, meta = load_customers(), load_meta()
by_id = customers.set_index("customer_id")

hero = page_header("violet")
hero.title("Customer lookup")
snapshot_note()

example = int(customers[customers["quadrant"] == "Retain now"].nlargest(1, "retention_priority")["customer_id"].iloc[0])
customer_id = st.number_input("Customer ID", min_value=int(by_id.index.min()), max_value=int(by_id.index.max()), value=example, step=1,
                              help="A five-digit number from the dataset. The IDs are anonymous.")
if customer_id not in by_id.index:
    st.error(f"Customer {customer_id} is not in this snapshot (no purchase before the snapshot date).")
    st.stop()

row = by_id.loc[customer_id]
riskier_than = (customers["p_churn"] < row["p_churn"]).mean()

st.subheader(f"Customer {customer_id}: {row['segment']}, {row['quadrant']}")
st.markdown(f":{SEGMENT_BADGE[row['segment']]}-badge[:material/groups: {row['segment']}] "
            f":{GROUP_BADGE[row['quadrant']]}-badge[:material/flag: {row['quadrant']}]")
numbers = metric_row("violet", "n1")
numbers.metric("Churn probability", f"{row['p_churn']:.0%}", border=True, width=190, help=f"Higher than {riskier_than:.0%} of the customers.")
numbers.metric("Spend if they buy", f"£{row['spend_if_buy']:,.0f}", border=True, width=190, help="Expected spend in 90 days, if they buy at all.")
numbers.metric("Retention priority", f"{row['retention_priority']:,.0f}", border=True, width=190, help="Churn probability × spend if they buy.")

risk = "at or above" if row["p_churn"] >= meta["churn_threshold"] else "below"
value = "at or above" if row["spend_if_buy"] >= meta["value_cut"] else "below"
st.write(f"**Why {row['quadrant']}?** The churn probability is {risk} the line of {meta['churn_threshold']:.0%}, and the spend if they buy is "
         f"{value} the line of £{meta['value_cut']:.0f}.")

st.subheader("What the models knew")
numbers = metric_row("violet", "n2")
numbers.metric("Days since last order", f"{row['recency_days']:,.0f}", border=True, width=190)
numbers.metric("Orders so far", f"{row['frequency']:,.0f}", border=True, width=190)
numbers.metric("Past spend", f"£{row['monetary']:,.0f}", border=True, width=190)
numbers = metric_row("violet", "n3")
numbers.metric("Customer for (days)", f"{row['tenure_days']:,.0f}", border=True, width=190)
numbers.metric("Average order", f"£{row['avg_order_value']:,.0f}", border=True, width=190)
numbers.metric("Spend, last 90 days", f"£{row['revenue_last_90d']:,.0f}", border=True, width=190)

with st.expander("What actually happened next"):
    if row["churned"] == 1:
        st.write(f"The customer bought **nothing** in the {meta['holdout_days']} days after the snapshot.")
    else:
        st.write(f"The customer **came back** and spent **£{row['next_period_spend']:,.2f}** in the {meta['holdout_days']} days after the snapshot.")
    st.caption("The models did not see this.")
