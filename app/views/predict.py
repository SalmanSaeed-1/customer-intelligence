"""Predict, all three models: type in a customer (or upload many) and get segment, churn risk, spend and priority."""
import pandas as pd
import streamlit as st

from common import GROUP_BADGE, SEGMENT_BADGE, metric_row, page_header  # looks: coloured header, cards, badges

from common import ACTIONS, POUNDS, SEGMENTS, WHOLE, config, load_customers, load_meta, show_table
from forms import churn_bar, customer_form, inputs_table
from scoring import DETAILS, check_details, derive_features, predict

meta, customers = load_meta(), load_customers()

hero = page_header("violet")
hero.title("Predict a customer")
hero.write("Type in what you know about a customer **today**. All three models of the project answer at once: the segment "
         "(notebook 03), the chance that the customer buys nothing in the next 90 days (notebook 04), the expected spend "
         "(notebook 05) and the retention priority.")

features = customer_form("all_")
if features is not None:
    result = predict(features).iloc[0]
    churn_likely = result["p_churn"] >= meta["churn_threshold"]
    rank = (customers["retention_priority"] < result["retention_priority"]).mean()
    st.subheader(":orange[Likely to churn]" if churn_likely else ":green[Likely to buy again]")
    st.markdown(f":{SEGMENT_BADGE[result['segment']]}-badge[:material/groups: {result['segment']}] "
                f":{GROUP_BADGE[result['quadrant']]}-badge[:material/flag: {result['quadrant']}]")
    numbers = metric_row("violet", "n1")
    numbers.metric("Churn probability", f"{result['p_churn']:.0%}", border=True, width=190,
                   help=f"Chance of no purchase in the next 90 days. 'Likely to churn' from {meta['churn_threshold']:.0%}.")
    numbers.metric("Segment", result["segment"], border=True, width=190, help="From the K-means model of notebook 03.")
    numbers.metric("Spend if they buy", f"£{result['spend_if_buy']:,.0f}", border=True, width=190,
                   help="Expected spend in the next 90 days if the customer buys at all.")
    numbers.metric("Expected spend", f"£{result['expected_spend']:,.0f}", border=True, width=190,
                   help="(1 - churn probability) × spend if they buy: the two-part model of notebook 05.")
    numbers.metric("Retention priority", f"{result['retention_priority']:,.0f}", border=True, width=190,
                   help=f"Churn probability × spend if they buy. Higher than {rank:.0%} of the customers in the snapshot.")
    st.info(f"**Group: {result['quadrant']}.** {ACTIONS[result['quadrant']]}", icon=":material/flag:")
    churn_bar(result["p_churn"])
    same_segment = customers[customers["segment"] == result["segment"]]
    st.caption(f"Dashed line: the project's threshold ({meta['churn_threshold']:.0%}). For comparison, {same_segment['churned'].mean():.0%} of the "
               f"{result['segment']} customers in the snapshot really churned. The model's probabilities tend to be too high "
               f"({customers['p_churn'].mean():.0%} predicted vs {customers['churned'].mean():.0%} actual).")
    inputs_table(features, result["segment"])

# ---- many customers at once
st.divider()
st.subheader("Score many customers (CSV)")
st.write("Upload a CSV file with one row per customer and these columns (any extra column, such as an ID, is kept). "
         "To start from raw order lines instead, use **From order data** in the menu.")
st.code(", ".join(DETAILS), language=None)
template = pd.DataFrame([{k: meta["examples"][s][k] for k in DETAILS} for s in SEGMENTS])
st.download_button("Download a template with 4 example rows", template.to_csv(index=False).encode("utf-8"),
                   file_name="customers_template.csv", mime="text/csv", icon=":material/download:")
upload = st.file_uploader("CSV file", type="csv", key="all_upload")
if upload is not None:
    try:
        table = pd.read_csv(upload)
    except Exception as error:  # a broken file should give a message, not a crash
        st.error(f"Could not read the file: {error}")
        st.stop()
    missing = [k for k in DETAILS if k not in table.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()
    if len(table) > 10_000:
        st.error("Please upload at most 10,000 rows.")
        st.stop()
    numeric = table[list(DETAILS)].apply(pd.to_numeric, errors="coerce")
    problems = [("not a number in some column" if numeric.loc[i].isna().any() else "; ".join(check_details(numeric.loc[i].to_dict())))
                for i in table.index]
    valid = [i for i, p in enumerate(problems) if not p]
    if valid:
        scored = predict(pd.concat([derive_features(numeric.loc[i].to_dict()) for i in valid], ignore_index=True))
        result = pd.concat([table.iloc[valid].reset_index(drop=True),
                            scored[["segment", "p_churn", "spend_if_buy", "expected_spend", "retention_priority", "quadrant"]]], axis=1)
        result = result.sort_values("retention_priority", ascending=False)
        st.success(f"Scored {len(valid):,} of {len(table):,} customers.")
        show_table(result, {**{c: (c, None) for c in table.columns if c not in DETAILS},
                            "segment": ("Segment", None), "p_churn": ("Churn probability", "{:.0%}"),
                            "spend_if_buy": ("Spend if they buy", POUNDS), "expected_spend": ("Expected spend", POUNDS),
                            "retention_priority": ("Priority", WHOLE), "quadrant": ("Group", None)}, height=320)
        st.download_button("Download the results (CSV)", result.round(4).to_csv(index=False).encode("utf-8"),
                           file_name="customer_predictions.csv", mime="text/csv", icon=":material/download:")
    skipped = [(i + 2, p) for i, p in enumerate(problems) if p]          # +2: header line, and rows start at 1
    if skipped:
        with st.expander(f"{len(skipped)} rows skipped"):
            st.dataframe(pd.DataFrame(skipped, columns=["line in file", "problem"]), hide_index=True, width="stretch")

st.caption(f"The models were trained on customers of one UK online gift retailer in 2010-2011 (snapshot of {pd.Timestamp(config.TRAIN_CUTOFF):%B %Y}). "
           "They describe that shop; for another shop they would have to be retrained.")
