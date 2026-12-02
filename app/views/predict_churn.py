"""Predict churn (notebook 04): the chance that a customer buys nothing in the next 90 days."""
import streamlit as st

from common import SEGMENT_BADGE, metric_row, page_header  # looks: coloured header, cards, badges

from common import load_customers, load_meta, load_result
from forms import churn_bar, customer_form, inputs_table
from scoring import predict

meta, customers = load_meta(), load_customers()

hero = page_header("orange")
hero.title("Predict churn")
hero.write(f"The churn model of **notebook 04** ({meta['churn_model']}) estimates the chance that a customer makes **no "
         "purchase in the next 90 days**. It uses the 10 details below, the inputs calculated from them, and the segment.")

features = customer_form("churn_")
if features is not None:
    result = predict(features).iloc[0]
    likely = result["p_churn"] >= meta["churn_threshold"]
    st.subheader(":orange[Likely to churn]" if likely else ":green[Likely to buy again]")
    st.markdown(f":{SEGMENT_BADGE[result['segment']]}-badge[:material/groups: {result['segment']}]")
    numbers = metric_row("orange", "n1")
    numbers.metric("Churn probability", f"{result['p_churn']:.0%}", border=True, width=190,
                   help=f"'Likely to churn' from {meta['churn_threshold']:.0%}, the threshold chosen in notebook 04.")
    riskier_than = (customers["p_churn"] < result["p_churn"]).mean()
    numbers.metric("Riskier than", f"{riskier_than:.0%}", border=True, width=190, help="Share of the snapshot customers with a lower churn probability.")
    rule = features["recency_days"].iloc[0] > meta["holdout_days"]
    numbers.metric("Simple rule says", "churn" if rule else "buys again", border=True, width=190,
                   help="The baseline of notebook 04: churn if the last order is more than 90 days ago.")
    churn_bar(result["p_churn"])
    same_segment = customers[customers["segment"] == result["segment"]]
    st.caption(f"Dashed line: the threshold ({meta['churn_threshold']:.0%}). This customer is in the **{result['segment']}** segment, where "
               f"{same_segment['churned'].mean():.0%} of the snapshot customers really churned.")
    results = load_result("churn_results").set_index("model")
    st.warning(f"How far to trust it: the model ranks customers clearly better than recency alone (test ROC-AUC "
               f"{results.loc[meta['churn_model'], 'roc_auc']:.2f} vs {results.loc['Recency score (baseline)', 'roc_auc']:.2f}), but its "
               f"probabilities are too high ({customers['p_churn'].mean():.0%} predicted vs {customers['churned'].mean():.0%} actual on the "
               "test customers), and it misses most Champions who leave.", icon=":material/info:")
    inputs_table(features, result["segment"])
