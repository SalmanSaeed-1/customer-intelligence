"""Predict spend (notebook 05): how much a customer will spend in the next 90 days."""
import streamlit as st

from common import SEGMENT_BADGE, metric_row, page_header  # looks: coloured header, cards, badges

from common import load_customers, load_meta
from forms import customer_form, inputs_table
from scoring import predict

meta, customers = load_meta(), load_customers()

hero = page_header("green")
hero.title("Predict spend")
hero.write("The spend models of **notebook 05** estimate how much a customer will spend in the **next 90 days**. Most customers "
         "spend nothing, so the two-part model splits the question: will they buy (churn model), and how much if they do?")

features = customer_form("spend_")
if features is not None:
    result = predict(features).iloc[0]
    st.markdown(f":{SEGMENT_BADGE[result['segment']]}-badge[:material/groups: {result['segment']}]")
    numbers = metric_row("green", "n1")
    numbers.metric("Expected spend", f"£{result['expected_spend']:,.0f}", border=True, width=190,
                   help="Two-part model: (1 - churn probability) × spend if they buy. It had the lowest average error on the test customers.")
    numbers.metric("Spend if they buy", f"£{result['spend_if_buy']:,.0f}", border=True, width=190,
                   help="Model trained on buyers only (gradient boosting on log spend, with the smearing correction).")
    numbers.metric("Chance they buy", f"{1 - result['p_churn']:.0%}", border=True, width=190, help="1 - churn probability (notebook 04).")
    numbers.metric("Same as last 90 days", f"£{features['revenue_last_90d'].iloc[0]:,.0f}", border=True, width=190,
                   help="The simple baseline of notebook 05: next 90 days = last 90 days. No model was clearly better in pounds.")
    numbers.metric("Log-spend model", f"£{result['predicted_spend']:,.0f}", border=True, width=190,
                   help="The model notebook 05 selected by its rule (tuned gradient boosting on log spend). It predicts far too low on average.")
    st.warning("How far to trust it: amounts are hard to predict here. On the test customers no model was clearly better than \"same as "
               "the last 90 days\" in pounds, but the models put customers in a clearly better order. All predictions were too low on "
               "average (the test period was the autumn peak).", icon=":material/info:")
    inputs_table(features, result["segment"])
