"""About: how it was made and what it cannot tell you."""
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import REPO_URL, day, load_customers, load_meta

customers, meta = load_customers(), load_meta()

hero = page_header("violet")
hero.title("About and limits")
hero.write("A university machine learning project by Muhammad Salman Saeed and Muhammad Hassam. "
         f"The code, notebooks and all results are on [GitHub]({REPO_URL}).")

st.subheader("How it works")
st.markdown(
    "1. **Data:** UCI *Online Retail II*, real purchases of a UK online gift retailer, December 2009 to December 2011 (licence CC BY 4.0).\n"
    "2. **Time-based split:** features come only from before a date, outcomes only from the 90 days after it. A random split would let "
    "the model see the future.\n"
    "3. **Three modules:** customer segments (K-means), churn (XGBoost) and spend (a two-part model).\n"
    "4. **Retention priority:** churn probability × spend if they buy, used inside the group with high risk and high value.")

st.subheader("What this cannot tell you")
st.markdown(
    f"- **Not live.** Everything is a snapshot of {day(meta['cutoff'])}.\n"
    f"- **Churn probabilities are too high:** {customers['p_churn'].mean():.0%} predicted against {customers['churned'].mean():.0%} actual. The model "
    "learned from a summer period and was tested on the autumn peak.\n"
    "- **No data on offers.** The list says who is at risk, not whether contacting them would pay off.\n"
    "- **Amounts are hard to predict.** No spend model is clearly better than \"same as the last 90 days\".\n"
    "- **Design choices were not made blind.** The threshold rule, the 24-hour cancellation rule and the retention formula were chosen after "
    "test results had been seen, so the test scores may be slightly optimistic.\n"
    "- **One retailer,** many wholesalers and no demographic data.")

st.subheader("Source")
st.markdown("D. Chen, \"Online Retail II\", UCI Machine Learning Repository, 2019. "
            "[doi.org/10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)")
