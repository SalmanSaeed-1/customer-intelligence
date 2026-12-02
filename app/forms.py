"""Pieces shared by the prediction pages: the customer form, the churn bar and the inputs table."""
import altair as alt
import pandas as pd
import streamlit as st

from common import CHURN, INK, SEGMENTS, load_meta
from scoring import DETAILS, check_details, derive_features, unusual_inputs

INTEGER_DETAILS = [k for k in DETAILS if k not in ("monetary", "revenue_last_90d", "is_uk")]
LAYOUT = [["tenure_days", "recency_days", "frequency"],
          ["monetary", "frequency_last_90d", "revenue_last_90d"],
          ["n_unique_products", "items", "cancelled_orders"]]


def customer_form(prefix):
    """Example picker + form with the 10 details. Returns the 14 model inputs (one-row table) after a valid
    Predict, otherwise None. `prefix` keeps the values of different pages apart."""
    meta = load_meta()

    def fill_example():
        example = meta["examples"][st.session_state[prefix + "example"]]
        for key in DETAILS:
            st.session_state[prefix + key] = bool(example[key]) if key == "is_uk" else (
                int(example[key]) if key in INTEGER_DETAILS else float(example[key]))

    if prefix + "tenure_days" not in st.session_state:          # first visit: start from an example
        st.session_state[prefix + "example"] = "At-risk"
        fill_example()
    st.selectbox("Start from a real customer of the segment", SEGMENTS, key=prefix + "example", on_change=fill_example,
                 help="Fills the form with a typical customer of that segment from the snapshot. Change any value afterwards.")

    with st.form(prefix + "form"):
        for column, keys in zip(st.columns(3), LAYOUT):
            for key in keys:
                label, help_text = DETAILS[key]
                if key in INTEGER_DETAILS:
                    column.number_input(label, min_value=0, step=1, key=prefix + key, help=help_text)
                else:
                    column.number_input(label, min_value=0.0, step=10.0, format="%.2f", key=prefix + key, help=help_text)
        st.toggle(DETAILS["is_uk"][0], key=prefix + "is_uk", help=DETAILS["is_uk"][1])
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/insights:")

    if not submitted:
        st.info("Change the details and press **Predict**.", icon=":material/touch_app:")
        return None
    details = {key: st.session_state[prefix + key] for key in DETAILS}
    problems = check_details(details)
    if problems:
        st.error("These details cannot all be true:\n\n" + "\n".join(f"- {p}" for p in problems), icon=":material/error:")
        return None
    features = derive_features(details)
    unusual = unusual_inputs(features)
    if unusual:
        st.warning("Some inputs are outside what the models saw in training (" + ", ".join(unusual) +
                   "). Treat the result with extra care.", icon=":material/warning:")
    return features


def churn_bar(p_churn):
    """The churn probability on a 0-100% bar, with the project's threshold as a dashed line."""
    meta = load_meta()
    bar = pd.DataFrame({"name": ["Churn probability"], "value": [p_churn]})
    chart = (alt.Chart(bar).mark_bar(color=CHURN, size=22, cornerRadiusEnd=4).encode(
                 x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                 y=alt.Y("name:N", title=None, axis=None),
                 tooltip=[alt.Tooltip("value:Q", title="Churn probability", format=".1%")])
             + alt.Chart(pd.DataFrame({"x": [meta["churn_threshold"]]})).mark_rule(color=INK, strokeDash=[4, 4], size=2).encode(x="x:Q"))
    st.altair_chart(chart.properties(height=70), width="stretch")


def inputs_table(features, segment):
    """The model inputs the prediction used, in an expander."""
    with st.expander(f"The {features.shape[1] + 1} inputs the models used"):
        shown = pd.DataFrame({"input": list(features.columns) + ["segment"],
                              "value": [f"{v:,.4g}" for v in features.iloc[0]] + [segment]})
        st.dataframe(shown, hide_index=True, width="stretch")
