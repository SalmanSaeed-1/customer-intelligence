r"""Customer intelligence dashboard. Start it with:

    .venv\Scripts\python -m streamlit run app\app.py

This file only sets the page title and the menu (three sections). "All three models" opens first. Every page is a small script in app/views.
"""
import streamlit as st

st.set_page_config(page_title="Customer Intelligence", page_icon=":material/insights:", layout="wide")

from common import load_style  # noqa: E402  (after set_page_config)

load_style()

pages = {
    "Predict": [
        st.Page("views/predict.py", title="All three models", icon=":material/person_search:", default=True),
        st.Page("views/predict_segment.py", title="Segment", icon=":material/groups:"),
        st.Page("views/predict_churn.py", title="Churn", icon=":material/trending_down:"),
        st.Page("views/predict_spend.py", title="Spend", icon=":material/payments:"),
        st.Page("views/predict_orders.py", title="From order data", icon=":material/upload_file:"),
    ],
    "Results of the notebooks": [
        st.Page("views/overview.py", title="Overview", icon=":material/dashboard:"),
        st.Page("views/segments.py", title="Segments", icon=":material/scatter_plot:"),
        st.Page("views/churn.py", title="Churn model", icon=":material/monitoring:"),
        st.Page("views/spend.py", title="Spend model", icon=":material/query_stats:"),
        st.Page("views/retain_now.py", title="Retain now", icon=":material/priority_high:"),
        st.Page("views/lookup.py", title="Customer lookup", icon=":material/search:"),
    ],
    "About": [st.Page("views/about.py", title="About and limits", icon=":material/info:")],
}
st.sidebar.caption("Customer Intelligence · ML course project · data: UCI Online Retail II")
st.navigation(pages).run()
