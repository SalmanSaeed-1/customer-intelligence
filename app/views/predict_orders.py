"""Predict from order data: notebooks 01 -> 02 -> 03/04/05 on uploaded order lines."""
import altair as alt
import pandas as pd
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import APP_DIR, POUNDS, QUADRANTS, SEGMENT_SCALE, SEGMENTS, WHOLE, load_meta, show_table
from scoring import ORIGINAL_COLUMNS, read_order_lines, score_order_lines

meta = load_meta()
SAMPLE = APP_DIR / "data" / "sample_orders.csv"

hero = page_header("violet")
hero.title("Predict from order data")
hero.write("Upload raw **order lines** (one row per product in an order, as in the original dataset). The app runs the whole "
         "project on them:")
st.markdown("1. **Notebook 01:** cleaning with `src/cleaning.py` (duplicates, cancellations, missing customers, non-products, "
            "orders cancelled within 24 hours)\n"
            "2. **Notebook 02:** one row of features per customer with `src/features.py`, using only orders **before** the date you choose\n"
            "3. **Notebooks 03-05:** segment, churn probability and spend for every customer")

with st.expander("What the file must look like"):
    st.write("A CSV file with these columns (the names of the original Excel file, or our snake_case names):")
    st.code(", ".join(ORIGINAL_COLUMNS), language=None)
    st.write("`InvoiceDate` like `2011-08-31 14:05:00`. Invoices starting with `C` are cancellations. "
             f"The sample file has {meta['sample']['lines']:,} real order lines of {len(meta['sample']['customers'])} customers (UCI Online Retail II, CC BY 4.0).")
    st.download_button("Download the sample file", SAMPLE.read_bytes(), file_name="sample_orders.csv", mime="text/csv",
                       icon=":material/download:")

left, right = st.columns([3, 2])
upload = left.file_uploader("Order lines (CSV)", type="csv")
use_sample = right.toggle("Use the sample file instead", value=upload is None,
                          help="40 real customers of the dataset, with all their order lines before 1 September 2011.")
source = SAMPLE if (use_sample or upload is None) else upload

try:
    raw = read_order_lines(source)
except ValueError as error:
    st.error(f"Could not use the file: {error}", icon=":material/error:")
    st.stop()
if len(raw) > 1_000_000:
    st.error("Please upload at most 1,000,000 order lines.")
    st.stop()

last_order = raw["invoice_date"].max()
default_cutoff = pd.Timestamp(meta["sample"]["cutoff"]) if source is SAMPLE else (last_order + pd.Timedelta(days=1)).normalize()
cutoff = pd.Timestamp(st.date_input("Predict as of (\"today\")", value=default_cutoff.date(),
                                    help="Only orders before this date are used. The predictions are about the 90 days that follow."))
st.caption(f"{len(raw):,} order lines from {raw['invoice_date'].min():%d %b %Y} to {last_order:%d %b %Y}.")

if not st.button("Run the pipeline", type="primary", icon=":material/play_arrow:"):
    st.stop()

try:
    with st.spinner("Cleaning, building features and predicting..."):
        steps, features, scored = score_order_lines(raw, cutoff)
except ValueError as error:
    st.error(str(error), icon=":material/error:")
    st.stop()

# ---- step 1: cleaning
st.subheader("1. Cleaning (notebook 01)")
show_table(steps, {"step": ("Rule", None), "rows_left": ("Rows left", WHOLE), "rows_removed": ("Removed", WHOLE),
                   "pct_of_raw_left": ("% of raw left", "{:.1f}")})

# ---- step 2: features
st.subheader("2. Customer features (notebook 02)")
st.write(f"{len(features):,} customers bought at least once before {cutoff:%d %B %Y}.")
with st.expander("Show the feature table"):
    st.dataframe(features, hide_index=True, width="stretch")
# inputs outside the range of the training customers (the models cannot know how to extrapolate)
outside = {name: int((~features[name].between(low, high)).sum()) for name, (low, high) in meta["train_ranges"].items()}
outside = {name: count for name, count in outside.items() if count}
if outside:
    details = ", ".join(f"{name} for {count} customer{'s' if count > 1 else ''} (training range "
                        f"{meta['train_ranges'][name][0]:,.0f} to {meta['train_ranges'][name][1]:,.0f})" for name, count in outside.items())
    st.warning(f"Some inputs are outside what the models saw in training: {details}. Treat those predictions with extra care. "
               f"(The training customers could have at most {meta['train_ranges']['tenure_days'][1]:.0f} days of history, so longer customer histories are always outside.)",
               icon=":material/warning:")

# ---- step 3: predictions
st.subheader("3. Predictions (notebooks 03-05)")
numbers = metric_row("violet", "n1")
numbers.metric("Customers", f"{len(scored):,}", border=True, width=190)
numbers.metric("Likely to churn", f"{(scored['p_churn'] >= meta['churn_threshold']).mean():.0%}", border=True, width=190,
               help=f"Churn probability of at least {meta['churn_threshold']:.0%}.")
numbers.metric("Retain now", f"{(scored['quadrant'] == 'Retain now').sum():,}", border=True, width=190,
               help="Likely to leave and an above-median spend if they buy.")
numbers.metric("Expected spend, all", f"£{scored['expected_spend'].sum():,.0f}", border=True, width=190,
               help="Sum of the two-part model over the next 90 days. Earlier tests showed it tends to be too low.")

counts = scored.groupby(["quadrant", "segment"]).size().rename("customers").reset_index()
chart = alt.Chart(counts).mark_bar().encode(
    y=alt.Y("quadrant:N", sort=QUADRANTS, title=None, axis=alt.Axis(ticks=False, labelOverlap=False, labelLimit=200)),
    x=alt.X("customers:Q", title="Customers"),
    color=alt.Color("segment:N", scale=SEGMENT_SCALE, sort=SEGMENTS, title=None, legend=alt.Legend(orient="top")),
    order=alt.Order("segment:N"),
    tooltip=["quadrant", "segment", "customers"])
st.altair_chart(chart.properties(height=220), width="stretch")

result = scored[["customer_id", "segment", "p_churn", "spend_if_buy", "expected_spend", "retention_priority", "quadrant",
                 "recency_days", "frequency", "monetary"]].sort_values("retention_priority", ascending=False)
show_table(result, {"customer_id": ("Customer", "{:d}"), "segment": ("Segment", None), "p_churn": ("Churn probability", "{:.0%}"),
                    "spend_if_buy": ("Spend if they buy", POUNDS), "expected_spend": ("Expected spend", POUNDS),
                    "retention_priority": ("Priority", WHOLE), "quadrant": ("Group", None), "recency_days": ("Days since order", WHOLE),
                    "frequency": ("Orders", WHOLE), "monetary": ("Past spend", POUNDS)}, height=360)
st.download_button("Download the predictions (CSV)", result.round(4).to_csv(index=False).encode("utf-8"),
                   file_name=f"predictions_{cutoff:%Y-%m-%d}.csv", mime="text/csv", icon=":material/download:")
st.caption("The models describe the 2010-2011 customers of one UK online gift shop. For another shop they would have to be retrained.")
