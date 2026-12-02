"""Segments: what the four groups look like and how they change over time."""
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import (PERCENT, POUNDS, SEGMENTS, WHOLE, config, day, load_customers, load_result, segment_bars, show_figure,
                    show_table, snapshot_note)

customers = load_customers()

hero = page_header("blue")
hero.title("Segments")
hero.write("K-means splits the customers into four groups using only how recently, how often and how much they bought. "
         f"It was fit on the training snapshot ({day(config.TRAIN_CUTOFF)}); the customers below were assigned to those groups.")
snapshot_note()

profile = customers.groupby("segment").agg(
    customers=("customer_id", "size"), recency=("recency_days", "median"), orders=("frequency", "median"),
    spend=("monetary", "median"), churn=("churned", "mean")).loc[SEGMENTS].reset_index()
charts = [("recency", "Days since last order (median)", ",.0f"), ("orders", "Orders (median)", ",.0f"),
          ("spend", "Past spend in £ (median)", ",.0f")]
for column, (value, title, fmt) in zip(st.columns(3), charts):
    column.altair_chart(segment_bars(profile, value, title, fmt), width="stretch")

show_table(profile, {"segment": ("Segment", None), "customers": ("Customers", WHOLE), "recency": ("Days since last order", WHOLE),
                     "orders": ("Orders", WHOLE), "spend": ("Past spend", POUNDS), "churn": ("Actual churn", PERCENT)})

st.subheader("How customers move between segments in three months")
moves = load_result("segment_transitions").rename(columns={"segment_at_train_cutoff": "segment"})
show_table(moves, {"segment": (f"Segment on {day(config.TRAIN_CUTOFF)}", None),
                   **{name: (f"→ {name}", PERCENT) for name in SEGMENTS}})
st.caption(f"Each row adds up to 100%: where the customers of that segment were on {day(config.TEST_CUTOFF)}.")

st.subheader("Picture of the segments (training customers)")
show_figure("seg_pca_tsne", "Left: PCA. Right: t-SNE, for the picture only; it was not used to build the segments.")
with st.expander("Why four segments?"):
    show_figure("seg_choose_k", "Among 3 or more groups, four has the best silhouette and Davies-Bouldin scores.")
    st.write("Two groups score higher, but they only split active from inactive customers. The groups touch each other: "
             "customer behaviour is a continuum, and the segments are a useful way to cut it.")
