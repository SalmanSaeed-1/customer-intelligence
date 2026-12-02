"""Churn model: how good it is, where it is not, and what the threshold does."""
import altair as alt
import pandas as pd
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import (CHURN, GREY, SEGMENTS, WHOLE, load_customers, load_meta, load_result, show_figure, show_table,
                    snapshot_note)

customers, meta = load_customers(), load_meta()
results = load_result("churn_results")
final = results.set_index("model").loc[meta["churn_model"]]
recency = results.set_index("model").loc["Recency score (baseline)"]
differences = load_result("churn_auc_differences")
differences.columns = ["compared_with", "difference", "low", "high"]
differences = differences.set_index("compared_with")

hero = page_header("orange")
hero.title("Churn model")
hero.write("Churn means **no purchase in the 90 days after the snapshot**. The final model is "
         f"**{meta['churn_model']}**, chosen by cross-validation on the training customers.")
snapshot_note()

numbers = metric_row("orange", "n1")
numbers.metric("Model ROC-AUC", f"{final['roc_auc']:.3f}", border=True, width=190,
                  help="Chance that a random churner gets a higher score than a random buyer. 0.5 is guessing.")
numbers.metric("Recency ROC-AUC", f"{recency['roc_auc']:.3f}", border=True, width=190,
                  help="Ranking customers only by days since their last purchase.")
numbers.metric("Predicted / actual", f"{customers['p_churn'].mean():.0%} / {customers['churned'].mean():.0%}", border=True, width=190,
                  help="Average predicted churn and actual churn. The probabilities are too high: the model learned from summer, the test period is the autumn peak.")

# ---- all models
st.subheader("All models on the test customers")
kinds = {"tuned": CHURN, "untuned": "#f3a27f", "baseline": GREY}
order = results.sort_values("roc_auc", ascending=False)["model"].tolist()
base = alt.Chart(results).encode(
    y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, ticks=False)),
    color=alt.Color("kind:N", scale=alt.Scale(domain=list(kinds), range=list(kinds.values())), title=None,
                    legend=alt.Legend(orient="top")),
    tooltip=["model", alt.Tooltip("roc_auc", format=".3f"), alt.Tooltip("roc_auc_ci_low", format=".3f"),
             alt.Tooltip("roc_auc_ci_high", format=".3f")],
)
axis = alt.X("roc_auc_ci_low:Q", title="Test ROC-AUC (line = 95% interval)", scale=alt.Scale(domain=[0.48, 0.84], nice=False),
             axis=alt.Axis(values=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8], format=".2f"))
st.altair_chart((base.mark_rule(strokeWidth=2).encode(x=axis, x2="roc_auc_ci_high:Q")
                 + base.mark_circle(size=90, opacity=1).encode(x="roc_auc:Q")).properties(height=440), width="stretch")

versus_recency = differences.loc["Recency score (baseline)"]
versus_lr = differences.drop(index="Recency score (baseline)")
lr_unclear = bool((versus_lr["low"] < 0).all())
precision = load_result("churn_precision_at_top").set_index("contacted")
st.markdown(
    f"- **Better than recency alone:** +{versus_recency['difference']:.3f} "
    f"(95% interval {versus_recency['low']:+.3f} to {versus_recency['high']:+.3f}).\n"
    + ("- **Not clearly better than logistic regression:** the interval of the difference includes 0 for every version of it.\n"
       if lr_unclear else "")
    + f"- **Not better for the very riskiest customers:** in the top 10%, {precision.loc['top 10%', meta['churn_model']]:.0%} really churn, "
    f"and {precision.loc['top 10%', 'Recency score (baseline)']:.0%} when ranking by recency alone.")

# ---- threshold
st.subheader("Try a threshold")
st.write("A customer is flagged when the predicted churn probability is at or above the threshold.")
use_project = st.toggle(f"Use the project's threshold ({meta['churn_threshold']:.3f})", value=True)
chosen = st.slider("Or choose one", 0.05, 0.95, 0.5, 0.01, disabled=use_project)
threshold = meta["churn_threshold"] if use_project else chosen
flagged, churned = customers["p_churn"] >= threshold, customers["churned"] == 1
caught = (flagged & churned).sum()
numbers = metric_row("orange", "n2")
numbers.metric("Customers flagged", f"{flagged.sum():,}", border=True, width=190)
numbers.metric("Really churned", f"{caught / flagged.sum():.0%}" if flagged.any() else "–", border=True, width=190, help="Precision: of the flagged customers, how many churned.")
numbers.metric("Churners caught", f"{caught / churned.sum():.0%}", border=True, width=190, help="Recall: of all churners, how many were flagged.")
numbers.metric("False alarms", f"{(flagged & ~churned).sum():,}", border=True, width=190, help="Flagged customers who bought anyway.")

per_segment = pd.DataFrame({
    "segment": SEGMENTS,
    "customers": [int((customers["segment"] == s).sum()) for s in SEGMENTS],
    "churners": [int((churned & (customers["segment"] == s)).sum()) for s in SEGMENTS],
    "caught": [int((flagged & churned & (customers["segment"] == s)).sum()) for s in SEGMENTS],
})
per_segment["recall"] = 100 * per_segment["caught"] / per_segment["churners"]
show_table(per_segment, {"segment": ("Segment", None), "customers": ("Customers", WHOLE), "churners": ("Actual churners", WHOLE),
                         "caught": ("Caught", WHOLE), "recall": ("Share caught", "{:.0f}%")},
           {"recall": st.column_config.ProgressColumn("Share caught", format="%.0f%%", min_value=0, max_value=100)})
st.caption(f"At the project's threshold ({meta['churn_threshold']:.3f}) the model catches almost every Lost customer but very few of the "
           "Champions who leave. The slider shows what happened on the test customers; it was not used to choose the threshold value.")

with st.expander("Which features matter?"):
    show_figure("churn_feature_importance", "Left: what XGBoost relies on. Right: logistic regression coefficients; "
                                            "correlated features should be read as a group.")
