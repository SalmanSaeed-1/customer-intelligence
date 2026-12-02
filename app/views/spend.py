"""Spend model: the honest comparison with the simple baseline."""
import streamlit as st

from common import metric_row, page_header  # looks: coloured header and cards

from common import PERCENT, POUNDS, load_customers, load_result, show_figure, show_table, snapshot_note

results = load_result("clv_results").set_index("model")
differences = load_result("clv_differences_vs_baseline").set_index(["model", "metric"])
baseline = results.loc["Spend of last 90 days (baseline)"]
two_part = results.loc["Two-part model"]
tuned = results.loc["Gradient Boosting (tuned)"]

hero = page_header("green")
hero.title("Spend model")
spend = load_customers()["next_period_spend"]
top_share = spend.nlargest(len(spend) // 10).sum() / spend.sum()
st.write(f"How much will each customer spend in the next 90 days? {(spend == 0).mean():.0%} of these customers spent nothing, and the top 10% "
         f"made up {top_share:.0%} of all spend, so this is hard to predict.")
snapshot_note()

numbers = metric_row("green", "n1")
numbers.metric("Error, last 90 days", f"£{baseline['mae']:.0f}", border=True, width=190, help="Average error (MAE) of the simple baseline: same spend as in the last 90 days.")
numbers.metric("Error, two-part", f"£{two_part['mae']:.0f}", border=True, width=190, help="Average error (MAE) of P(buy) x spend if they buy.")
numbers.metric("Ranking", f"{tuned['spearman']:.2f} / {baseline['spearman']:.2f}", border=True, width=190,
                  help="Spearman rank correlation: tuned gradient boosting / baseline. 1 is a perfect order.")

mae = differences.loc[("Two-part model", "mae")]
rank = differences.loc[("Gradient Boosting (tuned)", "spearman")]
st.markdown(
    f"- **The amount:** no model is clearly better than \"same as the last 90 days\". The two-part model has the lowest average error, "
    f"but the difference to the baseline ({mae['difference']:+.0f}) could be chance (95% interval {mae['ci_low']:+.0f} to {mae['ci_high']:+.0f}).\n"
    f"- **The order:** the models are clearly better at ranking customers (tuned gradient boosting: {rank['difference']:+.3f}, interval "
    f"{rank['ci_low']:+.3f} to {rank['ci_high']:+.3f}).\n"
    f"- **All predictions are too low:** the two-part model predicts {two_part['bias_ratio']:.0%} of the real total and the tuned gradient "
    f"boosting {tuned['bias_ratio']:.0%}. The test period is the autumn peak, and models trained on log spend are biased low as well.")

st.subheader("All models on the test customers")
show_table(results.reset_index(), {
    "model": ("Model", None), "mae": ("Average error", POUNDS), "rmse": ("RMSE", POUNDS), "r2": ("R² (£)", "{:.2f}"),
    "r2_log": ("R² (log)", "{:.2f}"), "spearman": ("Ranking", "{:.3f}"), "bias_ratio": ("Predicted / actual", PERCENT)})
st.caption("Tuned gradient boosting was selected by a rule fixed on the training data before any spend model was scored on the test customers. "
           "It is worse in pounds than the default one, and the rule was not changed afterwards.")
show_figure("clv_predicted_vs_actual", "Predicted against actual spend (log scale). Points on the dotted line are perfect.")
