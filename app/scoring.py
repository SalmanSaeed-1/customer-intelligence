"""Score a NEW customer with the three saved models (used by the "Predict a customer" page).

    derive_features(details) -> the 14 model inputs from the 10 things a shop can read off its orders
    check_details(details)   -> a list of problems (impossible combinations), empty if the input is fine
    unusual_inputs(features) -> inputs outside the range the models were trained on
    predict(features)        -> segment, churn probability, spend, retention priority and group
    segment_distances(rfm)   -> how far a customer is from each segment centre (K-means)
    read_order_lines(file)   -> order lines from a CSV in the format of the original dataset
    score_order_lines(raw, cutoff) -> notebook 01 cleaning + notebook 02 features + all models, per customer

The formulas are the same as in src/features.py, so a customer typed in here gets the same inputs as a
customer in the notebooks. Order lines are cleaned and turned into features by src/cleaning.py and src/features.py
themselves (the code of notebooks 01 and 02).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from common import APP_DIR, load_meta
from src import cleaning
from src import features as feature_code   # 'features' is used below for the model inputs

MODEL_DIR = APP_DIR / "models"

# What the user types in: name -> (label, help text)
DETAILS = {
    "tenure_days": ("Days since the first order", "How many days ago the customer ordered for the first time."),
    "recency_days": ("Days since the last order", "How many days ago the customer last ordered."),
    "frequency": ("Number of orders", "All orders so far (separate invoices)."),
    "monetary": ("Total spend so far (£)", "Revenue from all those orders."),
    "frequency_last_90d": ("Orders in the last 90 days", "Orders placed in the 90 days up to today."),
    "revenue_last_90d": ("Spend in the last 90 days (£)", "Revenue from those recent orders."),
    "n_unique_products": ("Different products bought", "How many different products appear in the orders."),
    "items": ("Items bought in total", "The total quantity of all products in all orders."),
    "cancelled_orders": ("Cancelled orders", "Orders the customer cancelled."),
    "is_uk": ("Customer is in the United Kingdom", "Country of the latest order."),
}


@st.cache_resource
def load_models():
    """The three fitted models from notebooks 03-05 (copied to app/models by export_data.py)."""
    return {name: joblib.load(MODEL_DIR / f"{name}.joblib") for name in ("segmentation_kmeans", "churn_model", "spend_model")}


def derive_features(details):
    """The 14 model inputs for one customer, as a one-row table (same formulas as src/features.py)."""
    d = details
    orders = d["frequency"]
    single = orders == 1
    features = {
        "recency_days": d["recency_days"],
        "frequency": orders,
        "monetary": d["monetary"],
        "tenure_days": d["tenure_days"],
        "avg_order_value": d["monetary"] / orders,
        "n_unique_products": d["n_unique_products"],
        "avg_basket_size": d["items"] / orders,
        # mean gap between orders = (last - first) / (orders - 1); one-order customers get their tenure
        "mean_interpurchase_days": d["tenure_days"] if single else (d["tenure_days"] - d["recency_days"]) / (orders - 1),
        "revenue_last_90d": d["revenue_last_90d"],
        "frequency_last_90d": d["frequency_last_90d"],
        "is_single_order": int(single),
        "is_uk": int(d["is_uk"]),
        "cancel_rate": d["cancelled_orders"] / (d["cancelled_orders"] + orders),
    }
    return pd.DataFrame([features])


def check_details(d):
    """Combinations that cannot happen. The models would still give a number, but it would mean nothing."""
    problems = []
    if d["frequency"] < 1:
        problems.append("A customer needs at least one order.")
    if d["monetary"] <= 0:
        problems.append("Total spend must be more than £0.")
    if d["recency_days"] > d["tenure_days"]:
        problems.append("The last order cannot be older than the first order.")
    if d["frequency"] == 1 and d["recency_days"] != d["tenure_days"]:
        problems.append("With one order, the first and the last order are the same, so both day counts must be equal.")
    if d["frequency_last_90d"] > d["frequency"]:
        problems.append("Orders in the last 90 days cannot be more than all orders.")
    if d["revenue_last_90d"] > d["monetary"] + 0.01:          # 1p tolerance for rounding in the sums
        problems.append("Spend in the last 90 days cannot be more than the total spend.")
    if (d["frequency_last_90d"] > 0) != (d["revenue_last_90d"] > 0):
        problems.append("Orders and spend in the last 90 days must both be 0 or both be more than 0.")
    if d["recency_days"] > 90 and d["frequency_last_90d"] > 0:
        problems.append("The last order is more than 90 days ago, so there can be no orders in the last 90 days.")
    if d["recency_days"] < 90 and d["frequency_last_90d"] == 0:
        problems.append("The last order is within the last 90 days, so there is at least one order in the last 90 days.")
    if d["tenure_days"] < 90 and d["frequency_last_90d"] != d["frequency"]:
        problems.append("The first order is within the last 90 days, so every order is in the last 90 days.")
    if d["n_unique_products"] < 1 or d["items"] < d["n_unique_products"]:
        problems.append("There must be at least one product, and at least as many items as different products.")
    return problems


def unusual_inputs(features):
    """Inputs outside the range seen in training. Trees cannot extrapolate, so treat those predictions with care."""
    ranges = load_meta()["train_ranges"]
    row = features.iloc[0]
    return [name for name, (low, high) in ranges.items() if not low <= row[name] <= high]


def predict(features):
    """Run the three models on one or more customers (rows of `features`)."""
    models, meta = load_models(), load_meta()
    segmentation, churn, spend = models["segmentation_kmeans"], models["churn_model"], models["spend_model"]

    out = features.copy()
    out["segment"] = pd.Series(segmentation["model"].predict(out[["recency_days", "frequency", "monetary"]]),
                               index=out.index).map(segmentation["names"])
    out["p_churn"] = churn["model"].predict_proba(out)[:, 1]
    # spend if they buy: model trained on buyers' log spend, back to pounds with the smearing factor, capped
    log_spend = spend["spend_if_buy_model"].predict(out)
    out["spend_if_buy"] = np.minimum(np.exp(log_spend) * spend["smear"], spend["cap"])
    out["expected_spend"] = (1 - out["p_churn"]) * out["spend_if_buy"]           # two-part model
    # the log-spend model that notebook 05 selected by its rule (known to predict too low)
    out["predicted_spend"] = np.minimum(np.expm1(np.clip(spend["log_model"].predict(out), 0, None)), spend["cap"])
    out["retention_priority"] = out["p_churn"] * out["spend_if_buy"]
    risky = out["p_churn"] >= meta["churn_threshold"]
    valuable = out["spend_if_buy"] >= meta["value_cut"]
    out["quadrant"] = np.select([risky & valuable, ~risky & valuable, risky & ~valuable],
                                ["Retain now", "Reward loyalty", "Low-cost win-back"], default="Nurture")
    return out


def predict_segment_only(rfm):
    """The segment name for one customer, from recency_days, frequency and monetary only (notebook 03)."""
    segmentation = load_models()["segmentation_kmeans"]
    return segmentation["names"][int(segmentation["model"].predict(rfm[["recency_days", "frequency", "monetary"]])[0])]


def segment_distances(rfm):
    """Distance of one customer (recency_days, frequency, monetary) to each segment centre, in the scaled space
    K-means works in. The closest centre is the segment."""
    segmentation = load_models()["segmentation_kmeans"]
    pipeline = segmentation["model"]
    distances = pipeline.named_steps["kmeans"].transform(pipeline[:-1].transform(rfm))[0]
    return pd.Series(distances, index=[segmentation["names"][i] for i in range(len(distances))]).sort_values()


# ---------------------------------------------------------------------------
# Order lines -> notebook 01 (cleaning) -> notebook 02 (features) -> models
# ---------------------------------------------------------------------------
ORIGINAL_COLUMNS = list(cleaning.COLUMN_NAMES)              # Invoice, StockCode, ... as in the Excel file


def read_order_lines(file):
    """Read a CSV of order lines. Column names may be the original ones (Invoice, StockCode, ...) or ours
    (invoice, stock_code, ...). Raises ValueError with a readable message if something is wrong."""
    table = pd.read_csv(file, dtype={"Invoice": str, "invoice": str, "StockCode": str, "stock_code": str})
    table = table.rename(columns=cleaning.COLUMN_NAMES)
    missing = [c for c in cleaning.COLUMN_NAMES.values() if c not in table.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    # the same types as load_raw() gives (notebook 01)
    for column in ("invoice", "stock_code", "description", "country"):
        table[column] = table[column].astype(str)
    for column in ("quantity", "price", "customer_id"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["invoice_date"] = pd.to_datetime(table["invoice_date"], errors="coerce")
    bad_dates = table["invoice_date"].isna().sum()
    if bad_dates:
        raise ValueError(f"{bad_dates:,} rows have a date that could not be read. Use the format 2011-08-31 14:05.")
    if table[["quantity", "price"]].isna().any().any():
        raise ValueError("Some rows have a quantity or price that is not a number.")
    return table[list(cleaning.COLUMN_NAMES.values())]


def score_order_lines(raw, cutoff):
    """Clean the order lines (notebook 01), build one row of features per customer from the lines BEFORE `cutoff`
    (notebook 02) and run the three models. Returns (cleaning steps, features, predictions)."""
    clean, steps = cleaning.clean_transactions(raw)
    cancellations = cleaning.get_cancellations(raw)
    if not (clean["invoice_date"] < cutoff).any():
        raise ValueError("There are no valid purchases before the chosen date.")
    rfm = feature_code.build_rfm(clean, cutoff)
    # cancel_rate needs at least one cancellation before the cutoff; with none, every rate is 0
    has_cancellations = bool((cancellations["invoice_date"] < cutoff).any())
    extra = feature_code.build_extra_features(clean, cutoff, cancellations if has_cancellations else None)
    if not has_cancellations:
        extra["cancel_rate"] = 0.0
    table = rfm.merge(extra, on="customer_id", validate="one_to_one")
    scored = predict(table.drop(columns="customer_id"))
    scored.insert(0, "customer_id", table["customer_id"].to_numpy())
    return steps, table, scored
