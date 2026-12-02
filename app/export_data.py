r"""Copy what the dashboard needs into app/ (run after notebooks 01-05).

    .venv\Scripts\python app\export_data.py

data/processed and models are not on GitHub, so the deployed app cannot read them. This script
writes small files that ARE committed:
    app/data/customers.parquet - one row per test-table customer (scores + features)
    app/data/meta.json         - dates, threshold, value line, training ranges, example customers
    app/models/*.joblib        - the three fitted models, so the app can score new customers
The result tables and figures are already on GitHub, so the app reads them from reports/.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, modelling  # noqa: E402  (needs the path line above)

APP = ROOT / "app"
OUT = APP / "data"

# ---- 1. customers of the test table: scores + features
table = pd.read_parquet(config.TEST_TABLE)
scores = pd.read_parquet(config.RETENTION_FILE)
feature_columns = ["customer_id"] + [c for c in modelling.FEATURES if c != "segment"] + ["churned", "next_period_spend"]
score_columns = ["customer_id", "segment", "p_churn", "spend_if_buy", "retention_priority", "quadrant"]
customers = scores[score_columns].merge(table[feature_columns], on="customer_id", validate="one_to_one")
assert len(customers) == len(table) == len(scores), "every customer must have scores and features"
assert customers.notna().all().all()

# ---- 2. settings
quadrants = pd.read_csv(config.RESULTS_DIR / "retention_quadrants.csv")
value_cut = quadrants.loc[quadrants["value_measure"].str.contains("adopted"), "value_cut"].iloc[0]
churn = joblib.load(config.CHURN_MODEL)
train = pd.read_parquet(config.TRAIN_TABLE)
input_columns = ["tenure_days", "recency_days", "frequency", "monetary", "frequency_last_90d", "revenue_last_90d", "n_unique_products"]


def example(segment):
    """A real customer of the segment: the one whose churn probability is closest to the segment's median."""
    group = customers[customers["segment"] == segment]
    row = group.loc[(group["p_churn"] - group["p_churn"].median()).abs().idxmin()]
    return {"customer_id": int(row["customer_id"]), **{c: float(row[c]) for c in input_columns},
            "items": round(float(row["avg_basket_size"] * row["frequency"])),
            "cancelled_orders": round(float(row["cancel_rate"] * row["frequency"] / (1 - row["cancel_rate"]))),
            "is_uk": int(row["is_uk"])}


meta = {
    "cutoff": f"{config.TEST_CUTOFF:%Y-%m-%d}",
    "label_end": f"{config.TEST_CUTOFF + pd.Timedelta(days=config.HOLDOUT_DAYS - 1):%Y-%m-%d}",
    "holdout_days": config.HOLDOUT_DAYS,
    "churn_model": churn["name"],
    "churn_threshold": float(churn["threshold"]),
    "value_cut": float(value_cut),
    # the range of every input the models were trained on (for warnings about unusual inputs)
    "train_ranges": {c: [float(train[c].min()), float(train[c].max())] for c in modelling.FEATURES if c != "segment"},
    "examples": {segment: example(segment) for segment in config.SEGMENT_COLORS},
}

# The exported quadrant must follow from the two lines, otherwise the app would contradict itself.
risky = customers["p_churn"] >= meta["churn_threshold"]
valuable = customers["spend_if_buy"] >= meta["value_cut"]
assert ((customers["quadrant"] == "Retain now") == (risky & valuable)).all()

OUT.mkdir(parents=True, exist_ok=True)
customers.sort_values("customer_id").reset_index(drop=True).to_parquet(OUT / "customers.parquet", index=False)
(OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

# ---- 3. a sample of real order lines, for the "Predict from order data" page
# 10 customers per segment, all their raw lines before the test cutoff (duplicates, cancellations and all),
# in the column format of the original Excel file. The page must reproduce their scores exactly.
from src import cleaning  # noqa: E402
raw = pd.read_parquet(config.RAW_CACHE)
chosen = (customers.groupby("segment", group_keys=False)
          .apply(lambda g: g.sample(10, random_state=config.RANDOM_STATE))["customer_id"].tolist())
sample = raw[raw["customer_id"].isin(chosen) & (raw["invoice_date"] < config.TEST_CUTOFF)]
sample = sample.rename(columns={ours: original for original, ours in cleaning.COLUMN_NAMES.items()})
sample["InvoiceDate"] = sample["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
sample.to_csv(OUT / "sample_orders.csv", index=False)
meta["sample"] = {"cutoff": f"{config.TEST_CUTOFF:%Y-%m-%d}", "customers": sorted(int(c) for c in chosen), "lines": len(sample)}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

# ---- 4. the fitted models
(APP / "models").mkdir(exist_ok=True)
for source in (config.SEGMENT_MODEL, config.CHURN_MODEL, config.SPEND_MODEL):
    shutil.copy2(source, APP / "models" / source.name)

size = sum(f.stat().st_size for folder in (OUT, APP / "models") for f in folder.iterdir()) / 1024
print(f"exported {len(customers):,} customers, settings and 3 models to app/ ({size:,.0f} KB)")
