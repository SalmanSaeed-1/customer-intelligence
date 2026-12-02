# CLAUDE.md: Project context for Claude Code

> This file holds **everything decided so far** about our ML course project.
> Claude Code reads this file automatically at the start of every session.
> Read all of it before writing code. If something here conflicts with a request, ask before changing it.

---

## 1. Who we are and what this is

| Item | Detail |
|---|---|
| Course | Machine Learning (university course project) |
| Project title | **End-to-End Customer Intelligence System for an E-commerce Store** |
| Group member 1 | Muhammad Salman Saeed (2025614) |
| Group member 2 | Muhammad Hassam (2025537) |
| Time available | **5 weeks** (project started mid-November 2026), alongside other courses |
| Project location on PC | `D:\customer-intelligence\` (Windows) |
| GitHub repo | https://github.com/SalmanSaeed-1/customer-intelligence (public, branch `main`; dataset and processed data are not committed) |
| Language / tools | Python 3, pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, Jupyter |
| Deadline | _fill in: ____________ |

**One-sentence pitch:** Using one real e-commerce transaction dataset, we build a single ML pipeline that (1) segments customers, (2) predicts which customers will churn and (3) predicts how much each customer will spend next. A **time-based split** (cutoff date) keeps all of it free of data leakage.

**Key interview / viva talking point:** we use a **time-based split with a cutoff date** so features come only from the past and targets only from the future. A random split would leak future information into training.

---

## 2. Decisions already made (do not change without asking)

1. **Three core modules**, cut down from the original four because of the 5-week limit:
   - Module 1: Customer segmentation (unsupervised)
   - Module 2: Churn prediction (classification)
   - Module 3: Spend / CLV prediction (regression)
   - Module 4: Recommender. **DROPPED (decided 30 Nov 2026): it will not be built.** The proposal lists it as an "optional extension", so the report should say in one sentence that it was left out of scope.
2. **Dataset:** UCI Online Retail II, one dataset for all modules.
3. **Time-based split with two cutoffs**, giving a separate training snapshot and test snapshot (see Section 5).
4. **Label window = 90 days** after each cutoff, so both snapshots have the same-length target period.
5. **Depth over breadth:** for each module, tune and analyse 1 or 2 models properly. The other algorithms are baselines in a comparison table.
6. **Modules are linked:** the segment label from Module 1 is used as a feature in Modules 2 and 3. The retention priority is `P(churn) × spend if they buy` (from the two-part model), used as a ranking **inside the "Retain now" quadrant** (changed from `P(churn) × predicted spend` on 30 Nov 2026 on Salman's go-ahead; Hassam should confirm; reasons in Section 11).
7. **Shared code lives in `src/`.** Notebooks import from it, and all dates, paths and the seed live only in `src/config.py`.
8. `RANDOM_STATE = 42` everywhere.

---

## 3. What has been done so far (status log)

- [x] Project idea chosen and reviewed
- [x] Scope cut from 4 modules to 3 (recommender optional at first, dropped on 30 Nov 2026)
- [x] **Project proposal written** (2-page Word file, in the professor's format: Title, Group Members, Problem Statement, Motivation, Background, Related Work, Proposed Methodology, References). Saved as `reports/proposal/Project_Proposal.docx`.
- [x] Project folder structure designed and created (zip extracted to `D:\customer-intelligence\`)
- [x] `src/config.py` written (paths, cutoffs, seed, module colours)
- [x] 6 notebook skeletons created, each with a step checklist and setup cell
- [~] Intro figures for the paper: Figure 1 (system overview diagram) drafted; Figures 2 and 3 planned (see Section 13)
- [x] Download dataset into `data/raw/` (19 Nov 2026; checked: 2 sheets, 8 columns, 525,461 + 541,910 = 1,067,371 rows)
- [x] Git repo created and pushed to GitHub (25 Nov 2026), see Section 1
- [x] Python environment: `.venv` (Python 3.14, pandas 3.1, scikit-learn 1.9, xgboost 3.4) (21 Nov 2026)
- [x] `src/cleaning.py` + notebook 01 (25 Nov 2026): 775,247 clean rows, 5,851 customers (24-hour cancellation rule added 30 Nov 2026); step table in `reports/results/cleaning_steps.csv`; 5 EDA figures `reports/figures/eda_*.png/.pdf`. See "Findings from notebook 01" in Section 7.
- [x] `src/features.py` + notebook 02 (25 Nov 2026): train 4,906 customers (churn 67.1%), test 5,222 (churn 57.2%); 13 features + 2 targets; leakage checks pass. See "Findings from notebook 02" in Section 8.
- [x] `src/segmentation.py` + notebook 03 (28 Nov 2026): K-means k=4 on log1p + scaled RFM (fit on train); segments Champions / Promising / At-risk / Lost / One-time; `segment` column added to both tables; model in `models/segmentation_kmeans.joblib`. See "Findings from notebook 03" in Section 9.
- [x] `src/modelling.py` + notebook 04 churn (28 Nov 2026): final model tuned XGBoost (CV ROC-AUC 0.826, test 0.796, PR-AUC 0.817), Youden threshold 0.65 chosen on train OOF; saved `models/churn_model.joblib`, `reports/results/churn_results.csv`. See "Findings from notebook 04" in Section 10.
- [x] Spend code in `src/modelling.py` + notebook 05 CLV (30 Nov 2026): no model clearly beats "spend of the last 90 days" in pounds, the models rank better; retention scores saved, adopted formula in Section 11. See "Findings from notebook 05" in Section 11.
- [-] Notebook 06 recommender: not doing it (dropped 30 Nov 2026; empty skeleton deleted)
- [x] Streamlit app in `app/` (30 Nov 2026; prediction page added 2 Dec 2026): Predict section (all three models, segment, churn, spend, from order data) + 7 result pages; tested; runs from the GitHub files only. Not deployed yet (Salman deploys it in his own Streamlit account). See Section 17.
- [ ] Final report / paper + presentation

> Update this checklist as work gets done.

---

## 4. Dataset: UCI Online Retail II

- Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii (file `online_retail_II.xlsx`, ~43.5 MB, licence CC BY 4.0)
- A UK-based, registered, non-store online retailer that sells mainly unique all-occasion giftware. **Many customers are wholesalers.**
- **1,067,371 rows**, 8 columns, transactions from **01 Dec 2009 to 09 Dec 2011**
- **5,942 unique customer IDs**, **243,007 rows with missing Customer ID**, 43 countries (mostly UK)
- The Excel file has **two sheets**: `Year 2009-2010` and `Year 2010-2011`. **Load both and concatenate them** (`pd.read_excel(path, sheet_name=None)` returns both).
- Reading the Excel file is slow (~1–2 min). Read it once in notebook 01 and save it as parquet.

| Raw column | Meaning | Our name (snake_case) |
|---|---|---|
| `Invoice` | 6-digit invoice no.; **starts with "C" = cancellation** | `invoice` |
| `StockCode` | 5-digit product code (some have a letter suffix, e.g. `85123A`); special non-product codes exist | `stock_code` |
| `Description` | product name (some missing) | `description` |
| `Quantity` | units per line; negative for returns/cancellations | `quantity` |
| `InvoiceDate` | date + time of the invoice | `invoice_date` |
| `Price` | unit price in GBP (£) | `price` |
| `Customer ID` | 5-digit customer number (loads as float, convert to int) | `customer_id` |
| `Country` | customer's country | `country` |
| (new) | `quantity * price` | `revenue` |

---

## 5. Leakage-free time split (most important design)

```
Dec 2009 ───────────────────────── Jun 2011 ─── Sep 2011 ─── Dec 2011
|<──────── TRAIN features ────────>|<─ TRAIN labels (90 d) ─>|
|<──────────────── TEST features ─────────────>|<─ TEST labels (90 d) ─>|
```

| | Features computed from | Labels computed from |
|---|---|---|
| **Train table** | `invoice_date < 2011-06-01` | `2011-06-01 <= invoice_date < 2011-08-30` (90 days) |
| **Test table** | `invoice_date < 2011-09-01` | `2011-09-01 <= invoice_date < 2011-11-30` (90 days) |

Rules:
- **Customer population for a snapshot** = customers with at least one purchase before that cutoff.
- **Features ONLY from before the cutoff.** This filter lives inside `src/features.py`, so nobody can forget it.
- **Labels ONLY from the 90-day window after the cutoff.**
- Train models on the train table and evaluate on the test table. Hyper-parameter tuning uses cross-validation **inside the train table only**.
- Any scaler, encoder or clustering model is **fit on the train table only**, then applied to the test table (use sklearn `Pipeline`).
- The same customer can appear in both tables (two snapshots at different times). That is expected and fine: the test labels (Sep–Nov) are never seen during training.
- Note: the proposal text says "holdout Sep–Dec 2011". The final design uses a fixed 90-day window (Sep–Nov), a minor refinement.

**Why not a random split?** With a random split, rows from after the cutoff end up in training features, so the model "sees the future" and scores look unrealistically good.

---

## 6. Folder structure

```
D:\customer-intelligence\
├── CLAUDE.md                  # this file
├── README.md
├── requirements.txt           # pandas numpy scikit-learn xgboost matplotlib seaborn openpyxl pyarrow jupyter
├── .gitignore                 # ignores data/raw/*, data/processed/*, models/*
├── data/
│   ├── raw/                   # online_retail_II.xlsx (never edited)
│   └── processed/
│       ├── transactions_raw.parquet          # cache of the raw Excel (both sheets), made by load_raw()
│       ├── transactions_clean.parquet        # output of 01
│       ├── cancellations.parquet             # output of 01: one row per cancelled invoice (for cancel_rate)
│       ├── customer_table_train.parquet      # output of 02 (+ segment col from 03)
│       ├── customer_table_test.parquet       # output of 02 (+ segment col from 03)
│       └── retention_scores_test.parquet     # output of 05
├── src/
│   ├── __init__.py
│   ├── config.py              # DONE: paths, dates, seed, colours
│   ├── cleaning.py            # DONE: load_raw(), clean_transactions(), find_quick_cancellations(), get_cancellations()
│   ├── features.py            # DONE: history_before(), label_window(), build_rfm(), build_extra_features(), build_targets(), build_customer_table()
│   ├── segmentation.py        # DONE: make_preprocessor(), make_kmeans_pipeline(), compare_k(), gmm_bic(), profile_segments(), name_clusters(), add_segment()
│   ├── modelling.py           # shared by 04 + 05: FEATURES, make_preprocessor(), with_preprocessor(), make_cv(); churn: churn_models(), tune_logistic() (1-SE rule), tune_xgboost(); spend: make_spend_cv(), tune_ridge/lasso/gbr(), to_pounds() (with cap), smearing_factor(), oof_two_part().
│   └── evaluation.py          # set_plot_style(), save_fig(), save_table(); classification_metrics(), choose_threshold(), bootstrap_auc_ci(), bootstrap_auc_difference(); regression_metrics(), bootstrap_difference()
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_segmentation.ipynb
│   ├── 04_churn_prediction.ipynb
│   └── 05_clv_prediction.ipynb
├── app/                       # Streamlit app: app.py (menu), common.py (helpers), scoring.py (predictions), views/ (one file per page), export_data.py, requirements.txt, data/ + models/ (committed copies)
├── .streamlit/config.toml     # dashboard theme (must stay in the repo root)
├── models/                    # saved fitted models (joblib, gitignored): segmentation_kmeans.joblib (03), churn_model.joblib (04), spend_model.joblib (05)
└── reports/
    ├── figures/               # all plots, PNG 300 dpi
    ├── results/               # metric tables as CSV
    ├── proposal/              # Project_Proposal.docx
    └── final_report/          # paper + slides
```

### `src/config.py` (already written, current contents)
```python
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"

RAW_FILE = DATA_RAW / "online_retail_II.xlsx"
RAW_CACHE = DATA_PROCESSED / "transactions_raw.parquet"
CLEAN_FILE = DATA_PROCESSED / "transactions_clean.parquet"
CANCEL_FILE = DATA_PROCESSED / "cancellations.parquet"
TRAIN_TABLE = DATA_PROCESSED / "customer_table_train.parquet"
TEST_TABLE = DATA_PROCESSED / "customer_table_test.parquet"
SEGMENT_MODEL = MODELS_DIR / "segmentation_kmeans.joblib"   # {"model": Pipeline, "names": {cluster: name}}
CHURN_MODEL = MODELS_DIR / "churn_model.joblib"             # {"model": Pipeline, "threshold": float, "name": str}
SPEND_MODEL = MODELS_DIR / "spend_model.joblib"             # {"log_model", "log_model_name", "cap", "spend_if_buy_model", "smear"}
RETENTION_FILE = DATA_PROCESSED / "retention_scores_test.parquet"   # per-customer P(churn), spend, both scores, quadrants

DATA_START = pd.Timestamp("2009-12-01")
DATA_END = pd.Timestamp("2011-12-09")
HOLDOUT_DAYS = 90
TRAIN_CUTOFF = pd.Timestamp("2011-06-01")
TEST_CUTOFF = pd.Timestamp("2011-09-01")
QUICK_CANCEL_HOURS = 24          # purchases cancelled within this many hours are dropped (notebook 01)

RANDOM_STATE = 42
COLORS = {"segmentation": "#2a78d6", "churn": "#eb6834", "clv": "#1baf7a",
          "neutral": "#8c8c8c", "ink": "#1f1f1f",
          "compare": "#6250d6"}   # violet: the second tuned model when two models share a plot
SEGMENT_COLORS = {"Champions": "#2a78d6", "Promising": "#eda100",     # display order = dict order
                  "At-risk": "#e34948", "Lost / One-time": "#8c8c8c"}
# (also creates the output folders if missing)
```

### Notebook setup cell (first code cell of every notebook)
```python
import sys
sys.path.append("..")   # lets the notebook import from src/
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src import config
np.random.seed(config.RANDOM_STATE)
```

### Data flow
1. **01** reads the raw Excel (both sheets), cleans it and saves `transactions_clean.parquet`.
2. **02** builds the customer table at `TRAIN_CUTOFF` and at `TEST_CUTOFF` and saves both.
3. **03** fits clustering on train, predicts segments for test, and adds a `segment` column to both tables.
4. **04** and **05** load both tables (with segments). They differ only in the target column.

---

## 7. Cleaning rules (`src/cleaning.py`, notebook 01)

Apply in this order, and **print the row count after each step** (this becomes a table in the report):
1. Load both sheets and concatenate them; rename columns to snake_case.
2. Drop exact duplicate rows.
3. Drop cancellations: `invoice` starts with `"C"`. (Optionally, first count cancellations per customer as a feature, `cancel_rate`.)
4. Drop rows with missing `customer_id`, then convert it to int.
5. Drop `quantity <= 0` and `price <= 0`.
6. Drop non-product stock codes, e.g. `POST, DOT, M, D, C2, BANK CHARGES, CRUK, PADS, AMAZONFEE, ADJUST, TEST001, TEST002, S, B`. A general rule is to keep codes that start with a digit (`stock_code.str.match(r"^\d")`), then check what was removed.
7. Add `revenue = quantity * price`.
8. Parse `invoice_date` as datetime.
9. **Drop purchase lines cancelled within 24 hours** (same customer, stock code and price, opposite quantity; decided 30 Nov 2026). Later cancellations (real returns) are kept: matching them would use information from after a cutoff (leakage; checked: 322 train / 255 test lines would cross a cutoff with a full match, 0 with the 24-hour rule).
10. Save to `config.CLEAN_FILE` (parquet).

EDA plots for notebook 01 (save to `reports/figures/`): monthly revenue over time, monthly active customers, top 10 countries, revenue-per-customer distribution (log scale), orders-per-customer distribution.

### Findings from notebook 01 (25 Nov 2026, updated 30 Nov 2026 after the 24-hour rule)
- Row counts: raw 1,067,371 → duplicates −34,335 → cancellations −19,104 → missing customer −234,437 → qty/price ≤ 0 −70 → non-product codes −2,848 → **cancelled within 24 hours −1,330** → **775,247 clean rows (72.6%)**. 5,851 customers, 36,477 invoices, 4,614 products, 41 countries, £16.71M.
- **The two Excel sheets overlap on 1–9 Dec 2010** (~22,800 of the duplicates). The duplicate rule is what stops those days being counted twice.
- Pandas 3: `invoice` and `stock_code` mix ints and strings in the Excel file, so `load_raw()` casts them to `str`; without this, `.str` filters silently skip the numeric rows and parquet refuses to save.
- The digit rule only removes one real product (`SP1002`, 2 rows). `DCGS…` and `gift_0001_…` codes never have a customer ID.
- **Strong seasonality:** Sep–Nov is the yearly peak (>£1.1M/month in Nov), Jun–Aug is quiet (~£0.6M). Train labels fall in the quiet season and test labels in the peak, so expect lower churn and higher spend in the test table (a distribution shift to discuss in the report).
- 91% of customers are UK; 28% of customers ordered only once; revenue per customer: median £854, max ~£580k.
- **DECIDED (30 Nov 2026, Salman's go-ahead; Hassam should confirm): the 24-hour cancellation rule** (`find_quick_cancellations`, `config.QUICK_CANCEL_HOURS`). 1,330 purchase lines, 291 customers, £354,131 (two huge orders: £168k of 9 Dec 2011, £77k of 18 Jan 2011, customer 12346). Reason: entry mistakes, not sales. Decided **after** first results of 02-05 were known (say so in the report). Results moved little: 2 customers drop out of each table, 1 churn label per table flips, mean next spend £338→£337 / £515→£510; customer 12346's `monetary` is now £169 instead of £77,353.
- `cancel_rate` (optional) must be computed in `features.py` from `config.CANCEL_FILE` using only cancellations **before** the cutoff (counting over all dates would leak).
- EDA figures are named `eda_*.png/.pdf` (not `figXX_…`), because their order in the paper isn't decided yet.

---

## 8. Features and targets (`src/features.py`, notebook 02)

All features are per customer and use **only** `tx[tx.invoice_date < cutoff]`.

| Feature | Definition |
|---|---|
| `recency_days` | days from last purchase to the cutoff |
| `frequency` | number of distinct invoices |
| `monetary` | total revenue |
| `avg_order_value` | monetary / frequency |
| `tenure_days` | days from first purchase to the cutoff |
| `n_unique_products` | distinct stock codes bought |
| `avg_basket_size` | mean number of items (quantity) per invoice |
| `mean_interpurchase_days` | mean gap between consecutive invoices (NaN if 1 order: fill with tenure or a large value, and add `is_single_order` flag) |
| `revenue_last_90d` | revenue in the 90 days before the cutoff |
| `frequency_last_90d` | invoices in the 90 days before the cutoff |
| `is_uk` | 1 if country == United Kingdom |
| `cancel_rate` *(optional)* | cancelled invoices / all invoices (needs cancellations counted before they are dropped) |
| `segment` | added by Module 1 |

Targets use **only** `cutoff <= invoice_date < cutoff + 90 days`:
- `churned` = 1 if the customer has **no** invoice in the window, else 0
- `next_period_spend` = total revenue in the window (0 if none)

Function signatures:
```python
build_rfm(tx, cutoff) -> DataFrame[customer_id, recency_days, frequency, monetary]
build_extra_features(tx, cutoff) -> DataFrame[customer_id, ...]
build_targets(tx, cutoff, days=config.HOLDOUT_DAYS) -> DataFrame[customer_id, churned, next_period_spend]
build_customer_table(tx, cutoff) -> one row per customer, features + targets
```
Sanity checks to print: number of customers per table, churn rate per table, `max(invoice_date)` used for features must be `< cutoff` (assert it).

### Findings from notebook 02 (25 Nov 2026)
- Implementation choices: the two time filters are `history_before(tx, cutoff)` and `label_window(tx, cutoff, days)`; every feature/target goes through them. `mean_interpurchase_days = (last - first) / (frequency - 1)` (equal to the mean gap), filled with `tenure_days` for one-order customers. `is_uk` uses the country of the latest order. `cancel_rate` is included (from `config.CANCEL_FILE`, only cancellations before the cutoff). `build_customer_table(tx, cutoff, cancellations=None)` adds it when cancellations are passed.
- Columns (16): `customer_id`, `recency_days, frequency, monetary, tenure_days, avg_order_value, n_unique_products, avg_basket_size, mean_interpurchase_days, is_single_order, revenue_last_90d, frequency_last_90d, is_uk, cancel_rate`, targets `churned, next_period_spend`. No NaNs.
- Leakage checks (all pass): newest feature date < cutoff; features identical when every row on/after the cutoff is deleted; labels only inside each 90-day window.
- | | train | test |
  |---|---|---|
  | customers | 4,906 | 5,222 |
  | churn rate | 67.1% | 57.2% |
  | mean next spend | £337 | £510 |
  | mean spend of buyers | £1,022 | £1,192 |
  | recency > 365 days | 11.9% | 17.1% |
- **Seasonal shift confirmed:** fewer churners and higher spend in the test table. ROC/PR-AUC are fine, but a threshold tuned on train will over-predict churn on test, and the spend model will likely under-predict.
- Churn by recency (train / test): 0–90 d 44% / 32%, 91–180 d 69% / 56%, 181–365 d 85% / 70%, >365 d 94% / 90%. Baselines: majority class accuracy 0.671 / 0.572, rule `recency_days > 90` accuracy 0.721 / 0.704.
- Saved: `customer_table_train/test.parquet`, `reports/results/customer_tables_summary.csv`, figure `features_churn_by_recency.png/.pdf`.

---

## 9. Module 1: Segmentation (notebook 03)

- Inputs: `recency_days, frequency, monetary`, then `log1p` and `StandardScaler`, fit on train.
- **K-means**: k = 2..10, elbow (inertia) + silhouette + Davies–Bouldin to choose k (expect 3–5).
- **Hierarchical**: Ward linkage + dendrogram (fine for ~4–5k customers; subsample if slow).
- **GMM**: number of components chosen by BIC; compare with K-means.
- **PCA** to 2D for a scatter plot coloured by cluster, plus explained variance.
- **t-SNE for visualisation ONLY** (perplexity ~30), never as clustering input. An examiner may ask about this.
- Profile table: mean R, F, M and size per cluster. Give the clusters business names, e.g. *Champions, Loyal, At-risk, Lost / One-time*.
- Fit on train, `predict` on test; add `segment` to both tables and save.
- Metrics: silhouette, Davies–Bouldin, plus interpretability.

### Findings from notebook 03 (28 Nov 2026)
- **Final model:** one sklearn `Pipeline` (`FunctionTransformer(log1p)` → `StandardScaler` → `KMeans(k=4, n_init=10)`), fit on train, `predict` on test. Saved with the names as `config.SEGMENT_MODEL`.
- **Choice of k (train, scaled log RFM):** k=2 has the best silhouette (0.456), but it only splits active from inactive customers. For k ≥ 3, **k=4 is best on both scores** (silhouette 0.378, DB 0.918), and the elbow is at about 4. Refitting with 5 different seeds gives ARI 0.977-0.996 (stable).
- **Naming is rule-based** (`name_clusters`), because K-means cluster numbers are arbitrary: highest median monetary → Champions; highest median recency → Lost / One-time; of the other two, the more recent → Promising, the other → At-risk.
- **Segments (train):**

  | Segment | Share of customers | Median R / F / M | Share of revenue | Churn (train / test) |
  |---|---|---|---|---|
  | Champions | 16% | 18 d / 13 / £4,895 | 66% | 21% / 16% |
  | Promising | 15% | 22 d / 3 / £719 | 6% | 56% / 45% |
  | At-risk | 29% | 174 d / 4 / £1,385 | 23% | 67% / 54% |
  | Lost / One-time | 41% | 238 d / 1 / £289 | 6% | 89% / 80% |
- **Method comparison (k=4):**

  | Method | Silhouette | Davies–Bouldin | ARI vs K-means |
  |---|---|---|---|
  | K-means | 0.378 | 0.918 | 1.00 |
  | Ward | 0.345 | 0.969 | 0.65 |
  | GMM | 0.255 | 1.164 | 0.43 |

  Ward has no `predict` for new customers. Ward splits up the Promising segment the most.
- **GMM BIC has no clear minimum** (it falls in steps and is lowest at 10). The reason: 31% of customers have frequency = 1, which is a single identical value after log + scale, so a component collapses onto it (variance = `reg_covar` 1e-6) and the likelihood blows up. The same happens for frequency = 2, and so on. Good viva point.
- **PCA:** PC1 (75%) = overall value (−R, +F, +M), PC2 (19%) ≈ recency; 2D keeps 95% of the variance. t-SNE (perplexity 30) is a picture only. It splits Lost and At-risk into islands; most islands hold customers with exactly 1, 2 or 3 orders (checked), i.e. the same discreteness that breaks the GMM BIC, not extra segments.
- **Over time:**
  - Test segment shares are similar (16/12/31/41%), with the same churn order, and every segment churns less (seasonal shift).
  - A test-only K-means refit (diagnostic, not kept) agrees with the train model's predict at ARI 0.90.
  - All 4,906 train customers are in the test table. Champions stay Champions 82% of the time; only 22% of Promising customers stay Promising (45% → At-risk, 27% → Lost); 12% of At-risk customers become Champions.
- `segment` is stored as a **string** column (the business name) in both parquet tables, which now have 17 columns. Notebooks 04 and 05 should one-hot encode it (fit the encoder on train). Notebook 03 drops an existing `segment` column on load, so it can be re-run safely.
- Outputs:
  - Tables: `segmentation_k_selection`, `segment_profiles_train`, `segmentation_method_comparison`, `segments_train_vs_test`, `segment_transitions` (CSV).
  - Figures: `seg_choose_k`, `seg_dendrogram`, `seg_gmm_bic`, `seg_pca_tsne`, `seg_profiles`, `seg_churn_by_segment`.
- `scipy` (linkage/dendrogram) and `joblib` are used, but both come with scikit-learn, so `requirements.txt` is unchanged.

## 10. Module 2: Churn prediction (notebook 04)

- Target `churned`; features from Section 8 + one-hot `segment`.
- **Baselines:** (a) majority class, (b) a simple rule, `recency_days > 90 → churn`. Every ML model must beat these.
- Models: Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, SVM (SVM and LR need scaling, so use a `Pipeline`).
- Imbalance: `class_weight="balanced"`, or XGBoost `scale_pos_weight`.
- Tuning: `GridSearchCV` / `RandomizedSearchCV` with `StratifiedKFold(5)` on the **train table only**; scoring = ROC-AUC.
- Evaluate on the test table: ROC-AUC, PR-AUC, F1, precision, recall, confusion matrix, ROC and PR curves.
- Threshold choice discussed (business trade-off: missing a churner vs wasting an offer).
- Feature importance (RF/XGB) and LR coefficients; short error analysis.
- Save results to `reports/results/churn_results.csv`.
- Planned depth: tune **Logistic Regression** and **XGBoost (or RF)** properly; the others stay as untuned comparison rows.

### Findings from notebook 04 (28 Nov 2026)
- **Inputs:**
  - `modelling.FEATURES` = 13 features + `segment`.
  - Preprocessing (one `ColumnTransformer` inside every Pipeline): log1p+scale for counts/£/days, scale for the flags and `cancel_rate`, one-hot for `segment`.
  - `next_period_spend` is excluded (an assert in `modelling.py` enforces it).
- **Churn is the majority class** (67% train / 57% test). The imbalance is mild and reversed; class weighting is a tuning option, and it made no difference to the ranking.
- **Results (test ROC-AUC [95% bootstrap CI] / PR-AUC; CV is on train):**

  | Model | Test ROC-AUC [95% CI] | Test PR-AUC | Train CV ROC-AUC |
  |---|---|---|---|
  | majority | 0.500 | 0.572 | – |
  | rule recency > 90 | 0.689 | 0.689 | – |
  | **recency score** (rank by `recency_days`) | 0.760 [0.746, 0.773] | 0.801 | – |
  | Decision Tree (untuned) | 0.636 | – | – |
  | SVM (untuned) | 0.732 | – | – |
  | XGB (untuned) | 0.773 | – | 0.796 |
  | RF (untuned) | 0.778 | – | – |
  | Ada (untuned) | 0.787 | – | – |
  | LR (untuned) | 0.792 | – | – |
  | GB (untuned) | 0.794 | – | – |
  | LR tuned | 0.792 | – | 0.818 |
  | **XGB tuned** | **0.796 [0.783, 0.808]** | 0.817 | 0.826 |
- **Final model = tuned XGBoost (chosen by train CV, never by test):**
  - vs the recency score: +0.036 [0.028, 0.043].
  - vs LR: **not clearly better than any version of LR**. +0.0043 [−0.0003, 0.0089] vs the one-SE LR, +0.0039 [−0.0008, 0.0085] vs default LR, +0.0036 [−0.0011, 0.0081] vs the LR with the highest CV score. Do not claim that XGB beats LR. (Before the 24-hour rule the first interval excluded 0; that depended on the one-SE choice of C.)
  - Precision among the riskiest 5–10% of customers: recency is as good or slightly better (0.927/0.910 vs XGB 0.923/0.891); at the top 20% they are equal; the gain (1–3 points) starts at about the top 30%.
  - XGB best setting: learning rate 0.010, 417 trees, depth 4, subsample 0.71, colsample 0.93, min_child_weight 9.
  - Tuning helped XGB a lot (CV 0.80 → 0.83) but not LR (its CV curve is flat for C ≥ 0.1).
- **LR is tuned with the one-standard-error rule** (`refit=simplest_within_one_se`), which chose C = 0.1 with L2 (it was C = 0.01 before the 24-hour rule, so the choice is sensitive to small data changes). The best CV score is at C = 100, but there the collinear monetary / frequency / avg_order_value coefficients blow up (−4.8 / +1.8 / +2.6 in an earlier run, meaningless). Good viva point.
- **Seasonal shift:** test scores are about 0.03 below CV. The mean predicted P(churn) on test is 69% vs 57% actual (probabilities biased up).
- **Limitation to state in the report:** the fitted models and the threshold *value* use train data only, but the design choices (Youden's J over max-F1, the one-SE rule) were made after test results had been seen during development, so the test scores may be slightly optimistic. Do not say "the test set was used only once".
- **Threshold (value from train out-of-fold predictions):**

  | Rule | Threshold | Test result |
  |---|---|---|
  | **Youden's J (used)** | 0.647 | flags 65%; precision 0.74, recall 0.84, F1 0.787 |
  | max-F1 | 0.41 | flags 83% |
  | default | 0.5 | flags 78% |

  F1 is flat (0.77–0.79) over 0.25–0.7 because churn is the majority class.
- **Errors at the Youden threshold:**
  - More than 99% of Lost / One-time customers are flagged (2,114 of 2,123); 20% of them buy anyway. The autumn peak may be why (not tested).
  - **Only 11 of the 131 churning Champions are caught** (12 of 842 flagged). One global threshold does not suit the most valuable segment.
- **AUC inside segments (model vs recency, difference [95% CI]):** Champions 0.775 vs 0.577, +0.198 [0.135, 0.260]; Promising 0.653 vs 0.547, +0.106 [0.051, 0.162]; At-risk 0.683 vs 0.657, +0.026 [0.011, 0.043]; Lost 0.634 vs 0.630, +0.003 [−0.017, 0.025] (no difference).
- **Features:**
  - XGB permutation importance: `recency_days` (0.048) ≫ `mean_interpurchase_days` (0.016) > frequency, revenue_last_90d, monetary.
  - LR (C = 0.1): the biggest coefficients are negative on frequency, frequency_last_90d and monetary; tenure (+0.61), `is_single_order` (+0.26) and avg_order_value (+0.24) are positive; recency is about 0. They changed noticeably after the 24-hour rule, so read correlated coefficients as a group.
  - **Removing `segment` changes ROC-AUC by < 0.001**: the module link helps interpretation and action, not accuracy.
- **Outputs:**
  - `churn_results.csv` (12 rows, with CIs), `churn_thresholds`, `churn_auc_by_segment`, `churn_permutation_importance`, `churn_lr_coefficients`, `churn_auc_differences`, `churn_precision_at_top`, `churn_recall_by_segment`.
  - Figures: `churn_model_comparison`, `churn_roc_pr_curves`, `churn_threshold`, `churn_confusion_matrix`, `churn_auc_by_segment`, `churn_feature_importance`.
  - `config.CHURN_MODEL` = {"model", "threshold", "name"}; notebook 05 uses it for P(churn) in the retention priority.
- **Runtime and environment:**
  - The notebook takes about 6 minutes. The untuned SVM is wrapped in `CalibratedClassifierCV`, because `SVC(probability=True)` is deprecated in sklearn 1.9.
  - LR uses `l1_ratio` (0 = L2, 1 = L1) with solver saga, because `penalty=` is deprecated since sklearn 1.8.
  - When run through Jupyter/nbconvert on Windows, joblib's background resource tracker may print harmless `KeyError: ...joblib_memmapping_folder...` tracebacks to the console after parallel jobs. They are not in the notebook outputs and do not affect results.

## 11. Module 3: Spend / CLV prediction (notebook 05)

- Target `next_period_spend`, modelled as `log1p(spend)` (right-skewed with many zeros); predictions converted back with `expm1`.
- **Baseline:** predict `revenue_last_90d` (spend in the previous 90 days) as the next 90 days' spend.
- Models: Linear Regression, Ridge, Lasso (scaled, alpha tuned with CV), Gradient Boosting Regressor (optionally XGBRegressor).
- Metrics on the test table, on the original £ scale: RMSE, MAE, R², plus R² on the log scale.
- Discuss Lasso feature selection (zeroed coefficients) and GBR feature importance.
- Optional: a two-part model (P(buy) from Module 2 × spend-given-buy).
- **Integration:** `retention_priority = P(churn) × spend if they buy`, ranked inside the *Retain now* quadrant (high P(churn) and high spend-if-they-buy). Quadrants: Retain now / Reward loyalty / Low-cost win-back / Nurture.
- Save results to `reports/results/clv_results.csv`.

### Findings from notebook 05 (30 Nov 2026, after the 24-hour rule)
- **Process:** every choice (models, cap, tuning score, selection rule, two-part model, quadrant lines) was made on train CV and written in the notebook *before* spend models were scored on test. Known beforehand: summary test numbers (mean spend, churn rate, per segment) from notebooks 02-03. Changed later, after first results were seen: the 24-hour cleaning rule, the retention formula, the interpretation-only one-SE Lasso, the extra row for default GBR in the comparison with the baseline, and descriptive columns.
- **Target:** 67% of train customers spend £0; the top 1% make 40% of spend; max £65,895.
- **Test results** (train CV R² log in brackets):

  | Model | MAE £ | R² £ | R² log | Spearman | Predicted / actual total |
  |---|---|---|---|---|---|
  | **Spend of last 90 days (baseline)** | 387 | 0.61 | -0.03 | 0.484 | 0.69 |
  | Linear / Ridge / Lasso (practically identical) | 429 | 0.33 | 0.277 (0.367) | 0.554 | 0.25 |
  | Gradient Boosting, default | 390 | **0.62** | 0.277 (0.376) | 0.568 | 0.29 |
  | Gradient Boosting, tuned = **chosen by the pre-set rule** (highest CV R² log) | 419 | 0.28 | 0.278 (0.388) | 0.568 | 0.21 |
  | **Two-part model** (P(buy) × spend if they buy) | **366** | 0.47 | 0.02 (-0.40) | 0.563 | 0.61 |

- **No model is clearly better than the baseline in pounds.** Tuned GBR: MAE +32 [−1, 69], R² −0.33 [−0.48, −0.01] (worse). Two-part: MAE −21 [−46, +7] (not clear). Default GBR: R² +0.01 [−0.17, 0.27], MAE +4 [−26, 31] (tie). **The models rank better:** Spearman +0.08 (intervals above 0) for all three. Do not claim that ML predicts the amount better.
- **Pound metrics are fragile** (wholesalers): removing 1,330 lines moved the default GBR train R² £ from 0.60 to 0.42.
- Tuning on the log scale made pounds worse than the default GBR (both on CV and on test). The rule was kept, not changed after seeing results.
- **Cap:** predictions are capped at the largest train spend. Uncapped Ridge has CV R² -0.22, and customer 14911 (233 orders) causes 50% of the squared error (predicted £142,616, actual £30,316).
- Log models are biased low (`expm1` of an average log, 67% zeros); smearing factor 1.24 is used only in the two-part model.
- Lasso: best alpha is at the weakest grid value (0 of 17 coefficients are 0). One-standard-error Lasso zeroes 8 of 17 (incl. `recency_days`, `mean_interpurchase_days`); biggest: `frequency_last_90d`, `frequency`, `monetary`. GBR permutation importance: `revenue_last_90d` > `mean_interpurchase_days` > `recency_days` > `monetary` > `frequency`. Correlated inputs: the two do not agree.
- **Retention priority, ADOPTED 30 Nov 2026 (Salman's go-ahead; Hassam should confirm):** `P(churn) × spend_if_buy` inside the *Retain now* quadrant: **1,060 customers (20%), 69% actually churn (57% overall)**, median past spend £1,062 (£775 overall), 53% At-risk and 40% Lost. Quadrants: Retain now 20%, Reward loyalty 27%, Low-cost win-back 45%, Nurture 7%. Priority order inside it: first quarter 71% churn, median past spend £1,865.
  - Why the original `P(churn) × predicted_spend` was replaced: rank correlation of its factors is -0.99, its top 10% has 8% churn and 93% Champions, and its value line is £2.84.
  - Honest limits: as a ranking of *everybody*, the adopted score is no better than chance at finding churners (58% vs 57%; 302 churners vs 299 expected). No offer data exist, so no claim that contacting the list pays off. The decision was taken after first results were known.
- Outputs: `clv_cv_results`, `clv_results`, `clv_differences_vs_baseline`, `clv_calibration`, `clv_lasso_coefficients`, `clv_permutation_importance`, `retention_top10_comparison`, `retention_quadrants`, `retention_now_top50`; figures `clv_*` (6).

## 12. Module 4: Recommender (dropped)

Decided on 30 Nov 2026: the recommender is **not** part of the project. Do not build it or suggest it.
Section number kept so that references to later sections stay correct.

---

## 13. Paper / report plan

**Sections:** Title, Abstract, Introduction, Related Work, Dataset & Preprocessing, Methodology (time split + 3 modules), Experiments & Results, Discussion (integration + business use), Limitations, Conclusion, References.

**Planned intro figures** (conceptual, no fake data):
1. **Figure 1: System overview.** Transaction data + cleaning, then the time-based split, then the customer table (X features / y targets), then the three modules. Churn is on top, segmentation in the middle, CLV at the bottom, and segment-label arrows run from Module 1 to Modules 2 and 3. All three feed a "Decisions" box. *Drafted (matplotlib).*
2. **Figure 2: Leakage-free time split.** A timeline from Dec 2009 to Dec 2011 with observation and holdout windows and the cutoff line. Three illustrative customers (regular, lapsed, new) show how R, F, M come from before the cutoff and the churn/spend labels from after. Optionally, a strip showing a random split mixing past and future.
3. **Figure 3: Decision framework.** A 2×2 quadrant of churn probability (Module 2) vs spend if they buy (Module 3, two-part model): *Retain now* (high risk, high value), *Reward loyalty*, *Low-cost win-back*, *Nurture / upsell*. Segment (Module 1) tailors the message.

**Figure style rules:**
- Same colour per module everywhere: Segmentation `#2a78d6` (blue), Churn `#eb6834` (orange), CLV `#1baf7a` (green). Neutral grey for everything else.
- Sans font (Liberation Sans / Arial), 6–8 pt at final size, PNG at 300 dpi + PDF.
- Text in dark ink, not in the series colour.
- Save into `reports/figures/` as `figXX_short_name.png`.

**Results figures to produce:** cleaning row-count table, EDA plots, elbow/silhouette, PCA and t-SNE cluster plots, segment profile table, ROC and PR curves (all models), confusion matrix (best model), feature importance, CLV predicted-vs-actual scatter, model comparison tables per module.

**References used in the proposal (IEEE style):**
1. D. Chen, S. L. Sain and K. Guo, "Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining," *J. Database Marketing & Customer Strategy Management*, vol. 19, pp. 197–208, 2012.
2. D. Chen, "Online Retail II," UCI Machine Learning Repository, 2019. https://doi.org/10.24432/C5CG6D
3. W. Verbeke, K. Dejaeger, D. Martens, J. Hur and B. Baesens, "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach," *European J. Operational Research*, vol. 218, no. 1, pp. 211–229, 2012.
4. P. S. Fader, B. G. S. Hardie and K. L. Lee, "RFM and CLV: Using iso-value curves for customer base analysis," *J. Marketing Research*, vol. 42, no. 4, pp. 415–430, 2005.
5. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.

---

## 14. Timeline (5 weeks) and work split

| Week | Work | Owner (proposed, change if needed) |
|---|---|---|
| 1 | Download data, `cleaning.py` + 01, `features.py` + 02 | **Both together** (everything depends on this) |
| 2 | Module 1 Segmentation (03) | Muhammad Hassam |
| 3 | Module 2 Churn (04) | Muhammad Hassam |
| 4 | Module 3 CLV (05) + integration quadrant; recommender dropped | Muhammad Salman Saeed |
| 5 | Final report, figures, slides, buffer | Both |

Salman also owns `src/` maintenance and `evaluation.py`.

---

## 15. Coding conventions (for us and for Claude Code)

- Windows machine; the project is at `D:\customer-intelligence\`. Use `pathlib` paths from `config.py` and never hard-code `D:\...`.
- **Python environment:** always use the project venv, `.venv\Scripts\python.exe` (Python 3.14, packages from `requirements.txt`). Do **not** use the bare `python` on PATH: on Salman's PC that is the MSYS2 Python (`C:\msys64\ucrt64\bin\python.exe`), which has none of the packages. Start Jupyter with `.venv\Scripts\python -m jupyter notebook`.
- **Never type a date or file path inside a notebook. Import it from `config`.**
- Reusable logic goes in `src/`; notebooks stay thin (call functions, show tables and plots, write short markdown explanations).
- Use sklearn `Pipeline` for scaling + model, so scaling never sees test data.
- `random_state=config.RANDOM_STATE` on every model and split.
- Save every figure with `plt.savefig(config.FIGURES_DIR / "name.png", dpi=300, bbox_inches="tight")`.
- Save every metric table as CSV in `config.RESULTS_DIR`.
- Keep code simple and well commented. **We are students and must be able to explain every line in the viva.** Prefer clear code over clever code, and explain new concepts briefly when introducing them.
- Before adding a new library, ask (keep `requirements.txt` small).
- **Git commits:** never add a `Co-Authored-By: Claude …` line (or any Claude/AI attribution) to commit messages or PR descriptions. Commits are authored by the group members only.
- After finishing a step, update the status checklist in Section 3.

---

## 16. Viva / interview questions to be ready for

- **Why a time-based split?** It prevents leakage: features are from the past only and labels from the future only, which mirrors real deployment.
- **Why two cutoffs?** Train and test come from different time periods, so the test score reflects true future performance.
- **How is churn defined?** No purchase in the 90 days after the cutoff, for customers who bought at least once before it. It is a business definition, because there is no "cancel subscription" event in retail.
- **Why log-transform spend?** It is heavily right-skewed with many zeros, and `log1p` stabilises variance for linear models.
- **Why was t-SNE not used for clustering?** It distorts global distances and densities. It is only for visualisation.
- **Class imbalance?** Class weights / `scale_pos_weight`, judged with PR-AUC and F1 rather than accuracy.
- **Why Ridge/Lasso?** Regularisation handles correlated RFM features, and Lasso also performs feature selection.
- **Limitations:** no demographic data, many wholesalers (very large orders), a cutoff date choice that affects labels, a single retailer (generalisation).
- **How do the modules connect?** Segment labels feed churn and CLV, and P(churn) × spend if they buy ranks the customers in the *Retain now* quadrant (high risk and high value).

---

## 17. Dashboard (`app/`, Streamlit)

- **Library:** Streamlit 1.67.0, approved by Salman on 30 Nov 2026 (tell Hassam). It is in `app/requirements.txt` with exact versions, **not** in the main `requirements.txt`. Streamlit Community Cloud reads the requirements file next to the app first, so the server does not install Jupyter, scikit-learn or XGBoost.
- **Start locally (from the project folder):** `.venv\Scripts\python -m streamlit run app\app.py`.
- **Predict section** (menu sections "Predict", "Results of the notebooks", "About"): "All three models" (default), "Segment" (only R, F, M; shows the distance to each K-means centre), "Churn", "Spend" (two-part, spend if they buy, the log-spend model notebook 05 selected, and the last-90-days baseline) and "From order data". The forms share `app/forms.py`.
- **"From order data"** accepts raw order lines (CSV, original column names or ours, max 50 MB / 1,000,000 lines) and runs `src/cleaning.py` + `src/features.py` (notebooks 01 and 02) up to a chosen date, then all models (`scoring.score_order_lines`). `app/data/sample_orders.csv` = all raw lines before 1 Sep 2011 of 40 real customers (10 per segment, CC BY 4.0). **Checked:** for these 40 the app reproduces every notebook-02 feature, the segment, P(churn), spend if they buy and the group exactly. A file without cancellations before the date gets cancel_rate 0. Inputs outside the training range are named in a warning (e.g. histories longer than the 546 days a training customer could have).
- **The prediction pages run the three saved models** (`app/scoring.py`). The user types 10 details (days since first/last order, orders, spend, orders/spend in the last 90 days, products, items, cancelled orders, UK); the other inputs and the segment are derived with the same formulas as `src/features.py`. `check_details()` blocks impossible combinations; inputs outside the training range give a warning. Expected spend = two-part model (1 − P(churn)) × spend if they buy. A CSV upload scores many customers (max 10,000 rows, 5 MB).
- **Checked against the notebooks:** with the notebook's own inputs, `predict()` reproduces segment, P(churn), spend if they buy, priority and group exactly for all 5,222 test customers. From typed-in details (rebuilt from the table), P(churn) differs by at most 0.017 (rounding of items/cancellations and `mean_interpurchase_days` in whole days) and 99.98% keep the same group; all 5,222 pass the input checks.
- **Files:** `app/data/customers.parquet`, `meta.json` (dates, threshold, value line, training ranges, example customers, sample info), `sample_orders.csv` and `app/models/*.joblib` (copies of the three models, 1.2 MB), all written by `app/export_data.py`. Tables and figures are read from `reports/`. **After any re-run of notebooks 01-05, run `export_data.py` again** and commit `app/data` and `app/models`, otherwise the app uses old models and numbers. The models need exactly scikit-learn 1.9.1 / xgboost 3.4.1 (pinned in `app/requirements.txt`); Python 3.14 on the server.
- **Result pages:** Overview, Segments, Churn model (with a threshold slider), Spend model, Retain now (filters + CSV download), Customer lookup, About and limits.
- **Keep the honest statements:** snapshot of 1 Sep 2011 (not live), churn probabilities too high, XGBoost not clearly better than LR, no spend model clearly better than the baseline in pounds, no data on offers, design choices not made blind.
- **Numbers come from the data files,** not typed into the pages. The page text was checked against the notebooks on 30 Nov 2026.
- **Deploy (Streamlit Community Cloud, share.streamlit.io):** sign in with GitHub → Create app → repo `SalmanSaeed-1/customer-intelligence`, branch `main`, file `app/app.py` → Advanced settings → Python 3.14 → Deploy. The Python version cannot be changed later without deleting the app. If a page shows an `ImportError` right after an update, use "Reboot app". Free apps go to sleep without visitors: open the link before the viva.
- Tested: every page in the project environment and in a clean environment with only `app/requirements.txt` and the committed files (Windows). Not tested on the Streamlit server itself.
