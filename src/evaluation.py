"""Shared helpers for figures and metric tables (used by every notebook).

    set_plot_style() -> one consistent look for all figures (fonts, sizes, axes)
    save_fig()       -> save a figure to reports/figures as PNG (300 dpi) + PDF
    save_table()     -> save a table to reports/results as CSV

Classification (Module 2):
    classification_metrics() -> ROC-AUC, PR-AUC, precision, recall, F1, ... for one set of predictions
    choose_threshold()       -> a probability cut-off chosen on TRAIN predictions (max F1 or Youden's J)
    bootstrap_auc_ci()       -> 95% confidence interval of a test ROC-AUC
    bootstrap_auc_difference() -> 95% interval of the ROC-AUC difference between two models
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src import config


def set_plot_style():
    """Apply the project figure style (CLAUDE.md Section 13) to every plot that follows.

    Sans font at 7-9 pt, dark text, light grey axes, no top/right frame lines,
    and a faint horizontal grid drawn behind the data.
    """
    ink = config.COLORS["ink"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#b3b3b3",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,     # grid behind bars/lines, not on top
        "figure.dpi": 120,          # on-screen size in the notebook
        "savefig.dpi": 300,
        "pdf.fonttype": 42,         # embed real (editable) fonts in PDFs
    })


def save_fig(fig, name):
    """Save `fig` as reports/figures/<name>.png (300 dpi) and <name>.pdf."""
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def save_table(df, name, index=False):
    """Save a DataFrame as reports/results/<name>.csv and return the file path."""
    path = config.RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


# ---------------------------------------------------------------------------
# Classification metrics (Module 2: churn)
# ---------------------------------------------------------------------------
def classification_metrics(y_true, prob, threshold=0.5):
    """All churn metrics for one model on one table.

    `prob` is the predicted probability of churn (class 1). The two AUCs use the probabilities
    directly (they judge the RANKING of customers); the other metrics need yes/no predictions,
    so `prob >= threshold` is used.
        roc_auc     - chance that a random churner gets a higher score than a random non-churner
        pr_auc      - average precision over all thresholds (a random model scores the churn rate)
        precision   - of the customers we flag as churners, the share that really churn
        recall      - of the real churners, the share we flag
        specificity - of the real non-churners (buyers), the share we correctly leave alone
    """
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "specificity": recall_score(y_true, pred, pos_label=0),
        "f1": f1_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "flagged_share": pred.mean(),          # share of customers predicted to churn
    }


def choose_threshold(y_true, prob, rule="f1"):
    """Pick a probability cut-off from (out-of-fold) TRAIN predictions.

    rule="f1"     - the threshold with the highest F1 for the churn class
    rule="youden" - the threshold with the highest Youden's J = recall + specificity - 1
                    (the ROC point furthest above the diagonal). Recall and specificity do not
                    depend on the churn rate, so this rule is less affected when the churn rate
                    changes between train and test.
    """
    y_true = np.asarray(y_true)
    if rule == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, prob)
        return float(thresholds[np.argmax(tpr - fpr)])
    candidates = np.linspace(0.01, 0.99, 99)
    f1s = [f1_score(y_true, np.asarray(prob) >= t) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def bootstrap_auc_ci(y_true, prob, n_boot=1000, seed=config.RANDOM_STATE):
    """95% confidence interval of ROC-AUC: resample the customers with replacement n_boot times."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        aucs.append(roc_auc_score(y_true[idx], prob[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def bootstrap_auc_difference(y_true, prob_a, prob_b, n_boot=1000, seed=config.RANDOM_STATE):
    """ROC-AUC of model A minus model B, with a 95% interval from the SAME resamples for both
    (a "paired" bootstrap). If the interval contains 0, the test set cannot tell them apart."""
    y_true, prob_a, prob_b = np.asarray(y_true), np.asarray(prob_a), np.asarray(prob_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(roc_auc_score(y_true[idx], prob_a[idx]) - roc_auc_score(y_true[idx], prob_b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b), low, high
