"""Shared modelling code for notebook 04 (churn) and notebook 05 (spend).

    FEATURES                 -> the model input columns (13 features + segment)
    make_preprocessor()      -> log1p + scale the skewed columns, scale the rest, one-hot the segment
    with_preprocessor(model) -> preprocessor + model in one sklearn Pipeline
    make_cv()                -> StratifiedKFold(5) used for every cross-validation on the train table
    churn_models()           -> the untuned comparison classifiers (Module 2)
    tune_logistic(X, y)      -> grid search for Logistic Regression, one-standard-error rule (Module 2)
    tune_xgboost(X, y)       -> random search for XGBoost (Module 2)
    make_spend_cv()          -> the same 5-fold CV for the spend models (Module 3)
    tune_ridge / tune_lasso / tune_gbr -> tuning on log1p(spend) (Module 3)
    to_pounds()              -> log predictions back to pounds, with a cap (Module 3)
    smearing_factor()        -> correction when averages are taken on the log scale (Module 3)
    oof_two_part()           -> out-of-fold P(buy) and spend-if-they-buy on train (Module 3)

Every model is wrapped in a Pipeline together with the preprocessor. So the scaler and the
encoder are refit inside every cross-validation fold and never see the rows they are scored on,
and the test table is only ever passed to .predict / .predict_proba.
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.segmentation import SEGMENT_NAMES

# ---------------------------------------------------------------------------
# Which columns go into the models
# ---------------------------------------------------------------------------
# Counts, days and £ amounts: all >= 0 and right-skewed, so they get log1p before scaling.
LOG_FEATURES = ["recency_days", "frequency", "monetary", "tenure_days", "avg_order_value",
                "n_unique_products", "avg_basket_size", "mean_interpurchase_days",
                "revenue_last_90d", "frequency_last_90d"]
# Flags (0/1) and a rate between 0 and 1: no log needed.
PLAIN_FEATURES = ["is_single_order", "is_uk", "cancel_rate"]
# The segment name from Module 1 (notebook 03).
CATEGORICAL_FEATURES = ["segment"]

FEATURES = LOG_FEATURES + PLAIN_FEATURES + CATEGORICAL_FEATURES
TARGETS = ["churned", "next_period_spend"]
# A target must never be used as an input (next_period_spend == 0 is exactly churned == 1).
assert not set(TARGETS) & set(FEATURES)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def make_preprocessor(categorical=True):
    """ColumnTransformer that turns the feature columns into numbers a model can use.

    - LOG_FEATURES:   log1p, then StandardScaler (mean 0, std 1)
    - PLAIN_FEATURES: StandardScaler only
    - segment:        one-hot encoding (one 0/1 column per segment name)
    Scaling matters for Logistic Regression and SVM; trees ignore it, but it does no harm,
    so all models share the same preprocessing. `categorical=False` leaves out the segment
    (used to check how much the segment feature adds).
    """
    parts = [
        ("log_scale", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), LOG_FEATURES),
        ("scale", StandardScaler(), PLAIN_FEATURES),
    ]
    if categorical:
        parts.append(("onehot", OneHotEncoder(categories=[SEGMENT_NAMES], handle_unknown="ignore"),
                      CATEGORICAL_FEATURES))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def with_preprocessor(model, categorical=True):
    """Pipeline: preprocessing, then `model`."""
    return Pipeline([("prep", make_preprocessor(categorical)), ("model", model)])


def make_cv():
    """5-fold stratified CV (each fold keeps the train churn rate), shuffled with the project seed."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Module 2: churn classifiers
# ---------------------------------------------------------------------------
def churn_models():
    """The comparison classifiers with (mostly) default settings, each inside a Pipeline.

    SVC has no probabilities of its own; CalibratedClassifierCV fits it and then learns a
    mapping from its scores to probabilities (Platt scaling), which is what the old
    SVC(probability=True) did.
    """
    seed = config.RANDOM_STATE
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "XGBoost": XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1),
        "SVM (RBF)": CalibratedClassifierCV(SVC(random_state=seed), ensemble=False),
    }
    return {name: with_preprocessor(model) for name, model in models.items()}


def simplest_within_one_se(cv_results):
    """The "one-standard-error rule" for choosing C (used as GridSearchCV's `refit`).

    Take the best mean CV score and its standard error (std over the 5 folds / sqrt(5)).
    Every setting whose score is within one standard error of the best is "as good as the best"
    given the noise of CV. Among those, return the SIMPLEST one: the smallest C, i.e. the
    strongest penalty. Returns the row number of that setting in cv_results.
    """
    scores = np.asarray(cv_results["mean_test_score"])
    std_errors = np.asarray(cv_results["std_test_score"]) / np.sqrt(make_cv().get_n_splits())
    best = int(np.argmax(scores))
    good_enough = np.flatnonzero(scores >= scores[best] - std_errors[best])
    c_values = np.asarray(cv_results["param_model__C"], dtype=float)
    return int(good_enough[np.argmin(c_values[good_enough])])


def tune_logistic(X, y):
    """Grid search for Logistic Regression, scored by ROC-AUC with 5-fold CV on the train table.

    C           - inverse regularisation strength (small C = strong penalty = simpler model)
    l1_ratio    - 0 = L2 (ridge) penalty, 1 = L1 (lasso) penalty, which can set coefficients to 0
    class_weight- None, or "balanced" (errors on the rarer class cost more)
    The final setting is picked with the one-standard-error rule (simplest_within_one_se), not
    simply the highest CV score: with weak regularisation, the correlated features (monetary
    ~ frequency x avg_order_value) get large coefficients of opposite sign that mean nothing.
    """
    model = with_preprocessor(LogisticRegression(solver="saga", max_iter=5000,
                                                 random_state=config.RANDOM_STATE))
    grid = {
        "model__C": np.logspace(-3, 2, 6),        # 0.001, 0.01, 0.1, 1, 10, 100
        "model__l1_ratio": [0.0, 1.0],
        "model__class_weight": [None, "balanced"],
    }
    search = GridSearchCV(model, grid, cv=make_cv(), scoring="roc_auc", n_jobs=-1,
                          refit=simplest_within_one_se)
    return search.fit(X, y)


def tune_xgboost(X, y, n_iter=40):
    """Random search for XGBoost, scored by ROC-AUC with 5-fold CV on the train table.

    Instead of trying every combination (too many), RandomizedSearchCV tries `n_iter` random
    combinations drawn from the ranges below.
    n_estimators     - number of trees
    max_depth        - depth of each tree (deeper = more complex interactions)
    learning_rate    - how much each new tree corrects the previous ones
    subsample        - share of customers each tree sees (randomness against overfitting)
    colsample_bytree - share of features each tree sees
    min_child_weight - minimum (weighted) number of customers in a leaf
    reg_lambda       - L2 penalty on the leaf values
    scale_pos_weight - weight of the churn class (1 = none; 0.5 ~ "balanced" here, because
                       churners are the majority in the train table)
    """
    model = with_preprocessor(XGBClassifier(random_state=config.RANDOM_STATE, eval_metric="logloss", n_jobs=1))
    neg_over_pos = (y == 0).sum() / (y == 1).sum()
    distributions = {
        "model__n_estimators": randint(100, 600),
        "model__max_depth": randint(2, 7),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__subsample": uniform(0.6, 0.4),          # 0.6 to 1.0
        "model__colsample_bytree": uniform(0.5, 0.5),   # 0.5 to 1.0
        "model__min_child_weight": randint(1, 20),
        "model__reg_lambda": loguniform(0.1, 20),
        "model__scale_pos_weight": [1.0, neg_over_pos],
    }
    search = RandomizedSearchCV(model, distributions, n_iter=n_iter, cv=make_cv(), scoring="roc_auc",
                                random_state=config.RANDOM_STATE, n_jobs=-1)
    return search.fit(X, y)


# ---------------------------------------------------------------------------
# Module 3: spend models
# ---------------------------------------------------------------------------
def make_spend_cv(X, churned):
    """The 5 CV folds for the spend models, as a list of (train rows, validation rows).

    Stratified by `churned`, so every fold has the same share of zero spenders.
    """
    return list(make_cv().split(X, churned))


def tune_ridge(X, y_log, cv):
    """Ridge regression (L2 penalty): try 13 penalty strengths, scored by squared error on log1p(spend)."""
    grid = {"model__alpha": np.logspace(-2, 4, 13)}
    return GridSearchCV(with_preprocessor(Ridge()), grid, cv=cv, scoring="neg_mean_squared_error",
                        n_jobs=-1).fit(X, y_log)


def tune_lasso(X, y_log, cv):
    """Lasso regression (L1 penalty, can set coefficients to exactly 0): try 13 penalty strengths."""
    grid = {"model__alpha": np.logspace(-4, 0, 13)}
    return GridSearchCV(with_preprocessor(Lasso(max_iter=50000)), grid, cv=cv,
                        scoring="neg_mean_squared_error", n_jobs=-1).fit(X, y_log)


def tune_gbr(X, y_log, cv, n_iter=30):
    """Gradient Boosting Regressor: 30 random settings, scored by squared error on log1p(spend)."""
    model = with_preprocessor(GradientBoostingRegressor(random_state=config.RANDOM_STATE))
    distributions = {
        "model__n_estimators": randint(100, 500),
        "model__max_depth": randint(2, 5),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__subsample": uniform(0.6, 0.4),
        "model__min_samples_leaf": randint(5, 60),
    }
    return RandomizedSearchCV(model, distributions, n_iter=n_iter, cv=cv, scoring="neg_mean_squared_error",
                              random_state=config.RANDOM_STATE, n_jobs=-1).fit(X, y_log)


def to_pounds(log_pred, cap=None):
    """Turn predictions of log1p(spend) back into pounds with expm1 (never below 0).

    `cap` = the largest spend seen in TRAIN. Without it, a linear model that extrapolates a little
    on the log scale can predict an absurd amount in pounds, because expm1 grows so fast.
    """
    pounds = np.expm1(np.clip(log_pred, 0, None))
    return pounds if cap is None else np.minimum(pounds, cap)


def smearing_factor(y, log_pred):
    """Duan's smearing factor: the mean of exp(residual) on the log scale (about 1.2 here).

    exp(mean of log values) is below the mean of the values (it is nearer the median), so
    predictions made on the log scale are too low on average. Multiplying by this factor
    corrects that. `y` must be > 0 (buyers only).
    """
    return float(np.mean(np.exp(np.log(np.asarray(y)) - log_pred)))


def oof_two_part(churn_model, spend_model, X, y, churned, cv):
    """Out-of-fold predictions of the two parts on the TRAIN table.

    For every fold: fit both models on the other 4 folds (the spend model on buyers only),
    then predict the held-out customers. Returns P(buy) and E[spend | buy] in pounds.
    """
    p_buy, spend_if_buy = np.zeros(len(y)), np.zeros(len(y))
    y = np.asarray(y)
    for fit_rows, held_out in cv:
        churn_fold = clone(churn_model).fit(X.iloc[fit_rows], np.asarray(churned)[fit_rows])
        p_buy[held_out] = 1 - churn_fold.predict_proba(X.iloc[held_out])[:, 1]
        buyers = fit_rows[y[fit_rows] > 0]
        spend_fold = clone(spend_model).fit(X.iloc[buyers], np.log(y[buyers]))
        smear = smearing_factor(y[buyers], spend_fold.predict(X.iloc[buyers]))
        spend_if_buy[held_out] = np.minimum(np.exp(spend_fold.predict(X.iloc[held_out])) * smear, y[fit_rows].max())
    return p_buy, spend_if_buy
