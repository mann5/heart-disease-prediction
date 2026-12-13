"""Reproduce the training-only (Train-CV) figures quoted in the docs, using the 242 training patients only.

The 61 test patients are split off first, with the original project's stratified 80/20 split
(random_state=42), and are never used here: not for fitting, preprocessing, model comparison or the
threshold sweep. Scaling (for Logistic Regression and the neural network) is fitted inside each
training fold through a Pipeline.

What it computes
1. Model comparison: the four original models (src/models.py settings) on the SAME 10x5 folds as
   scripts/tune_model.py (RepeatedStratifiedKFold, n_splits=5, n_repeats=10, random_state=42).
   Per model: every fold's ROC-AUC, the mean and SD of those 50 values ("mean of folds"), and the
   ROC-AUC of each repeat's pooled out-of-fold predictions averaged over the repeats ("pooled
   out-of-fold"). These are two different numbers and are reported separately.
2. Random Forest vs Logistic Regression fold by fold (wins, losses, ties, mean difference).
3. The served Random Forest settings on a single stratified 5-fold split (shuffle, random_state=42),
   the split used by scripts/evaluate_model.py: fold ROC-AUCs, mean and SD of folds, pooled ROC-AUC.
4. Threshold sweep 0.30-0.50 for the served settings: 10x5 (metrics on each repeat's pooled
   out-of-fold predictions, averaged over repeats, as in tune_model.py) and the single 5-fold split.
5. Share of extreme scores (<= 2% or >= 98%) for patients the model has not seen (Train-CV, single
   5-fold) and, for contrast, for the training patients scored by the fitted model itself.
6. Train-CV breakdown by sex at the 0.40 threshold (single 5-fold), with counts.

The test set appears in one place only: the extreme-score share on the 61 test patients is reported
for comparison with the docs. It is computed from the saved model and never feeds any choice.

Output: reports/audit/audit_metrics.json (no timestamps, so repeated runs give identical files).
Run from the project root (a few minutes):
    python scripts/reproduce_audit_metrics.py
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import DISEASE_CLASS, FEATURES  # noqa: E402

DATA_PATH = ROOT / "data" / "heart.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
OUT_PATH = ROOT / "reports" / "audit" / "audit_metrics.json"

SEED = 42          # original split, fold and model seed (src/config.py RANDOM_STATE)
TEST_SIZE = 0.2    # original 80/20 split (src/config.py TEST_SIZE)
N_SPLITS, N_REPEATS = 5, 10
THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50)
EXTREME_LOW, EXTREME_HIGH = 0.02, 0.98


def load_split():
    """The original stratified 80/20 split. Returns (X_train, y_train, X_test, y_test)."""
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["target"], test_size=TEST_SIZE, random_state=SEED, stratify=df["target"])
    return X_train, y_train, X_test, y_test


def make_models():
    """The four models with the original settings from src/models.py. Models that the original project
    trained on standardised features get a StandardScaler inside a Pipeline, so it is fitted per fold."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, solver="lbfgs", random_state=SEED)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED),
        "Neural Network": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation="relu", solver="adam",
                                            max_iter=1000, random_state=SEED)),
    }


def repeated_folds(X, y):
    """Same 50 folds as scripts/tune_model.py (positions within the 242 training patients)."""
    return list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(X, y))


def single_folds(X, y):
    """Same single 5-fold split as scripts/evaluate_model.py."""
    return list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y))


def disease(y):
    return (np.asarray(y) == DISEASE_CLASS).astype(int)


def out_of_fold(estimator, X, y, folds):
    """Fit on each fold's training part; return fold ROC-AUCs and out-of-fold disease probabilities
    (one row per repeat: every patient is predicted once per repeat)."""
    y_d = disease(y)
    n_repeats = len(folds) // N_SPLITS
    oof = np.full((n_repeats, len(y)), np.nan)
    fold_auc = []
    for i, (tr, va) in enumerate(folds):
        model = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        col = list(model.classes_).index(DISEASE_CLASS)
        p = model.predict_proba(X.iloc[va])[:, col]
        oof[i // N_SPLITS, va] = p
        fold_auc.append(roc_auc_score(y_d[va], p))
    assert not np.isnan(oof).any()
    return np.array(fold_auc), oof


def at_threshold(y_d, proba, t):
    y_pred = (proba >= t).astype(int)
    return {"accuracy": accuracy_score(y_d, y_pred), "precision": precision_score(y_d, y_pred, zero_division=0),
            "recall": recall_score(y_d, y_pred), "f1": f1_score(y_d, y_pred),
            "specificity": recall_score(1 - y_d, 1 - y_pred)}


def describe(est):
    """JSON-safe description of an estimator or pipeline: step names and the final model's parameters."""
    steps = [s for _, s in est.steps] if hasattr(est, "steps") else [est]
    safe = {k: (list(v) if isinstance(v, tuple) else v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in steps[-1].get_params().items()}
    return {"steps": [type(s).__name__ for s in steps], "params": safe}


def r(x, d=4):
    return round(float(x), d)


def auc_summary(fold_auc, oof, y_d):
    pooled = [roc_auc_score(y_d, p) for p in oof]
    return {"mean_of_folds_roc_auc": r(np.mean(fold_auc)), "sd_of_folds_roc_auc": r(np.std(fold_auc)),
            "min_fold_roc_auc": r(np.min(fold_auc)), "max_fold_roc_auc": r(np.max(fold_auc)),
            "pooled_oof_roc_auc_mean_over_repeats": r(np.mean(pooled)),
            "pooled_oof_roc_auc_per_repeat": [r(a) for a in pooled]}


def sweep(y_d, oof):
    """Threshold metrics on each repeat's pooled out-of-fold predictions, averaged over repeats."""
    return {f"{t:.2f}": {k: r(v) for k, v in pd.DataFrame([at_threshold(y_d, p, t) for p in oof]).mean().items()}
            for t in THRESHOLDS}


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    X_train, y_train, X_test, y_test = load_split()
    train_index = sorted(int(i) for i in X_train.index)
    X, y = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    y_d = disease(y)
    rep, single = repeated_folds(X, y), single_folds(X, y)

    # 1-2. Model comparison on identical 10x5 folds.
    comparison, fold_aucs, oofs = {}, {}, {}
    for name, est in make_models().items():
        fa, oof = out_of_fold(est, X, y, rep)
        fold_aucs[name], oofs[name] = fa, oof
        comparison[name] = {**auc_summary(fa, oof, y_d), "fold_roc_auc": [r(a) for a in fa]}
    diff = fold_aucs["Random Forest"] - fold_aucs["Logistic Regression"]
    rf_vs_lr = {"folds": len(diff), "rf_higher": int((diff > 0).sum()), "lr_higher": int((diff < 0).sum()),
                "ties": int((diff == 0).sum()), "mean_difference_rf_minus_lr": r(diff.mean())}

    # 3-4. Served Random Forest settings: single 5-fold split and threshold sweeps.
    rf = make_models()["Random Forest"]
    served = joblib.load(MODEL_PATH)
    assert {k: served.get_params()[k] for k in ("n_estimators", "max_depth", "random_state")} == \
        {"n_estimators": 100, "max_depth": 10, "random_state": SEED}
    s_fa, s_oof = out_of_fold(rf, X, y, single)
    r_fa, r_oof = fold_aucs["Random Forest"], oofs["Random Forest"]

    # 5. Extreme scores. Train-CV: unseen patients. Training patients: scored by the fitted served model.
    def extreme(p):
        p = np.asarray(p)
        m = (p <= EXTREME_LOW) | (p >= EXTREME_HIGH)
        return {"count": int(m.sum()), "patients": int(len(p)), "share": r(m.mean())}
    col = list(served.classes_).index(DISEASE_CLASS)

    # 6. Sex breakdown, single 5-fold Train-CV at 0.40.
    by_sex = {}
    for code, name in ((1, "male"), (0, "female")):
        m = X["sex"].to_numpy() == code
        yp = (s_oof[0][m] >= 0.40).astype(int)
        yt = y_d[m]
        by_sex[name] = {"patients": int(m.sum()), "with_disease": int(yt.sum()), "without_disease": int((1 - yt).sum()),
                        "true_positive": int(((yp == 1) & (yt == 1)).sum()), "false_negative": int(((yp == 0) & (yt == 1)).sum()),
                        "true_negative": int(((yp == 0) & (yt == 0)).sum()), "false_positive": int(((yp == 1) & (yt == 0)).sum()),
                        "roc_auc": r(roc_auc_score(yt, s_oof[0][m])), **{k: r(v) for k, v in at_threshold(yt, s_oof[0][m], 0.40).items()}}

    result = {
        "description": "Train-CV figures on the 242 training patients only; see the docstring of "
                       "scripts/reproduce_audit_metrics.py",
        "configuration": {
            "data_file": "data/heart.csv", "split": "stratified train_test_split",
            "test_size": TEST_SIZE, "split_random_state": SEED,
            "repeated_cv": {"type": "RepeatedStratifiedKFold", "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
                            "random_state": SEED, "same_folds_as": "scripts/tune_model.py"},
            "single_cv": {"type": "StratifiedKFold", "n_splits": N_SPLITS, "shuffle": True, "random_state": SEED,
                          "same_folds_as": "scripts/evaluate_model.py"},
            "positive_class": f"heart disease (target == {DISEASE_CLASS})",
            "preprocessing": "StandardScaler inside a Pipeline for Logistic Regression and Neural Network "
                             "(fitted on each training fold only); none for the tree models",
            "models": {name: describe(est) for name, est in make_models().items()},
            "thresholds": list(THRESHOLDS),
        },
        "dataset": {"patients": int(len(X_train) + len(X_test)), "train": int(len(X_train)), "test": int(len(X_test)),
                    "train_disease": int(y_d.sum()), "train_index": train_index,
                    "test_used_for_fitting_or_selection": False},
        "definitions": {
            "mean_of_folds_roc_auc": "mean of the ROC-AUC computed separately on each validation fold",
            "sd_of_folds_roc_auc": "population SD (ddof=0) of those fold ROC-AUCs",
            "pooled_oof_roc_auc": "ROC-AUC of all out-of-fold predictions of one repeat scored together; "
                                  "for 10x5 CV averaged over the 10 repeats",
        },
        "model_comparison_10x5": comparison,
        "random_forest_vs_logistic_regression_10x5": rf_vs_lr,
        "served_rf_single_5fold": {**{k: v for k, v in auc_summary(s_fa, s_oof, y_d).items()
                                      if k not in ("pooled_oof_roc_auc_per_repeat", "pooled_oof_roc_auc_mean_over_repeats")},
                                   "pooled_oof_roc_auc": r(roc_auc_score(y_d, s_oof[0])),
                                   "fold_roc_auc": [r(a) for a in s_fa]},
        "served_rf_10x5_fold_spread": {k: v for k, v in auc_summary(r_fa, r_oof, y_d).items()
                                       if k != "pooled_oof_roc_auc_per_repeat"},
        "threshold_sweep": {"train_cv_10x5_mean_over_repeats": sweep(y_d, r_oof),
                            "train_cv_single_5fold": sweep(y_d, s_oof)},
        "extreme_scores": {"definition": f"probability <= {EXTREME_LOW} or >= {EXTREME_HIGH}",
                           "train_cv_single_5fold_unseen": extreme(s_oof[0]),
                           "test_saved_model_report_only": extreme(served.predict_proba(X_test)[:, col]),
                           "training_patients_saved_model_seen": extreme(served.predict_proba(X_train)[:, col])},
        "sex_breakdown_train_cv_single_5fold_threshold_0_40": by_sex,
        "reproducibility": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                            "numpy": np.__version__, "pandas": pd.__version__,
                            "deterministic": "all estimators and splits use random_state=42; the file has no timestamps"},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("random_forest_vs_logistic_regression_10x5", "served_rf_single_5fold")}, indent=2))
    for name, c in comparison.items():
        print(f"{name:20s} mean of folds {c['mean_of_folds_roc_auc']:.4f} (SD {c['sd_of_folds_roc_auc']:.4f}) "
              f"pooled OOF {c['pooled_oof_roc_auc_mean_over_repeats']:.4f}")
    print(f"Saved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
