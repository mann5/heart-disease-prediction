"""Re-evaluate the saved Random Forest and write models/model_metadata.json.

Every number in the metadata (and therefore in GET /model-info) is computed here,
from the saved model and data/heart.csv, using the same split as the original
project: stratified 80/20 with random_state=42. "Positive" means heart disease.

Run from the project root:
    python scripts/evaluate_model.py
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import DECISION_THRESHOLD, DISEASE_CLASS  # noqa: E402

DATA_PATH = ROOT / "data" / "heart.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
OUT_PATH = ROOT / "models" / "model_metadata.json"
SEED = 42


def scores(y_true, proba, threshold):
    y_pred = (proba >= threshold).astype(int)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
    }


def _bins(proba, bins):
    """Equal-width bin index (0 .. bins-1) for each probability; 1.0 goes in the top bin."""
    return np.minimum((np.asarray(proba) * bins).astype(int), bins - 1)


def ece(y_true, proba, bins=5):
    """Expected calibration error: average |mean predicted - observed rate| over equal-width bins,
    weighted by the share of patients in each bin."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    idx = _bins(proba, bins)
    return float(sum(abs(proba[idx == b].mean() - y_true[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def reliability(y_true, proba, bins=5):
    """Mean predicted vs observed disease rate in equal-width probability bins, plus ECE."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    idx = _bins(proba, bins)
    table = []
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        pred, obs = float(proba[mask].mean()), float(y_true[mask].mean())
        table.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "patients": int(mask.sum()),
                      "mean_predicted": round(pred, 3), "observed_rate": round(obs, 3)})
    return table, round(ece(y_true, proba, bins), 4)


DECOMPOSITION_BINS = 10


def brier_decomposition(y_true, proba, bins=DECOMPOSITION_BINS):
    """Raw Brier score plus its binned Murphy decomposition.

    brier_score is exact: mean((probability - outcome)^2), the same as sklearn's brier_score_loss.
    The decomposition groups predictions into `bins` equal-width bins and computes
        reliability  = sum_k w_k (mean predicted_k - observed rate_k)^2   (calibration error, lower is better)
        resolution   = sum_k w_k (observed rate_k - overall rate)^2       (separation, higher is better)
        uncertainty  = overall rate * (1 - overall rate)                  (set by the data, not the model)
    where w_k is the share of patients in bin k. Because predictions inside a bin are not all equal,
        brier_score = reliability - resolution + uncertainty + binning_remainder
    and binning_remainder is reported rather than hidden. It shrinks as bins get narrower.
    brier_skill_score = 1 - brier_score / uncertainty: 0 means no better than always predicting the
    overall rate, 1 means perfect.
    """
    y_true, proba = np.asarray(y_true, dtype=float), np.asarray(proba, dtype=float)
    base_rate = y_true.mean()
    idx = _bins(proba, bins)
    rel = res = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            w = mask.mean()
            rel += w * (proba[mask].mean() - y_true[mask].mean()) ** 2
            res += w * (y_true[mask].mean() - base_rate) ** 2
    brier = float(np.mean((proba - y_true) ** 2))
    unc = float(base_rate * (1 - base_rate))
    return {
        "brier_score": brier,
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": unc,
        "binning_remainder": brier - (float(rel) - float(res) + unc),
        "brier_skill_score": 1 - brier / unc if unc > 0 else float("nan"),
    }


def rounded(d, digits=4):
    return {k: round(v, digits) for k, v in d.items()}


def calibrated_oof(model, X, y, cv, method, disease_col):
    """Out-of-fold probabilities from a calibrated copy of the model (calibrator fit inside each fold)."""
    out = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        cal = CalibratedClassifierCV(clone(model), method=method, cv=cv).fit(X.iloc[tr], y.iloc[tr])
        out[te] = cal.predict_proba(X.iloc[te])[:, disease_col]
    return out


def main():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    features = list(model.feature_names_in_)
    disease_col = list(model.classes_).index(DISEASE_CLASS)
    X, y = df[features], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Hold-out test set (the saved model was trained on X_train).
    y_true = (y_test == DISEASE_CLASS).astype(int)
    proba = model.predict_proba(X_test)[:, disease_col]
    y_pred = (proba >= DECISION_THRESHOLD).astype(int)

    # 5-fold cross-validation on all 303 rows: out-of-fold probabilities for every patient.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, disease_col]
    y_all = (y == DISEASE_CLASS).astype(int)
    fold_auc = [roc_auc_score(y_all.iloc[te], oof[te]) for _, te in cv.split(X, y)]

    # Threshold selection must not see test labels: sweep thresholds on 5-fold CV of the
    # 242 training patients only.
    oof_train = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, disease_col]
    y_train_d = (y_train == DISEASE_CLASS).astype(int)

    # Calibration: are the probabilities trustworthy as probabilities? Compared on 5-fold CV of
    # the training split only, so the choice of calibration method never sees test labels.
    calib = {}
    for name, p in [("none", oof_train)] + [
            (m, calibrated_oof(model, X_train, y_train, cv, m, disease_col)) for m in ("sigmoid", "isotonic")]:
        _, ece_value = reliability(y_train_d, p)
        calib[name] = {"brier_score": round(brier_score_loss(y_train_d, p), 4), "ece": ece_value,
                       "roc_auc": round(roc_auc_score(y_train_d, p), 4),
                       "brier_skill_score": round(brier_decomposition(y_train_d, p)["brier_skill_score"], 4)}
    train_table, _ = reliability(y_train_d, oof_train)
    test_table, test_ece = reliability(y_true, proba)

    importance = sorted(zip(features, model.feature_importances_), key=lambda t: -t[1])
    orig_pred = model.predict(X_test)

    metadata = {
        "model_name": "Random Forest",
        "evaluated_on": date.today().isoformat(),
        "sklearn_version": sklearn.__version__,
        "decision_threshold": DECISION_THRESHOLD,
        "metrics": {
            "test_set_size": int(len(y_test)),
            "positive_class": f"heart disease (target == {DISEASE_CLASS})",
            **scores(y_true, proba, DECISION_THRESHOLD),
            "roc_auc": round(roc_auc_score(y_true, proba), 4),
            "brier_score": round(brier_score_loss(y_true, proba), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "cv_roc_auc_mean": round(float(pd.Series(fold_auc).mean()), 4),
            "cv_roc_auc_std": round(float(pd.Series(fold_auc).std(ddof=0)), 4),
            "train_accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
        },
        "cross_validation": {
            "folds": 5,
            "out_of_fold_roc_auc": round(roc_auc_score(y_all, oof), 4),
            "at_threshold": scores(y_all, oof, DECISION_THRESHOLD),
            "threshold_sweep": {f"{t:.2f}": scores(y_all, oof, t) for t in (0.3, 0.35, 0.4, 0.45, 0.5)},
        },
        "threshold_selection": {
            "data": "5-fold CV on the 242 training patients only (no test labels)",
            "sweep": {f"{t:.2f}": scores(y_train_d, oof_train, t) for t in (0.3, 0.35, 0.4, 0.45, 0.5)},
        },
        "calibration": {
            "data": "5-fold CV on the 242 training patients only (no test labels)",
            "bins": 5,
            "methods_compared": calib,
            "served_model": "uncalibrated Random Forest",
            "reliability_train_cv": train_table,
            "reliability_test": test_table,
            "test_ece": test_ece,
            "brier": {
                "definition": "brier_score = mean((p - y)^2), exact. reliability - resolution + uncertainty"
                              " + binning_remainder = brier_score, from equal-width probability bins.",
                "bins": DECOMPOSITION_BINS,
                "selection_data": "5-fold CV on the 242 training patients only (no test labels)",
                "train_cv": rounded(brier_decomposition(y_train_d, oof_train)),
                "test_report_only": rounded(brier_decomposition(y_true, proba)),
                "test_note": "61 hold-out patients; reported only, never used to choose a model, threshold or calibration",
            },
        },
        "original_report_metrics": {
            "positive_class": "target == 1, threshold 0.5",
            "precision": round(precision_score(y_test, orig_pred), 4),
            "recall": round(recall_score(y_test, orig_pred), 4),
            "f1": round(f1_score(y_test, orig_pred), 4),
        },
        "top_features": [{"feature": f, "importance": round(float(i), 4)} for f, i in importance[:5]],
        "training_data": {
            "source": "UCI Heart Disease dataset (Kaggle copy)",
            "rows": int(len(df)),
            "positive_rate": round(float(y_all.mean()), 4),
            "sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        },
    }
    OUT_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: metadata[k] for k in ("metrics", "cross_validation")}, indent=2))
    print(f"Saved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
