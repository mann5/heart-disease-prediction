"""Re-evaluate the saved Random Forest and write models/model_metadata.json.

Every number in the metadata (and therefore in GET /model-info) is computed here,
from the saved model and data/heart.csv, using the same split as the original
project: stratified 80/20 with random_state=42.

Run from the project root:
    python scripts/evaluate_model.py
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import DISEASE_CLASS  # noqa: E402

DATA_PATH = ROOT / "data" / "heart.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
OUT_PATH = ROOT / "models" / "model_metadata.json"
SEED = 42


def main():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    features = list(model.feature_names_in_)
    X, y = df[features], df["target"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Score from the API's point of view: "positive" = heart disease (target == DISEASE_CLASS).
    disease_col = list(model.classes_).index(DISEASE_CLASS)
    y_true = (y_test == DISEASE_CLASS).astype(int)
    y_pred = (model.predict(X_test) == DISEASE_CLASS).astype(int)
    y_proba = model.predict_proba(X_test)[:, disease_col]
    # The original report scored target == 1 as the positive class; keep those for traceability.
    orig_pred = model.predict(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(clone(model), X, y, cv=cv, scoring="roc_auc")
    importance = sorted(zip(features, model.feature_importances_), key=lambda t: -t[1])

    metadata = {
        "model_name": "Random Forest",
        "evaluated_on": date.today().isoformat(),
        "sklearn_version": sklearn.__version__,
        "metrics": {
            "test_set_size": int(len(y_test)),
            "positive_class": f"heart disease (target == {DISEASE_CLASS})",
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred), 4),
            "recall": round(recall_score(y_true, y_pred), 4),
            "f1": round(f1_score(y_true, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "cv_roc_auc_mean": round(cv_scores.mean(), 4),
            "cv_roc_auc_std": round(cv_scores.std(), 4),
        },
        "original_report_metrics": {
            "positive_class": "target == 1",
            "precision": round(precision_score(y_test, orig_pred), 4),
            "recall": round(recall_score(y_test, orig_pred), 4),
            "f1": round(f1_score(y_test, orig_pred), 4),
        },
        "top_features": [{"feature": f, "importance": round(float(i), 4)} for f, i in importance[:5]],
        "training_data": {
            "source": "UCI Heart Disease dataset (Kaggle copy)",
            "rows": int(len(df)),
            "positive_rate": round(float(y.mean()), 4),
            "sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        },
    }
    OUT_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["metrics"], indent=2))
    print(f"Saved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
