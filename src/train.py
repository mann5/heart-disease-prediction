"""Full pipeline: load -> EDA -> preprocess -> train 4 models -> evaluate -> tune -> CV -> save.

Run from the project root:
    python src/train.py
"""
import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR, RESULTS_DIR, RANDOM_STATE, FEATURES
from data import load_data, split_data, scale_features
from eda import run_eda
from evaluate import (
    compute_metrics, plot_confusion_matrices, plot_roc_curves,
    plot_metric_comparison, feature_importance_table, plot_feature_importance,
)
from models import get_models, RF_PARAM_GRID


def main():
    # 1-2. Data understanding + EDA
    df = load_data()
    run_eda(df)

    # 3. Preprocessing
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print(f"\nTrain: {len(X_train)} samples | Test: {len(X_test)} samples")

    # 4. Training + 5. Evaluation
    results, predictions, probabilities, fitted = {}, {}, {}, {}
    for name, (model, needs_scaling) in get_models().items():
        Xtr, Xte = (X_train_s, X_test_s) if needs_scaling else (X_train, X_test)
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_proba = model.predict_proba(Xte)[:, 1]
        results[name] = compute_metrics(y_test, y_pred, y_proba)
        predictions[name], probabilities[name], fitted[name] = y_pred, y_proba, model

    results_df = pd.DataFrame(results).T.round(4)
    print("\n=== Model Performance (hold-out test set) ===")
    print(results_df.to_string())
    best = results_df["ROC-AUC"].idxmax()
    print(f"\nBest model by ROC-AUC: {best}")

    plot_confusion_matrices(y_test, predictions)
    plot_roc_curves(y_test, probabilities)
    plot_metric_comparison(results_df)

    # Feature importance (Random Forest)
    imp = feature_importance_table(fitted["Random Forest"], FEATURES)
    plot_feature_importance(imp)
    print("\n=== Random Forest Feature Importance ===")
    print(imp.round(4).to_string())
    print(f"Top-5 features account for {100 * imp['importance'].head(5).sum():.1f}% of importance")

    # Cross-validation (5-fold, stratified) on the full dataset for stability
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X, y = df[FEATURES], df["target"]
    cv_rows = {}
    for name, (model, needs_scaling) in get_models().items():
        est = make_pipeline(StandardScaler(), model) if needs_scaling else model
        scores = cross_val_score(est, X, y, cv=cv, scoring="roc_auc")
        cv_rows[name] = {"CV ROC-AUC mean": scores.mean(), "CV ROC-AUC std": scores.std()}
    cv_df = pd.DataFrame(cv_rows).T.round(4)
    print("\n=== 5-fold Cross-Validation ===")
    print(cv_df.to_string())

    # Hyperparameter tuning demo: GridSearchCV for Random Forest
    grid = GridSearchCV(
        fitted["Random Forest"].__class__(random_state=RANDOM_STATE),
        RF_PARAM_GRID, cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    tuned_auc = compute_metrics(
        y_test, grid.best_estimator_.predict(X_test), grid.best_estimator_.predict_proba(X_test)[:, 1]
    )["ROC-AUC"]
    print("\n=== GridSearchCV (Random Forest) ===")
    print("Best params:", grid.best_params_)
    print(f"Best CV ROC-AUC: {grid.best_score_:.4f} | Test ROC-AUC: {tuned_auc:.4f}")

    # Model persistence
    joblib.dump(fitted["Random Forest"], MODELS_DIR / "random_forest.joblib")
    joblib.dump(fitted["Logistic Regression"], MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    results_df.to_csv(RESULTS_DIR / "model_results.csv")
    cv_df.to_csv(RESULTS_DIR / "cross_validation.csv")
    imp.to_csv(RESULTS_DIR / "feature_importance.csv")
    with open(RESULTS_DIR / "grid_search.json", "w") as f:
        json.dump({"best_params": grid.best_params_, "best_cv_roc_auc": round(grid.best_score_, 4),
                   "test_roc_auc": round(tuned_auc, 4)}, f, indent=2)
    print(f"\nModels saved to {MODELS_DIR}, results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
