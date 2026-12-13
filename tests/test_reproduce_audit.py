"""Tests for scripts/reproduce_audit_metrics.py and its saved output reports/audit/audit_metrics.json.

They check that the experiments use the 242 training patients only, that scaling is fitted inside
each fold, that the four models keep the original settings, that the saved results agree with the
other experiment outputs, and that a fast subset reproduces exactly.
"""
import json
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.model import ROOT
from scripts import reproduce_audit_metrics as audit

AUDIT = json.loads((ROOT / "reports" / "audit" / "audit_metrics.json").read_text())
TUNING = json.loads((ROOT / "reports" / "tuning" / "summary.json").read_text())
METADATA = json.loads((ROOT / "models" / "model_metadata.json").read_text())


@pytest.fixture(scope="module")
def split():
    X_train, y_train, X_test, y_test = audit.load_split()
    return X_train, y_train, X_test, y_test


def test_split_is_the_original_one(split):
    X_train, _, X_test, _ = split
    assert (len(X_train), len(X_test)) == (242, 61)
    assert AUDIT["dataset"]["train_index"] == sorted(int(i) for i in X_train.index)


@pytest.mark.parametrize("make_folds, n_folds", [(audit.repeated_folds, 50), (audit.single_folds, 5)])
def test_folds_never_touch_test_patients(split, make_folds, n_folds):
    X_train, y_train, X_test, _ = split
    folds = make_folds(X_train.reset_index(drop=True), y_train.reset_index(drop=True))
    assert len(folds) == n_folds
    train_ids, test_ids = X_train.index.to_numpy(), set(X_test.index)
    for tr, va in folds:
        used = set(train_ids[tr]) | set(train_ids[va])
        assert used.isdisjoint(test_ids)
        assert set(train_ids[va]).isdisjoint(train_ids[tr])


def test_scaling_is_fitted_inside_each_fold():
    models = audit.make_models()
    for name in ("Logistic Regression", "Neural Network"):
        assert isinstance(models[name], Pipeline)
        assert isinstance(models[name].steps[0][1], StandardScaler)
    for name in ("Decision Tree", "Random Forest"):
        assert not isinstance(models[name], Pipeline)


def test_models_keep_the_original_settings():
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from models import get_models  # src/models.py, the original project's model definitions
    finally:
        sys.path.remove(str(ROOT / "src"))
    ours = audit.make_models()
    for name, (original, _) in get_models().items():
        model = ours[name].steps[-1][1] if isinstance(ours[name], Pipeline) else ours[name]
        assert model.get_params() == original.get_params(), name


def test_random_forest_matches_the_tuning_study():
    # Same folds and settings as the v1.1.0 baseline in scripts/tune_model.py.
    base = TUNING["baseline_v1_1_0"]
    spread = AUDIT["served_rf_10x5_fold_spread"]
    assert spread["pooled_oof_roc_auc_mean_over_repeats"] == pytest.approx(base["val_auc"], abs=1e-4)
    assert spread["sd_of_folds_roc_auc"] == pytest.approx(base["val_auc_fold_std"], abs=1e-4)
    ours = AUDIT["threshold_sweep"]["train_cv_10x5_mean_over_repeats"]
    for t, row in TUNING["threshold_sweep_oof_mean_over_repeats"]["v1.1.0"].items():
        for k, v in row.items():
            assert ours[t][k] == pytest.approx(v, abs=1e-4), (t, k)


def test_single_split_matches_the_evaluation_metadata():
    # Same single 5-fold split as scripts/evaluate_model.py.
    ours = AUDIT["threshold_sweep"]["train_cv_single_5fold"]
    for t, row in METADATA["threshold_selection"]["sweep"].items():
        for k, v in row.items():
            assert ours[t][k] == pytest.approx(v, abs=1e-4), (t, k)
    assert AUDIT["served_rf_single_5fold"]["pooled_oof_roc_auc"] == pytest.approx(
        METADATA["calibration"]["methods_compared"]["none"]["roc_auc"], abs=1e-4)


def test_fold_comparison_counts_follow_from_saved_folds():
    rf = np.array(AUDIT["model_comparison_10x5"]["Random Forest"]["fold_roc_auc"])
    lr = np.array(AUDIT["model_comparison_10x5"]["Logistic Regression"]["fold_roc_auc"])
    counts = AUDIT["random_forest_vs_logistic_regression_10x5"]
    assert counts["rf_higher"] + counts["lr_higher"] + counts["ties"] == len(rf) == 50
    assert counts["rf_higher"] == int((rf > lr).sum())
    for name, row in AUDIT["model_comparison_10x5"].items():
        assert row["mean_of_folds_roc_auc"] == pytest.approx(np.mean(row["fold_roc_auc"]), abs=2e-4), name


@pytest.mark.parametrize("name, make_folds, key", [
    ("Decision Tree", audit.repeated_folds, ("model_comparison_10x5", "Decision Tree")),
    ("Random Forest", audit.single_folds, ("served_rf_single_5fold",)),
])
def test_fast_subset_reproduces_exactly_and_deterministically(split, name, make_folds, key):
    X_train, y_train, _, _ = split
    X, y = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    folds = make_folds(X, y)
    first, oof = audit.out_of_fold(audit.make_models()[name], X, y, folds)
    second, _ = audit.out_of_fold(audit.make_models()[name], X, y, folds)
    assert np.array_equal(first, second)
    saved = AUDIT
    for k in key:
        saved = saved[k]
    assert [round(float(a), 4) for a in first] == saved["fold_roc_auc"]
    # Mean of folds and pooled out-of-fold ROC-AUC are different quantities.
    assert np.mean(first) != pytest.approx(roc_auc_score(audit.disease(y), oof[0]), abs=1e-9)
