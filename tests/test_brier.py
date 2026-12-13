"""Tests for the Brier score and its binned decomposition (scripts/evaluate_model.py)."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from app.model import DISEASE_CLASS, FEATURES, CardioRiskModel
from scripts.evaluate_model import DECOMPOSITION_BINS, brier_decomposition

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 500)
P = np.clip(0.6 * Y + rng.normal(0.2, 0.2, 500), 0, 1)


def test_raw_brier_matches_sklearn():
    assert brier_decomposition(Y, P)["brier_score"] == pytest.approx(brier_score_loss(Y, P), abs=1e-12)


@pytest.mark.parametrize("bins", [5, 10, 20])
def test_parts_add_up_to_brier_score(bins):
    d = brier_decomposition(Y, P, bins)
    total = d["reliability"] - d["resolution"] + d["uncertainty"] + d["binning_remainder"]
    assert total == pytest.approx(d["brier_score"], abs=1e-12)
    assert d["reliability"] >= 0 and d["resolution"] >= 0


def test_remainder_is_zero_when_each_bin_holds_one_value():
    # If all predictions in a bin are identical, the binned decomposition is exact.
    p = np.repeat([0.05, 0.35, 0.65, 0.95], 50)
    y = (rng.random(200) < p).astype(int)
    assert brier_decomposition(y, p)["binning_remainder"] == pytest.approx(0, abs=1e-12)


def test_perfect_forecast():
    y = np.array([0, 1, 1, 0, 1])
    d = brier_decomposition(y, y.astype(float))
    assert d["brier_score"] == 0
    assert d["reliability"] == 0
    assert d["brier_skill_score"] == 1


def test_base_rate_forecast_has_zero_skill():
    y = np.array([1] * 45 + [0] * 55)
    d = brier_decomposition(y, np.full(100, 0.45))
    assert d["uncertainty"] == pytest.approx(0.45 * 0.55)
    assert d["resolution"] == pytest.approx(0, abs=1e-12)
    assert d["brier_skill_score"] == pytest.approx(0, abs=1e-12)


def test_metadata_brier_matches_fresh_calculation(heart_df):
    # Recompute the training-only CV decomposition from scratch and compare with the metadata.
    model = CardioRiskModel()
    meta = model.metadata["calibration"]["brier"]
    assert meta["bins"] == DECOMPOSITION_BINS
    X, y = heart_df[FEATURES], heart_df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    col = list(model.model.classes_).index(DISEASE_CLASS)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(model.model), X_train, y_train, cv=cv, method="predict_proba")[:, col]
    fresh = brier_decomposition(y_train == DISEASE_CLASS, oof)
    for key, value in fresh.items():
        assert meta["train_cv"][key] == pytest.approx(value, abs=1e-4)
    # The CV Brier score must agree with the existing calibration table for the served model.
    assert meta["train_cv"]["brier_score"] == model.metadata["calibration"]["methods_compared"]["none"]["brier_score"]

    test = brier_decomposition(y_test == DISEASE_CLASS, model.model.predict_proba(X_test)[:, col])
    for key, value in test.items():
        assert meta["test_report_only"][key] == pytest.approx(value, abs=1e-4)
    assert meta["test_report_only"]["brier_score"] == model.metadata["metrics"]["brier_score"]


def test_model_info_exposes_brier_without_changing_old_fields(client):
    body = client.get("/model-info").json()
    brier = body["calibration"]["brier"]
    assert set(brier["train_cv"]) == {"brier_score", "reliability", "resolution", "uncertainty",
                                      "binning_remainder", "brier_skill_score"}
    assert "training patients only" in brier["selection_data"]
    # Existing fields keep their names and meaning.
    assert body["metrics"]["test_set_size"] == 61
    assert body["calibration"]["methods_compared"]["none"]["ece"] == pytest.approx(0.0382, abs=1e-4)
