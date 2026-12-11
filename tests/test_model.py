"""Unit tests for the model wrapper and risk bands (no HTTP involved)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from app.explain import explain
from app.model import DISEASE_CLASS, FEATURES, CardioRiskModel, risk_category


@pytest.fixture(scope="module")
def model():
    return CardioRiskModel()


@pytest.mark.parametrize(
    "probability, expected",
    [(0.0, "Low"), (0.399, "Low"), (0.40, "Medium"), (0.699, "Medium"), (0.70, "High"), (1.0, "High")],
)
def test_risk_category_boundaries(probability, expected):
    assert risk_category(probability) == expected


def test_model_uses_expected_features(model):
    assert list(model.model.feature_names_in_) == FEATURES


def test_known_patient_matches_original_project(model, patient):
    # src/predict.py reports P(target=1) = 0.8861 for this patient. target=1 is the
    # healthy class, so the API's disease probability must be 1 - 0.8861.
    result = model.predict(patient)
    assert result["probability"] == pytest.approx(1 - 0.8861, abs=1e-4)
    assert result["prediction"] == 0
    assert result["risk_category"] == "Low"


def test_disease_probability_tracks_clinical_signs(model, heart_df):
    # Sanity check on label direction: patients with exercise angina and 2+ blocked
    # vessels should get a much higher average risk than those with neither.
    probs = [model.predict(r)["probability"] for r in heart_df[FEATURES].to_dict(orient="records")]
    df = heart_df.assign(p=probs)
    sick_signs = df[(df.exang == 1) & (df.ca >= 2)].p.mean()
    no_signs = df[(df.exang == 0) & (df.ca == 0)].p.mean()
    assert sick_signs > no_signs + 0.3


def test_saved_model_reproduces_reported_test_auc(model, heart_df):
    X, y = heart_df[FEATURES], heart_df["target"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    disease_col = list(model.model.classes_).index(DISEASE_CLASS)
    auc = roc_auc_score(y_test == DISEASE_CLASS, model.model.predict_proba(X_test)[:, disease_col])
    assert auc == pytest.approx(model.metadata["metrics"]["roc_auc"], abs=1e-4)


def test_contributions_add_up_to_probability(model, heart_df):
    # base_value + sum of all feature contributions must equal predict_proba exactly.
    disease_col = list(model.model.classes_).index(DISEASE_CLASS)
    rows = heart_df[FEATURES].iloc[::10]
    for i in range(len(rows)):
        row = rows.iloc[[i]]
        ex = explain(model.model, row, FEATURES, disease_col)
        total = ex["base_value"] + sum(ex["contributions"].values())
        assert total == pytest.approx(model.model.predict_proba(row)[0, disease_col], abs=1e-9)


def test_explanation_points_the_right_way_for_clear_cases(model, heart_df):
    # Many blocked vessels should push risk up; none should pull it down, on average.
    contrib = []
    for r in heart_df[FEATURES].to_dict(orient="records"):
        row = pd.DataFrame([r], columns=FEATURES)
        ex = explain(model.model, row, FEATURES, list(model.model.classes_).index(DISEASE_CLASS))
        contrib.append((r["ca"], ex["contributions"]["ca"]))
    many = np.mean([c for ca, c in contrib if ca >= 2])
    none = np.mean([c for ca, c in contrib if ca == 0])
    assert many > 0 > none
