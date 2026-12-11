"""Unit tests for the model wrapper and risk bands (no HTTP involved)."""
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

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
