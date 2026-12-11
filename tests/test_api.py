"""Integration tests for the HTTP endpoints."""
import pytest

from app.model import FEATURES


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["model_type"] == "RandomForestClassifier"
    assert body["features"] == FEATURES
    assert body["parameters"] == {"n_estimators": 100, "max_depth": 10, "random_state": 42}
    assert set(body["risk_bands"]) == {"Low", "Medium", "High"}
    assert 0.5 < body["metrics"]["roc_auc"] <= 1.0


def test_predict_valid_patient(client, patient):
    r = client.post("/predict", json=patient)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"prediction", "label", "probability", "risk_category", "disclaimer"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_category"] == "Low"


def test_prediction_is_deterministic(client, patient):
    first = client.post("/predict", json=patient).json()
    second = client.post("/predict", json=patient).json()
    assert first == second


@pytest.mark.parametrize("row, expected", [(7, "Low"), (51, "Medium"), (174, "High")])
def test_real_patients_land_in_each_risk_band(client, heart_df, row, expected):
    patient = heart_df.loc[row, FEATURES].to_dict()
    body = client.post("/predict", json=patient).json()
    assert body["risk_category"] == expected


def test_every_dataset_row_is_accepted(client, heart_df):
    # Validation ranges must not reject real patients the model was trained on.
    for row in heart_df[FEATURES].to_dict(orient="records"):
        assert client.post("/predict", json=row).status_code == 200


def test_missing_field_is_rejected(client, patient):
    del patient["chol"]
    r = client.post("/predict", json=patient)
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][-1] == "chol"


@pytest.mark.parametrize(
    "field, value",
    [("age", 5), ("age", 150), ("sex", 2), ("cp", 4), ("trestbps", 400), ("chol", -1),
     ("oldpeak", -0.5), ("ca", 5), ("thal", 7)],
)
def test_out_of_range_values_are_rejected(client, patient, field, value):
    patient[field] = value
    assert client.post("/predict", json=patient).status_code == 422


def test_wrong_type_is_rejected(client, patient):
    patient["age"] = "fifty"
    assert client.post("/predict", json=patient).status_code == 422


def test_unknown_field_is_rejected(client, patient):
    patient["weight"] = 80
    assert client.post("/predict", json=patient).status_code == 422


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "CardioRisk" in r.text
    assert client.get("/static/script.js").status_code == 200


def test_openapi_docs_available(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert {"/predict", "/model-info", "/health"} <= set(r.json()["paths"])
