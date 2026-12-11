"""Integration tests for the HTTP endpoints."""
import json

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
    assert set(body) == {"prediction", "label", "probability", "risk_category", "explanation", "disclaimer"}
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_category"] == "Low"


def test_prediction_is_deterministic(client, patient):
    first = client.post("/predict", json=patient).json()
    second = client.post("/predict", json=patient).json()
    assert first == second


@pytest.mark.parametrize("row, expected", [(7, "Low"), (51, "Medium"), (174, "High")])
def test_real_patients_land_in_each_risk_band(client, heart_df, row, expected):
    patient = heart_df[FEATURES].to_dict(orient="records")[row]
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


@pytest.mark.parametrize("field, value", [("sex", True), ("age", "57"), ("oldpeak", "1.2")])
def test_strict_types_no_silent_coercion(client, patient, field, value):
    patient[field] = value
    assert client.post("/predict", json=patient).status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity"])
def test_non_finite_numbers_return_422_not_500(client, patient, bad):
    body = json.dumps(patient).replace('"oldpeak": 0.0', f'"oldpeak": {bad}')
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert "input" not in r.json()["detail"][0]


def test_prediction_matches_decision_threshold(client, heart_df):
    threshold = client.get("/model-info").json()["decision_threshold"]
    for row in heart_df[FEATURES].head(40).to_dict(orient="records"):
        body = client.post("/predict", json=row).json()
        assert body["prediction"] == int(body["probability"] >= threshold)


def test_security_headers(client):
    r = client.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "script-src 'self'" in r.headers["Content-Security-Policy"]
    # Swagger UI needs its CDN assets, so /docs must not get the strict CSP.
    assert "Content-Security-Policy" not in client.get("/docs").headers


def test_rate_limit_returns_429(client, patient):
    from app.rate_limit import RateLimiter

    original = client.app.state.rate_limiter
    client.app.state.rate_limiter = RateLimiter(limit_per_minute=3)
    try:
        codes = [client.post("/predict", json=patient).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        r = client.post("/predict", json=patient)
        assert int(r.headers["Retry-After"]) >= 1
        assert "Too many requests" in r.json()["detail"]
        assert client.get("/health").status_code == 200  # other endpoints are not limited
    finally:
        client.app.state.rate_limiter = original


def test_predict_includes_explanation(client, patient):
    ex = client.post("/predict", json=patient).json()["explanation"]
    assert 0.0 < ex["base_value"] < 1.0
    assert len(ex["top_factors"]) == 5
    for f in ex["top_factors"]:
        assert f["feature"] in FEATURES
        assert f["value"] == patient[f["feature"]]
        assert f["direction"] == ("raises risk" if f["contribution"] > 0 else "lowers risk")
    sizes = [abs(f["contribution"]) for f in ex["top_factors"]]
    assert sizes == sorted(sizes, reverse=True)


def test_model_info_reports_calibration(client):
    cal = client.get("/model-info").json()["calibration"]
    assert set(cal["methods_compared"]) == {"none", "sigmoid", "isotonic"}
    assert "training patients only" in cal["data"]
    assert sum(b["patients"] for b in cal["reliability_test"]) == 61
