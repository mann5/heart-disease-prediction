"""Prediction function for new patients, using the saved Random Forest model.

Note: this original script reports P(target=1). In heart.csv target=1 is the healthy
group, so the deployed API (app/model.py) reports P(target=0) instead. See MODEL_CARD.md.

Usage (after running src/train.py):
    python src/predict.py
"""
import joblib
import pandas as pd

from config import MODELS_DIR, FEATURES


def risk_band(probability: float) -> str:
    """Risk stratification from the report: Low 0-40%, Medium 40-70%, High 70-100%."""
    if probability < 0.40:
        return "Low"
    if probability < 0.70:
        return "Medium"
    return "High"


def predict_patient(patient: dict, model_name: str = "random_forest") -> dict:
    """Predict heart-disease risk for one patient given the 13 clinical features."""
    missing = [f for f in FEATURES if f not in patient]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = pd.DataFrame([patient])[FEATURES]
    model = joblib.load(MODELS_DIR / f"{model_name}.joblib")
    if model_name == "logistic_regression":
        scaler = joblib.load(MODELS_DIR / "scaler.joblib")
        X = pd.DataFrame(scaler.transform(X), columns=FEATURES)

    proba = float(model.predict_proba(X)[0, 1])
    return {
        "prediction": int(proba >= 0.5),
        "label": "Heart disease likely" if proba >= 0.5 else "Heart disease unlikely",
        "probability": round(proba, 4),
        "risk_band": risk_band(proba),
        "high_confidence": proba > 0.80 or proba < 0.20,
    }


if __name__ == "__main__":
    example = {
        "age": 57, "sex": 1, "cp": 2, "trestbps": 130, "chol": 236, "fbs": 0,
        "restecg": 1, "thalach": 174, "exang": 0, "oldpeak": 0.0,
        "slope": 2, "ca": 0, "thal": 2,
    }
    print("Example patient:", example)
    print("Random Forest:", predict_patient(example))
    print("Logistic Regression:", predict_patient(example, "logistic_regression"))
    print("\nDisclaimer: for research/education only — not a medical diagnosis.")
