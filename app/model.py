"""Loads the trained model once and turns patient data into a risk prediction."""
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from app.explain import explain

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "random_forest.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", ROOT / "models" / "model_metadata.json"))

# Column order the model was trained on (see src/config.py).
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# Plain-English names for the explanation shown to users.
FEATURE_LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar > 120", "restecg": "Resting ECG",
    "thalach": "Max heart rate", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)", "slope": "ST slope", "ca": "Major vessels (ca)",
    "thal": "Thalassemia (thal)",
}
TOP_FACTORS = 5

# Risk bands from the project report: Low < 40%, Medium 40-70%, High >= 70%.
RISK_BANDS = {"Low": (0.0, 0.40), "Medium": (0.40, 0.70), "High": (0.70, 1.0)}
# Probability at or above which the API says "Heart disease likely". 0.40 favours recall
# (checked on 5-fold CV of the training split only) and matches the start of the Medium
# band. See MODEL_CARD.md, "Decision threshold".
DECISION_THRESHOLD = 0.40

# Which value of the dataset's `target` column means "heart disease".
# In this Kaggle copy of the UCI data, target=1 is the HEALTHY group (younger, higher
# max heart rate, less ST depression, fewer blocked vessels), so disease is target=0.
# See MODEL_CARD.md, "Label direction".
DISEASE_CLASS = 0


def risk_category(probability: float) -> str:
    """Map a disease probability (0-1) to Low, Medium or High."""
    if probability < RISK_BANDS["Medium"][0]:
        return "Low"
    if probability < RISK_BANDS["High"][0]:
        return "Medium"
    return "High"


class CardioRiskModel:
    """Thin wrapper around the saved scikit-learn model."""

    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
        self.model = joblib.load(model_path)
        self.metadata = json.loads(Path(metadata_path).read_text()) if Path(metadata_path).exists() else {}
        trained_on = list(getattr(self.model, "feature_names_in_", FEATURES))
        if trained_on != FEATURES:
            raise ValueError(f"Model expects features {trained_on}, API sends {FEATURES}")

    def predict(self, patient: dict) -> dict:
        """Return prediction, disease probability and risk category for one patient."""
        row = pd.DataFrame([patient], columns=FEATURES)
        disease_col = list(self.model.classes_).index(DISEASE_CLASS)
        probability = float(self.model.predict_proba(row)[0, disease_col])
        prediction = int(probability >= DECISION_THRESHOLD)
        return {
            "prediction": prediction,
            "label": "Heart disease likely" if prediction else "Heart disease unlikely",
            "probability": round(probability, 4),
            "risk_category": risk_category(probability),
            "explanation": self.explain(row, patient, disease_col),
        }

    def explain(self, row: pd.DataFrame, patient: dict, disease_col: int) -> dict:
        """Base rate plus the features that moved this prediction the most."""
        result = explain(self.model, row, FEATURES, disease_col)
        ranked = sorted(result["contributions"].items(), key=lambda kv: -abs(kv[1]))
        return {
            "method": "Random Forest decision-path contributions (Saabas method)",
            "base_value": round(result["base_value"], 4),
            "top_factors": [
                {
                    "feature": name,
                    "label": FEATURE_LABELS[name],
                    "value": patient[name],
                    "contribution": round(float(c), 4),
                    "direction": "raises risk" if c > 0 else "lowers risk",
                }
                for name, c in ranked[:TOP_FACTORS]
            ],
        }
