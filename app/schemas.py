"""Pydantic models: they validate every request and document the API in /docs."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_PATIENT = {
    "age": 57, "sex": 1, "cp": 2, "trestbps": 130, "chol": 236, "fbs": 0,
    "restecg": 1, "thalach": 174, "exang": 0, "oldpeak": 0.0,
    "slope": 2, "ca": 0, "thal": 2,
}


class PatientData(BaseModel):
    """The 13 clinical features of the UCI Heart Disease dataset.

    Ranges cover every value in the training data (for example `ca` goes up to 4 and
    `thal` starts at 0 in the Kaggle copy) plus a safety margin for the numeric fields.
    """

    # strict: no silent type coercion (e.g. "57" or true are rejected), extra: no unknown fields.
    model_config = ConfigDict(strict=True, extra="forbid", json_schema_extra={"examples": [EXAMPLE_PATIENT]})

    age: int = Field(..., ge=18, le=100, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="1 = male, 0 = female")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=80, le=220, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=100, le=600, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1 = true)")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG result (0-2)")
    thalach: int = Field(..., ge=60, le=220, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina (1 = yes)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, allow_inf_nan=False, description="ST depression induced by exercise")
    slope: int = Field(..., ge=0, le=2, description="Slope of the peak exercise ST segment (0-2)")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels coloured by fluoroscopy (0-4)")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia type (0-3)")


class Factor(BaseModel):
    feature: str
    label: str
    value: int | float
    contribution: float = Field(..., description="Change in disease probability credited to this feature")
    direction: Literal["raises risk", "lowers risk"]


class Explanation(BaseModel):
    method: str
    base_value: float = Field(..., description="Average disease probability before looking at this patient")
    top_factors: list[Factor]


class PredictionResponse(BaseModel):
    prediction: Literal[0, 1] = Field(..., description="1 = heart disease likely, 0 = unlikely")
    label: str
    probability: float = Field(..., ge=0, le=1, description="Predicted probability of heart disease")
    risk_category: Literal["Low", "Medium", "High"]
    explanation: Explanation
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    api_version: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_type: str
    parameters: dict
    features: list[str]
    risk_bands: dict[str, str]
    decision_threshold: float
    metrics: dict
    cross_validation: dict
    calibration: dict
    top_features: list[dict]
    training_data: dict
    sklearn_version: str
