"""FastAPI application: /predict, /model-info, /health and the web frontend."""
from contextlib import asynccontextmanager
from pathlib import Path

import sklearn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.model import DECISION_THRESHOLD, FEATURES, RISK_BANDS, CardioRiskModel
from app.schemas import HealthResponse, ModelInfoResponse, PatientData, PredictionResponse

STATIC_DIR = Path(__file__).parent / "static"
DISCLAIMER = (
    "Educational project only. This is not a medical diagnosis; "
    "always consult a qualified healthcare professional."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup instead of on every request.
    app.state.model = CardioRiskModel()
    yield


app = FastAPI(
    title="CardioRisk API",
    description="Heart disease risk prediction with a Random Forest trained on the UCI Heart Disease dataset.",
    version=__version__,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "api_version": __version__,
    }


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
def model_info(request: Request):
    model = request.app.state.model
    meta = model.metadata
    params = model.model.get_params()
    return {
        "model_name": meta.get("model_name", "Random Forest"),
        "model_type": type(model.model).__name__,
        "parameters": {k: params[k] for k in ("n_estimators", "max_depth", "random_state")},
        "features": FEATURES,
        "risk_bands": {name: f"{lo:.0%} - {hi:.0%}" for name, (lo, hi) in RISK_BANDS.items()},
        "decision_threshold": DECISION_THRESHOLD,
        "metrics": meta.get("metrics", {}),
        "top_features": meta.get("top_features", []),
        "training_data": meta.get("training_data", {}),
        "sklearn_version": sklearn.__version__,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["model"])
def predict(patient: PatientData, request: Request):
    result = request.app.state.model.predict(patient.model_dump())
    return {**result, "disclaimer": DISCLAIMER}
