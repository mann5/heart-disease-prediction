"""FastAPI application: /predict, /model-info, /health and the web frontend."""
from contextlib import asynccontextmanager
from pathlib import Path

import sklearn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.client_ip import ClientIdentifier
from app.rate_limit import RateLimiter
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
    app.state.rate_limiter = RateLimiter()
    app.state.client_identifier = ClientIdentifier()
    yield


app = FastAPI(
    title="CardioRisk API",
    description="Heart disease risk prediction with a Random Forest trained on the UCI Heart Disease dataset.",
    version=__version__,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Strict CSP for our own pages; Swagger/ReDoc load their assets from a CDN, so they are exempt.
CSP = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    if not request.url.path.startswith(("/docs", "/redoc")):
        response.headers["Content-Security-Policy"] = CSP
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Return only where and why validation failed. Echoing the raw input back is
    # unnecessary and crashes on values JSON can't encode (e.g. NaN).
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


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
        "cross_validation": meta.get("cross_validation", {}),
        "calibration": meta.get("calibration", {}),
        "top_features": meta.get("top_features", []),
        "training_data": meta.get("training_data", {}),
        "sklearn_version": sklearn.__version__,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["model"],
    responses={429: {"description": "Too many requests from this client; see the Retry-After header"}},
)
def predict(patient: PatientData, request: Request):
    # Identify the client from the connection itself (or a trusted proxy's header), never from
    # X-Forwarded-For, which the client can write. See app/client_ip.py.
    peer = request.client.host if request.client else None
    client_id = request.app.state.client_identifier.identify(peer, request.headers)
    retry_after = request.app.state.rate_limiter.check(client_id)
    if retry_after:
        return JSONResponse(
            status_code=429,
            content={"detail": f"Too many requests. Please wait {retry_after} seconds and try again."},
            headers={"Retry-After": str(retry_after)},
        )
    result = request.app.state.model.predict(patient.model_dump())
    return {**result, "disclaimer": DISCLAIMER}
