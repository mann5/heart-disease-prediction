# CardioRisk API: Project Documentation

**Author:** Mann Sharma · **Live app:** https://cardiorisk-api-kn3c.onrender.com ·
**Repository:** https://github.com/mann5/heart-disease-prediction

## 1. Overview

CardioRisk is a web service that estimates the probability of heart disease from 13 routine clinical
measurements. It grew out of an internship project (EdiGlobe, Dec 2025 to Feb 2026) that compared four
classifiers on the UCI Heart Disease dataset. The best model, a Random Forest, is now served as a
production-style API with a web interface, automated tests, a Docker image and a free cloud deployment.

**Goals**

1. Turn a notebook-era model into a reliable, documented, tested service.
2. Be honest about performance: every metric is recomputed by a script, never typed in by hand.
3. Make the model's limits visible to users, not hidden in a report.

**Non-goals**: clinical use, storing patient data, user accounts.

## 2. Repository layout

| Path | Purpose |
|---|---|
| `app/main.py` | FastAPI app: routes, security headers, error handling, static frontend |
| `app/schemas.py` | Pydantic request and response models (validation + OpenAPI docs) |
| `app/explain.py` | Per-prediction feature contributions (decision-path method) |
| `app/rate_limit.py` | In-memory per-client rate limiter for `POST /predict` |
| `app/model.py` | Loads the model once, predicts, maps probability to risk band and label |
| `app/static/` | Frontend: `index.html`, `style.css`, `script.js` (no framework, no build step) |
| `scripts/evaluate_model.py` | Recomputes every metric into `models/model_metadata.json` |
| `models/` | `random_forest.joblib` (served), `model_metadata.json`, original LR model and scaler |
| `tests/` | 40 pytest tests: model unit tests and API integration tests |
| `src/`, `notebooks/`, `reports/` | Original internship ML pipeline, kept unchanged apart from notes |
| `Dockerfile`, `.dockerignore`, `render.yaml` | Container image and Render Blueprint |
| `.github/workflows/tests.yml` | CI: tests, Docker build, container smoke test |

## 3. Machine learning workflow

### 3.1 Data

- UCI Heart Disease (Cleveland) data, Kaggle `heart.csv` copy: 303 patients, 13 features, binary `target`.
- No missing values; one duplicated row (kept to stay identical to the original analysis).
- **Label direction:** in this copy `target = 1` is the healthy group (younger, higher max heart rate, less ST
  depression, fewer blocked vessels, far less exercise angina). The API therefore treats `target = 0` as
  disease (`DISEASE_CLASS = 0` in `app/model.py`). The original internship report had this reversed.
- **Encoding quirks:** `ca` includes 4 and `thal` includes 0 (originally missing values in UCI). The API accepts
  every value present in the training data.

| Feature | Meaning | API range |
|---|---|---|
| age | Age in years | 18–100 |
| sex | 1 = male, 0 = female | 0–1 |
| cp | Chest pain type (Kaggle code) | 0–3 |
| trestbps | Resting blood pressure, mm Hg | 80–220 |
| chol | Serum cholesterol, mg/dl | 100–600 |
| fbs | Fasting blood sugar > 120 mg/dl | 0–1 |
| restecg | Resting ECG result | 0–2 |
| thalach | Maximum heart rate achieved | 60–220 |
| exang | Exercise-induced angina | 0–1 |
| oldpeak | ST depression induced by exercise | 0–10 |
| slope | Slope of peak exercise ST segment | 0–2 |
| ca | Major vessels coloured by fluoroscopy | 0–4 |
| thal | Thalassemia type | 0–3 |

### 3.2 Training (original project, `src/train.py`)

1. Stratified 80/20 split (`random_state=42`): 242 training and 61 test patients.
2. Four models: Logistic Regression and an MLP (on standardised features), and a Decision Tree and a Random
   Forest (on raw features).
3. Evaluation with accuracy, precision, recall, F1, ROC-AUC, and 5-fold stratified cross-validation.
4. Random Forest (`n_estimators=100`, `max_depth=10`) had the best ROC-AUC (test 0.913, CV 0.904) and was
   saved with joblib.

### 3.3 Evaluation for deployment (`scripts/evaluate_model.py`)

The served model is the saved file, unchanged. The script reloads it and writes `models/model_metadata.json`:

- hold-out test metrics at the API's decision threshold, plus the Brier score and confusion matrix;
- 5-fold cross-validated, out-of-fold predictions for all 303 patients, with a threshold sweep;
- a calibration check: Brier score and expected calibration error for no calibration, Platt scaling and
  isotonic regression, compared on 5-fold CV of the training split only, plus reliability tables;
- the Brier score with its binned decomposition (reliability, resolution, uncertainty, binning remainder,
  skill score; 10 equal-width bins) for training-only CV and, reported only, the test set
  (`calibration.brier` in the metadata, also returned by `GET /model-info`);
- training accuracy (an overfitting check), top features, and the dataset's SHA-256 hash.

Note: the original `src/train.py` picked the Random Forest by test ROC-AUC, which makes that test score
slightly optimistic. All later decisions use training-only CV (see MODEL_CARD.md, "Historical test-set selection").

| Metric (disease = positive) | Test (61) | 5-fold CV (303) |
|---|---|---|
| ROC-AUC | 0.913 | 0.904 ± 0.045 |
| Recall | 0.714 | 0.841 |
| Precision | 0.800 | 0.800 |
| Accuracy | 0.787 | 0.832 |

### 3.4 Decision threshold and risk bands

- **Threshold 0.40** for "Heart disease likely". Validated without test labels (5-fold CV on the 242 training
  patients): recall 0.74 → 0.81 at the same accuracy. Across all 303 patients CV recall goes 0.74 → 0.84 for a
  small precision cost (0.82 → 0.80). Missing a sick patient is worse than a false alarm.
- **Leakage checks:** refitting on the training split alone reproduces the saved model's predictions exactly; the
  duplicated row sits entirely in the training split; scaling is not used by the Random Forest.
- **Risk bands** (from the original report): Low < 40%, Medium 40–70%, High ≥ 70%. The threshold equals the
  start of the Medium band, so the label and the band never contradict each other.

### 3.5 Overfitting study (v1.2.0 review)

`scripts/tune_model.py` compared 504 Random Forest settings (`max_depth`, `min_samples_leaf`,
`min_samples_split`, `n_estimators`) with the served model, using 10 repeats of stratified 5-fold CV on the
242 training patients only. Regularised forests shrink the train–validation AUC gap (0.105 → 0.04–0.08) and
gain about 0.01 CV AUC. However, decisions at the 0.40 threshold change by under one point, and calibration
error more than doubles (ECE 0.039 → 0.06–0.10). The served model was therefore kept unchanged. The full
table and reasoning are in [MODEL_CARD.md](MODEL_CARD.md), "Overfitting study", and the chart is
`reports/figures/overfitting_study.png` (drawn by `scripts/plot_tuning.py`).

### 3.6 Known limitations

Recall is too low for real screening: 8 of 28 disease cases (about 2 in 7) are missed on the test set and
about 1 in 6 in cross-validation. The data is small, old and from one site, the model overfits
(100% training accuracy vs about 80% CV on the training patients; regularising it hurt calibration), calibration is only roughly checked (CV expected calibration error 0.038; the
test set is too small to confirm it), and the patients are 68% male. Details are in
[MODEL_CARD.md](MODEL_CARD.md).

## 4. System architecture

```
┌───────────────┐   HTTPS (Render TLS)   ┌──────────────────────────────────────────┐
│ Browser       │ ─────────────────────▶ │ Docker container (python:3.12-slim)      │
│ index.html    │   GET /, /static/*     │  uvicorn ──▶ FastAPI app (app/main.py)   │
│ script.js     │   POST /predict (JSON) │     ├─ security-header middleware        │
└───────────────┘ ◀───────────────────── │     ├─ Pydantic validation (schemas.py)  │
                    JSON response        │     └─ CardioRiskModel (model.py)        │
                                         │          └─ random_forest.joblib (RAM)   │
                                         └──────────────────────────────────────────┘
```

**Request lifecycle for `POST /predict`**

1. The browser sends 13 numbers as JSON.
2. Pydantic validates types (strict: `"57"` or `true` are rejected), ranges, missing fields and unknown fields.
   On failure the custom handler returns 422 with only `loc`, `msg` and `type` for each error.
3. `CardioRiskModel.predict` builds a one-row DataFrame in training column order and calls `predict_proba`.
4. The disease probability is mapped to a band and a label and returned with a disclaimer.

**Design decisions**

| Decision | Reason |
|---|---|
| Load the model once in FastAPI's `lifespan` | Avoids reloading a 700 KB model file from disk on every request |
| Pin `scikit-learn==1.9.1` | The saved model fails to load on 1.10; pinning keeps served = evaluated |
| Metrics in a generated JSON file | `/model-info`, README and UI share one source of truth |
| Plain HTML/CSS/JS | No build step, tiny footprint, works with a strict CSP |
| Same-origin frontend, no CORS | Nothing to configure, and no third-party sites can call the API from a browser |

## 5. API reference

Interactive docs: `/docs` (Swagger UI) and `/redoc`. Schema: `/openapi.json`.

### `POST /predict`

Request: the 13 fields above as JSON numbers. Response `200`:

```json
{
  "prediction": 1,
  "label": "Heart disease likely",
  "probability": 0.4470,
  "risk_category": "Medium",
  "explanation": {
    "method": "Random Forest decision-path contributions (Saabas method)",
    "base_value": 0.4498,
    "top_factors": [
      {"feature": "cp", "label": "Chest pain type", "value": 0, "contribution": 0.1395, "direction": "raises risk"},
      {"feature": "thal", "label": "Thalassemia (thal)", "value": 2, "contribution": -0.124, "direction": "lowers risk"},
      "... three more"
    ]
  },
  "disclaimer": "Educational project only. ..."
}
```

Errors: `422` with `{"detail": [{"loc": ["body", "age"], "msg": "...", "type": "less_than_equal"}]}` for
invalid input, missing or unknown fields, wrong types, or non-finite numbers.

### `GET /model-info`

Model type and parameters, features, risk bands, decision threshold, test metrics, cross-validation metrics,
top features and training data summary, all read from `models/model_metadata.json`.

### `GET /health`

`{"status": "ok", "model_loaded": true, "api_version": "1.1.0"}`. Used by the Docker `HEALTHCHECK` and by
Render's health check.

### `GET /`

The web interface.

## 6. Frontend

- A single page with sections for the assessment form, the result card, "How it works" and "Model transparency".
- Three example patients (real dataset rows) for quick demos; the browser checks ranges before sending.
- The result shows the band, the probability, a meter, the label and a short plain-language interpretation.
- "Why this result" draws the five biggest contributions as diverging bars (red raises risk, green lowers it),
  in percentage points from the 45% starting point.
- Model statistics are loaded live from `/model-info`, so the UI can never show stale numbers.
- The page is responsive and accessible: semantic HTML, a skip link, `aria-live` results and keyboard focus styles.
  DOM updates use `textContent`, never `innerHTML`, which is compatible with the strict CSP.

## 7. Testing

`pytest` runs 53 tests in about 25 seconds:

| Area | What is checked |
|---|---|
| Explanations | Contributions plus base value equal `predict_proba` exactly; many blocked vessels push risk up and none pull it down; `/predict` returns five ranked factors |
| Model | Risk-band boundaries, feature order, label direction (clinical sanity check), the known example patient, reproduction of the recorded ROC-AUC |
| Validation | Missing, unknown, out-of-range and wrong-type fields; strict typing; NaN/Infinity return 422, not 500 |
| API | Rate limit returns 429 with `Retry-After` and leaves other endpoints alone; `/health`, `/model-info`, `/predict` shape and determinism, all 303 dataset rows accepted, a real patient in each band, label consistent with threshold |
| Brier score | Raw score equals scikit-learn's; reliability − resolution + uncertainty + remainder equals the score; zero remainder when bins hold one value; perfect forecast; base-rate forecast has zero skill; metadata matches a fresh training-only CV recomputation; `/model-info` adds the fields without changing old ones |
| Web | Frontend and static files served, OpenAPI paths, security headers present (and absent on `/docs`) |

CI (GitHub Actions) runs the tests on Python 3.12, builds the Docker image and smoke-tests `/health` and
`/predict` inside the running container.

## 8. Deployment

- **Image:** `python:3.12-slim`, only runtime files copied, non-root user, `HEALTHCHECK` on `/health`,
  listens on `$PORT`, trusts proxy headers from Render.
- **Render:** `render.yaml` Blueprint, free plan (0.1 CPU, 512 MB, sleeps after 15 idle minutes), Singapore
  region, health check `/health`, `autoDeployTrigger: checksPass` (deploys only after CI passes on `main`).
- **Memory:** about 30 MB under load, far below the 512 MB limit.

Local run: `uvicorn app.main:app --reload`, or `docker build -t cardiorisk-api . && docker run -p 8000:8000 cardiorisk-api`.

## 9. Security

| Area | Measure |
|---|---|
| Input | Strict Pydantic types, ranges, `extra="forbid"`, finite floats only |
| Errors | 422 responses never echo the input back; no stack traces are returned |
| Headers | `Content-Security-Policy` (self only), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy` |
| Abuse | `POST /predict` is limited to 30 requests per client IP per minute (sliding window, `RATE_LIMIT_PER_MINUTE` env var, `0` disables). Over the limit returns 429 with `Retry-After`; the frontend shows the message |
| Frontend | No `innerHTML`, no inline scripts or styles, no third-party assets |
| Container | Non-root user, slim base, no secrets, only runtime files copied |
| Data | Stateless; no patient data is stored or logged beyond uvicorn's access line (method, path, status) |
| Supply chain | Pinned dependencies; Dependabot for GitHub Actions and pip (scikit-learn excluded on purpose) |

**Accepted risks (portfolio scope):** no authentication, so anyone can call the free API. The rate limiter is
in-memory (it resets on restart and suits one instance) and keys on the client IP that Render forwards, which
a determined client can spoof; it stops casual abuse, not a targeted attack. Also:
`/docs` is public; the joblib model file is trusted (pickle files must never be loaded from untrusted sources).

## 10. Future improvements

1. Overfitting: a regularised forest was tested and rejected because it hurt calibration (section 3.5).
   A next step could be a regularised forest plus Platt scaling, if explanations are adapted to the calibrated output.
2. Validate on the other UCI sites (Hungary, Switzerland, VA Long Beach) for external validity.
3. Compare the path-based explanations with exact TreeSHAP values (the `shap` package) on the dataset.
4. A shared rate-limit store (for example Redis) if the app ever runs on several instances, plus request logging without personal data.
5. Retrain under the latest scikit-learn and save to a portable format (skops or ONNX) instead of pickle.
6. Map the Kaggle codes back to clinical labels after checking them against the UCI source.
