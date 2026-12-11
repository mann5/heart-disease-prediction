# CardioRisk API: Heart Disease Risk Prediction

[![tests](https://github.com/mann5/heart-disease-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/mann5/heart-disease-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.167-009688)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E)

A machine learning web service that estimates heart disease risk from 13 clinical measurements.
A Random Forest trained on the UCI Heart Disease dataset is served through a **FastAPI** backend with
**Pydantic** validation, a responsive **HTML/CSS/JavaScript** frontend, **pytest** tests and a **Docker** image
ready for free deployment on **Render**.

> **Live demo:** [cardiorisk-api-kn3c.onrender.com](https://cardiorisk-api-kn3c.onrender.com) · [API docs](https://cardiorisk-api-kn3c.onrender.com/docs) · [Model info](https://cardiorisk-api-kn3c.onrender.com/model-info)
> (free Render instance: the first request after 15 idle minutes can take about a minute to wake up)
>
> Deploy your own copy: [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/mann5/heart-disease-prediction)

![CardioRisk web app](docs/screenshots/app-desktop.png)

This project started as my AI internship project with EdiGlobe (Dec 2025 to Feb 2026): EDA and a
comparison of four classifiers. I then turned the best model into a deployable API.

## Features

- `POST /predict`: disease probability, 0/1 prediction and a Low / Medium / High risk category
- `GET /model-info`: model type, parameters, features, risk bands and verified evaluation metrics
- `GET /health`: liveness check used by Docker and Render
- Strict input validation (types, clinical ranges, no missing or unknown fields) with clear 422 errors
- Interactive API docs at `/docs` (Swagger UI), generated automatically from the Pydantic schemas
- Web UI with example patients, a risk meter and readable error messages, on desktop and mobile
- 32 automated tests, GitHub Actions CI, a non-root Docker image with a health check

## Architecture

```
Browser (HTML/CSS/JS)
   │  fetch POST /predict  {13 features as JSON}
   ▼
FastAPI (app/main.py)
   ├─ Pydantic (app/schemas.py)  → rejects invalid input with 422
   └─ CardioRiskModel (app/model.py)
        ├─ Random Forest loaded once at startup (joblib)
        └─ probability → risk category (Low < 40% ≤ Medium < 70% ≤ High)
   ▼
JSON {prediction, label, probability, risk_category, disclaimer}
```

## Quick start (Windows, VS Code)

Open VS Code's terminal (`` Ctrl+` ``, PowerShell) and run:

```powershell
git clone https://github.com/mann5/heart-disease-prediction.git
cd heart-disease-prediction
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open <http://localhost:8000> for the web app and <http://localhost:8000/docs> for the API docs.

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Run the tests

```powershell
pytest
```

### Run with Docker

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```powershell
docker build -t cardiorisk-api .
docker run -p 8000:8000 cardiorisk-api
```

## API

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 60, "sex": 1, "cp": 0, "trestbps": 130, "chol": 206, "fbs": 0, "restecg": 0,
  "thalach": 132, "exang": 1, "oldpeak": 2.4, "slope": 1, "ca": 2, "thal": 3
}'
```

```json
{
  "prediction": 1,
  "label": "Heart disease likely",
  "probability": 1.0,
  "risk_category": "High",
  "disclaimer": "Educational project only. This is not a medical diagnosis; always consult a qualified healthcare professional."
}
```

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| age | int | 18–100 | Age in years |
| sex | int | 0, 1 | 1 = male, 0 = female |
| cp | int | 0–3 | Chest pain type (Kaggle encoding) |
| trestbps | int | 80–220 | Resting blood pressure (mm Hg) |
| chol | int | 100–600 | Serum cholesterol (mg/dl) |
| fbs | int | 0, 1 | Fasting blood sugar > 120 mg/dl |
| restecg | int | 0–2 | Resting ECG result |
| thalach | int | 60–220 | Maximum heart rate achieved |
| exang | int | 0, 1 | Exercise-induced angina |
| oldpeak | float | 0–10 | ST depression induced by exercise |
| slope | int | 0–2 | Slope of the peak exercise ST segment |
| ca | int | 0–4 | Major vessels coloured by fluoroscopy |
| thal | int | 0–3 | Thalassemia type |

Invalid input returns **422** with the field and the reason, for example
`{"loc": ["body", "age"], "msg": "Input should be less than or equal to 100"}`.

Try it against the live deployment:

```bash
curl -X POST https://cardiorisk-api-kn3c.onrender.com/predict -H "Content-Type: application/json" -d '{"age": 60, "sex": 1, "cp": 0, "trestbps": 130, "chol": 206, "fbs": 0, "restecg": 0, "thalach": 132, "exang": 1, "oldpeak": 2.4, "slope": 1, "ca": 2, "thal": 3}'
```

### `GET /model-info` and `GET /health`

`/model-info` returns the model parameters and the metrics in `models/model_metadata.json`.
`/health` returns `{"status": "ok", "model_loaded": true, "api_version": "1.0.0"}`.

## Model performance

All numbers below are produced by `python scripts/evaluate_model.py` from the saved model and
`data/heart.csv`, on the original stratified 80/20 split (61 test patients). "Positive" means heart disease.

| Metric | Value |
|---|---|
| ROC-AUC (test) | 0.9129 |
| ROC-AUC (5-fold CV) | 0.9039 ± 0.0448 |
| Accuracy | 0.8361 |
| Precision (disease) | 0.9500 |
| Recall (disease) | 0.6786 |
| F1 (disease) | 0.7917 |

The model is cautious: when it says "disease likely" it is right 95% of the time, but at the 0.5
threshold it catches 19 of the 28 test patients with disease. The Medium band (40–70%) exists so that
borderline cases are flagged rather than dismissed. See [MODEL_CARD.md](MODEL_CARD.md) for details and limitations.

### Label direction (important)

In this Kaggle copy of the dataset, `target = 1` is the **healthy** group. Those patients are younger
(52.5 vs 56.6 years), reach a higher max heart rate (158 vs 139), and have less ST depression (0.58 vs 1.59),
fewer blocked vessels (0.36 vs 1.17) and far less exercise angina. The original internship analysis treated
`target = 1` as disease. The model itself is unchanged; the API reports **P(target = 0)** as the disease
probability. ROC-AUC and accuracy are the same either way; precision and recall swap meaning.

## Original ML analysis (internship project)

Four classifiers were compared on the same split. These are the original project's results, with
`target = 1` as the positive class:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8033 | 0.7692 | 0.9091 | 0.8333 | 0.8690 |
| Decision Tree | 0.7869 | 0.7500 | 0.9091 | 0.8219 | 0.8176 |
| **Random Forest** | **0.8361** | **0.7805** | **0.9697** | **0.8649** | **0.9129** |
| Neural Network | 0.7869 | 0.7941 | 0.8182 | 0.8060 | 0.8301 |

5-fold stratified CV ROC-AUC: Random Forest 0.904 ± 0.045 · Logistic Regression 0.890 ± 0.047 ·
Neural Network 0.873 ± 0.054 · Decision Tree 0.747 ± 0.057.

Random Forest settings: `n_estimators=100`, `max_depth=10`, `random_state=42`, unscaled features.
Most important features (Gini): chest pain type (0.158), max heart rate (0.119), ST depression (0.113),
thalassemia (0.107), cholesterol (0.088).

![ROC curves](reports/figures/roc_curves.png)

To re-run the original pipeline (EDA, training, plots): `python src/train.py`. The full walkthrough is in
`notebooks/Heart_Disease_Prediction.ipynb` and the report in `docs/`.

## Project structure

```
heart-disease-prediction/
├── app/                      # FastAPI service
│   ├── main.py               # routes: /, /predict, /model-info, /health
│   ├── schemas.py            # Pydantic request/response models
│   ├── model.py              # model loading, prediction, risk bands
│   └── static/               # index.html, style.css, script.js
├── tests/                    # pytest suite (model, validation, API)
├── scripts/evaluate_model.py # recomputes metrics → models/model_metadata.json
├── models/                   # random_forest.joblib (+ original LR and scaler), metadata
├── src/                      # original ML pipeline (EDA, training, evaluation)
├── data/heart.csv            # UCI Heart Disease dataset, Kaggle copy (303 × 14)
├── notebooks/                # original Jupyter notebook
├── reports/                  # original metrics and figures
├── docs/                     # project report and screenshots
├── Dockerfile, render.yaml   # container and Render deployment
├── requirements.txt          # API runtime (pinned)
└── requirements-dev.txt      # + tests and the original ML tooling
```

## Deploying to Render (free)

The live app runs at <https://cardiorisk-api-kn3c.onrender.com> on Render's free plan (Docker, Singapore region).

1. Click **Deploy to Render** above (or in Render choose **New → Blueprint** and pick this repo) and sign in with GitHub.
2. Render reads `render.yaml` and creates a free Docker web service (`cardiorisk-api`, Singapore region,
   health check on `/health`). Click **Deploy Blueprint**. No credit card or environment variables are needed.
3. The first build takes a few minutes. Then open the `onrender.com` URL.
4. After that, every push to `main` redeploys automatically once the GitHub Actions tests pass.

Free Render services sleep after 15 minutes without traffic, so the first request after a quiet period can take up to a minute.

## Tech stack

Python 3.12 · scikit-learn 1.9.1 · pandas · NumPy · joblib · FastAPI · Pydantic v2 · Uvicorn ·
pytest · Docker · GitHub Actions · Render · HTML/CSS/JavaScript

> **Why scikit-learn is pinned:** `models/random_forest.joblib` was saved with 1.9.1 and fails to load on
> 1.10. Pinning keeps the served model identical to the evaluated one.

## Disclaimer

For research and educational purposes only. This model must not be used as the basis for medical
decisions. Always consult qualified healthcare professionals.
