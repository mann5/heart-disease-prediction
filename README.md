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

<details><summary>More screenshots (full page, mobile)</summary>

![Full page](docs/screenshots/app-full.png)

<img src="docs/screenshots/app-mobile.png" width="320" alt="Mobile view">
</details>

This project started as my AI internship project with EdiGlobe (Dec 2025 to Feb 2026): EDA and a
comparison of four classifiers. I then turned its Random Forest into a deployable API.

## Features

- `POST /predict`: disease probability, 0/1 prediction, a Low / Medium / High risk category, and the five
  features that moved this patient's estimate most (contributions add up exactly to the probability)
- `GET /model-info`: model type, parameters, features, risk bands and verified evaluation metrics, including a calibration check
- `GET /health`: liveness check used by Docker and Render
- Strict input validation (types, clinical ranges, no missing or unknown fields) with clear 422 errors
- Interactive API docs at `/docs` (Swagger UI), generated automatically from the Pydantic schemas
- Web UI with example patients, a risk meter, a "Why this result" chart and readable error messages, on desktop and mobile
- 122 automated tests, GitHub Actions CI with a container smoke test, a non-root Docker image with a health check
- Security headers (CSP, X-Frame-Options, nosniff), strict input types with no silent coercion, and a
  rate limit on `/predict` (30 requests/minute per connecting address, HTTP 429 with `Retry-After`) that
  ignores spoofable forwarding headers, plus a 300 requests/minute cap for the whole service. Behind Render
  all visitors share the proxy's limit until Render's proxy setup is confirmed (see PROJECT_DOCUMENTATION.md)

## Architecture

```
Browser (HTML/CSS/JS)
   │  fetch POST /predict  {13 features as JSON}
   ▼
FastAPI (app/main.py)
   ├─ Pydantic (app/schemas.py)  → rejects invalid input with 422
   └─ CardioRiskModel (app/model.py)
        ├─ Random Forest loaded once at startup (joblib)
        ├─ probability → risk category (Low < 40% ≤ Medium < 70% ≤ High)
        └─ probability ≥ 0.40 → "Heart disease likely"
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
  "explanation": {
    "method": "Random Forest decision-path contributions (Saabas method)",
    "base_value": 0.4498,
    "top_factors": [
      {"feature": "cp", "label": "Chest pain type", "value": 0, "contribution": 0.1126, "direction": "raises risk"},
      {"feature": "oldpeak", "label": "ST depression (oldpeak)", "value": 2.4, "contribution": 0.0813, "direction": "raises risk"},
      {"feature": "thalach", "label": "Max heart rate", "value": 132, "contribution": 0.0756, "direction": "raises risk"},
      {"feature": "ca", "label": "Major vessels (ca)", "value": 2, "contribution": 0.0752, "direction": "raises risk"},
      {"feature": "thal", "label": "Thalassemia (thal)", "value": 3, "contribution": 0.074, "direction": "raises risk"}
    ]
  },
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

Every prediction also returns an `explanation`: the starting point (`base_value`, the average disease
probability in the training data) and the five features that moved this patient's estimate the most.
`base_value` plus the contributions of all 13 features equals `probability` exactly. The method follows
each tree's decision path and credits every split's change in probability to the feature it used (the
Saabas method, as in the `treeinterpreter` package). It explains what the model did, not what causes disease.

`/model-info` returns the model parameters, decision threshold, test and cross-validation metrics and a
calibration check, all from `models/model_metadata.json`.
`/health` returns `{"status": "ok", "model_loaded": true, "api_version": "1.1.0"}`.

## Model performance

"Positive" means heart disease and the threshold is **0.40** unless stated. Each number names the patients it was
measured on: **Train-CV** = cross-validation inside the 242 training patients (the primary validation result);
**Test** = the 61 held-out patients; **303-CV** = cross-validation over all 303 patients, which includes the test
patients and is therefore not an independent estimate.

| Metric | Train-CV, 10×5-fold (primary) | Test (61 patients) |
|---|---|---|
| ROC-AUC | 0.895 | 0.913 |
| Recall (sensitivity) | 0.842 | 0.714 |
| Precision | 0.755 | 0.800 |
| Accuracy | 0.804 | 0.787 |
| F1 | 0.796 | 0.755 |
| Brier score | 0.131 | 0.129 |

Train-CV figures are averages over 10 repeats of stratified 5-fold CV (`reports/tuning/summary.json`); test
figures come from `python scripts/evaluate_model.py`. A single 5-fold Train-CV run gives slightly lower values
(ROC-AUC 0.887, recall 0.809, accuracy 0.789). The model scores 100% on its own training patients, so training
scores are never used as performance estimates. The 303-CV figures quoted by the original project (ROC-AUC
0.904, accuracy 0.832, recall 0.841) include the test patients and are higher than Train-CV.

The Brier score (lower is better) checks calibration and separation together. On Train-CV (single 5-fold) it is 0.136,
with a skill score of 0.45 over always guessing the base rate. Its breakdown (reliability 0.005, resolution
0.116, uncertainty 0.248) is in [MODEL_CARD.md](MODEL_CARD.md).

**Model choice.** The original project chose the Random Forest by its test ROC-AUC, so the 0.913 is optimistic.
On Train-CV the forest and Logistic Regression are tied (mean-of-folds ROC-AUC 0.895 vs 0.896; pooled out-of-fold 0.895 for both), so the forest is not shown to be the
best model. It is kept because it matches the best alternative and the whole API is built around it
(details in [MODEL_CARD.md](MODEL_CARD.md), "Model selection").

**Threshold.** 0.40 was first chosen from a 303-CV sweep that included the test patients. Re-checked on
Train-CV (10×5-fold averages):

| Threshold | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| 0.30 | 0.903 | 0.681 | 0.776 | 0.764 |
| **0.40 (used)** | **0.842** | **0.755** | **0.796** | **0.804** |
| 0.45 | 0.815 | 0.798 | 0.806 | 0.822 |
| 0.50 | 0.768 | 0.826 | 0.796 | 0.821 |

0.45 has the best accuracy and F1; 0.40 keeps more recall. 0.40 is kept as a recall-first policy choice that
matches the start of the Medium risk band, not because it is the optimal threshold.

### Multi-hospital validation study

Can more patients make the model better? I searched UCI, PhysioNet, Kaggle, CDC and other sources. No public
dataset has 1,000 genuine patients with all 13 inputs and an angiography diagnosis. So I compared two real
options on the same frozen test patients with nested cross-validation (`scripts/multisite_study.py`):

| Option | Patients | Inputs | Test ROC-AUC (184 patients) |
|---|---|---|---|
| A: four UCI hospitals | 918 | 11 | **0.853** |
| B: A + Z-Alizadeh Sani (Tehran) | 1,221 | 6 | 0.807 |

More patients did not help when the exercise-test inputs were lost. On its own 61 Cleveland test patients,
the served model (ROC-AUC 0.913) still beat both, so it was kept. Details: [MODEL_CARD.md](MODEL_CARD.md),
"Multi-hospital validation study".

### Limitations (read before trusting a result)

- **It misses disease.** At the 0.40 threshold the miss rate depends on which evaluation you look at:
  - **Hold-out test set** (recall 0.71): 8 of the 28 patients with disease, about **2 in 7**, were labelled "unlikely".
  - **Train-CV** on the 242 training patients (recall 0.81 to 0.84): about **1 in 5 to 1 in 6** disease cases are missed.

  The test set is small (one patient moves recall by 3.6 points), so expect a miss rate somewhere between the two.
  A screening tool would need recall well above 90%.
- **Tiny, old, single-site data**: 303 patients from Cleveland (1988), 68% male. On Train-CV at the 0.40
  threshold, recall is about the same for men and women (0.81), but men get more false alarms (specificity 0.70
  vs 0.88). Only 21 women in the training data have disease, so this comparison is very uncertain.
- **Overfits**: 100% training accuracy versus about 80% Train-CV accuracy. A tuning study
  of 504 settings found that regularised forests close the gap but make the probabilities less reliable, so the
  model was kept (see [MODEL_CARD.md](MODEL_CARD.md), "Overfitting study").
- **Calibration is only roughly checked.** On Train-CV, predicted and observed
  disease rates differ by about 4 points on average (expected calibration error 0.038), and the model slightly
  under-states risk between 60% and 80%. The 61-patient test set is too small to confirm this (ECE 0.093,
  with 7 to 21 patients per bin). For patients the model has not seen, about 5–6% get a score at or below 2% or
  at or above 98% (4.9% of test patients, 6.2% on Train-CV); read such scores as "very likely / very unlikely",
  not exact risks.
- **Not a medical device.** It is a learning and portfolio project. See [MODEL_CARD.md](MODEL_CARD.md).

### Label direction (important)

In this Kaggle copy of the dataset, `target = 1` is the **healthy** group. Those patients are younger
(52.5 vs 56.6 years), reach a higher max heart rate (158 vs 139), and have less ST depression (0.58 vs 1.59),
fewer blocked vessels (0.36 vs 1.17) and far less exercise angina. The original internship analysis treated
`target = 1` as disease. The model itself is unchanged; the API reports **P(target = 0)** as the disease
probability. ROC-AUC and accuracy are the same either way; precision and recall swap meaning.

## Original ML analysis (internship project)

Four classifiers were compared on the same split. These are the original project's **test-set** results, with
`target = 1` as the positive class. The Random Forest was chosen from this table, i.e. by test score:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8033 | 0.7692 | 0.9091 | 0.8333 | 0.8690 |
| Decision Tree | 0.7869 | 0.7500 | 0.9091 | 0.8219 | 0.8176 |
| **Random Forest** | **0.8361** | **0.7805** | **0.9697** | **0.8649** | **0.9129** |
| Neural Network | 0.7869 | 0.7941 | 0.8182 | 0.8060 | 0.8301 |

Original project's 303-CV ROC-AUC (5-fold, all 303 patients including the test set, so not independent):
Random Forest 0.904 ± 0.045 · Logistic Regression 0.890 ± 0.047 · Neural Network 0.873 ± 0.054 ·
Decision Tree 0.747 ± 0.057.

Train-CV ROC-AUC (10×5-fold on the 242 training patients, mean of folds, from `scripts/reproduce_audit_metrics.py`):
Logistic Regression 0.896 · Random Forest 0.895 · Neural Network 0.873 · Decision Tree 0.761.

Random Forest settings: `n_estimators=100`, `max_depth=10`, `random_state=42`, unscaled features.
Most important features (Gini): chest pain type (0.158), max heart rate (0.119), ST depression (0.113),
thalassemia (0.107), cholesterol (0.088).

![ROC curves](reports/figures/roc_curves.png)

![Calibration curve](reports/figures/calibration_curve.png)

To re-run the original pipeline (EDA, training, plots): `python src/train.py`. The full walkthrough is in
`notebooks/Heart_Disease_Prediction.ipynb` and the report in `docs/`.

## Project structure

```
heart-disease-prediction/
├── app/                      # FastAPI service
│   ├── main.py               # routes: /, /predict, /model-info, /health
│   ├── schemas.py            # Pydantic request/response models
│   ├── model.py              # model loading, prediction, risk bands
│   ├── explain.py            # per-prediction feature contributions
│   └── static/               # index.html, style.css, script.js
├── tests/                    # pytest suite (model, validation, API)
├── scripts/evaluate_model.py # recomputes metrics and calibration → models/model_metadata.json
├── scripts/plot_calibration.py # draws reports/figures/calibration_curve.png
├── scripts/tune_model.py     # overfitting study: 504 RF settings, training-only CV → reports/tuning/
├── scripts/plot_tuning.py    # draws reports/figures/overfitting_study.png
├── scripts/reproduce_audit_metrics.py # Train-CV model comparison and audit figures → reports/audit/
├── scripts/multisite_study.py # multi-hospital study (918 / 1,221 patients) → reports/multisite/
├── models/                   # random_forest.joblib (+ original LR and scaler), metadata
├── src/                      # original ML pipeline (EDA, training, evaluation)
├── data/heart.csv            # UCI Heart Disease dataset, Kaggle copy (303 × 14)
├── data/uci/                 # raw UCI files for the multi-hospital study (see its README)
├── notebooks/                # original Jupyter notebook
├── reports/                  # original metrics and figures
├── docs/                     # project report, screenshots, interview outline
├── PROJECT_DOCUMENTATION.md  # full technical documentation
├── MODEL_CARD.md             # model details, metrics and limitations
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

## Documentation

- [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md): problem, ML workflow, architecture, API reference, testing, deployment and security
- [MODEL_CARD.md](MODEL_CARD.md): model details, evaluation and limitations
- [docs/INTERVIEW_PRESENTATION.md](docs/INTERVIEW_PRESENTATION.md): how to present this project in an interview

## Tech stack

Python 3.12 · scikit-learn 1.9.1 · pandas · NumPy · joblib · FastAPI · Pydantic v2 · Uvicorn ·
pytest · Docker · GitHub Actions · Render · HTML/CSS/JavaScript

> **Why scikit-learn is pinned:** `models/random_forest.joblib` was saved with 1.9.1 and fails to load on
> 1.10. Pinning keeps the served model identical to the evaluated one.

## Disclaimer

For research and educational purposes only. This model must not be used as the basis for medical
decisions. Always consult qualified healthcare professionals.
