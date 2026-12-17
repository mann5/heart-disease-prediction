# CardioRisk API: Project Documentation

**Author:** Mann Sharma · **Live app:** https://cardiorisk-api-kn3c.onrender.com ·
**Repository:** https://github.com/mann5/heart-disease-prediction

## 1. Overview

CardioRisk is a web service that estimates the probability of heart disease from 13 routine clinical
measurements. It grew out of an internship project (EdiGlobe, Dec 2025 to Feb 2026) that compared four
classifiers on the UCI Heart Disease dataset. Its Random Forest (chosen at the time by test ROC-AUC, and tied
with Logistic Regression on training-only cross-validation) is now served as a production-style API with a web interface, automated tests, a Docker image and a free cloud deployment.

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
| `app/rate_limit.py` | In-memory per-client and global rate limiter for `POST /predict`, with bounded memory |
| `app/client_ip.py` | Works out the client address for rate limiting without trusting spoofable headers |
| `app/model.py` | Loads the model once, predicts, maps probability to risk band and label |
| `app/static/` | Frontend: `index.html`, `style.css`, `script.js` (no framework, no build step) |
| `scripts/evaluate_model.py` | Recomputes every metric into `models/model_metadata.json` |
| `scripts/reproduce_audit_metrics.py` | Training-only model comparison, fold spreads, threshold sweeps and audit figures → `reports/audit/audit_metrics.json` |
| `models/` | `random_forest.joblib` (served), `model_metadata.json`, original LR model and scaler |
| `tests/` | 122 pytest tests: model unit tests, API integration tests, rate-limit security tests, Brier score tests and audit-reproduction tests |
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
3. Evaluation with accuracy, precision, recall, F1 and ROC-AUC on the test set, and 5-fold stratified
   cross-validation on all 303 patients (303-CV, which includes the test patients).
4. Random Forest (`n_estimators=100`, `max_depth=10`) had the best **test** ROC-AUC (0.913; 303-CV 0.904) and was
   saved with joblib. Selecting by test score makes that score optimistic. On training-only CV (10×5-fold,
   `scripts/reproduce_audit_metrics.py`) Logistic Regression has a mean-of-folds ROC-AUC of 0.896 and the Random
   Forest 0.895 (pooled out-of-fold: 0.895 for both): a tie, not a win.
   The forest is kept because it matches the best alternative and the API, explanations and studies are built
   around it (MODEL_CARD.md, "Model selection").

### 3.3 Evaluation for deployment (`scripts/evaluate_model.py`)

The served model is the saved file, unchanged. The script reloads it and writes `models/model_metadata.json`:

- hold-out test metrics at the API's decision threshold, plus the Brier score and confusion matrix;
- 303-CV: 5-fold cross-validated predictions for all 303 patients with a threshold sweep (`cross_validation`;
  includes the test patients, so for comparison only);
- Train-CV: a threshold sweep on 5-fold CV of the 242 training patients only (`threshold_selection`);
- a calibration check: Brier score and expected calibration error for no calibration, Platt scaling and
  isotonic regression, compared on 5-fold CV of the training split only, plus reliability tables;
- the Brier score with its binned decomposition (reliability, resolution, uncertainty, binning remainder,
  skill score; 10 equal-width bins) for training-only CV and, reported only, the test set
  (`calibration.brier` in the metadata, also returned by `GET /model-info`);
- training accuracy (an overfitting check), top features, and the dataset's SHA-256 hash.

Labels used for every metric: **Train** (the 242 training patients scored by the model that learned them),
**Train-CV** (cross-validation inside those 242; the primary validation result), **303-CV** (cross-validation
over all 303 patients, including the test set; not independent) and **Test** (the 61 held-out patients).

| Metric (disease = positive, threshold 0.40) | Train-CV, 10×5-fold (primary) | Test (61) |
|---|---|---|
| ROC-AUC | 0.895 | 0.913 |
| Recall | 0.842 | 0.714 |
| Precision | 0.755 | 0.800 |
| Accuracy | 0.804 | 0.787 |
| F1 | 0.796 | 0.755 |

Train-CV values come from `reports/tuning/summary.json` (baseline row); test values from the metadata. For
comparison only, 303-CV gives ROC-AUC 0.904 (mean of 5 folds, SD 0.045; pooled out-of-fold 0.901), recall
0.841 and accuracy 0.832. Train accuracy is 100%, so training scores are never used as performance estimates.

### 3.4 Decision threshold and risk bands

- **Threshold 0.40** for "Heart disease likely". It was first chosen from the 303-CV sweep, which includes the
  test patients. Re-checked on Train-CV (10×5-fold averages), 0.45 has better accuracy (0.822 vs 0.804) and F1
  (0.806 vs 0.796), while 0.40 keeps better recall (0.842 vs 0.815). 0.40 is retained as a recall-first policy
  choice (a missed sick patient is treated as worse than a false alarm) that matches the Medium band. It is not
  claimed to be the optimal threshold.
- **Leakage checks:** refitting on the training split alone reproduces the saved model's predictions exactly; the
  duplicated row sits entirely in the training split; scaling is not used by the Random Forest.
- **Risk bands** (from the original report): Low < 40%, Medium 40–70%, High ≥ 70%. The threshold equals the
  start of the Medium band, so the label and the band never contradict each other.

### 3.5 Overfitting study (v1.2.0 review)

`scripts/tune_model.py` compared 504 Random Forest settings (`max_depth`, `min_samples_leaf`,
`min_samples_split`, `n_estimators`) with the served model, using 10 repeats of stratified 5-fold CV on the
242 training patients only. Regularised forests shrink the train–validation AUC gap (0.105 → 0.04–0.08) and
gain about 0.01 Train-CV AUC. However, decisions at the 0.40 threshold change by under one point, and calibration
error rises (ECE 0.039 → 0.06–0.10). The served model was therefore kept unchanged. The full
table and reasoning are in [MODEL_CARD.md](MODEL_CARD.md), "Overfitting study", and the chart is
`reports/figures/overfitting_study.png` (drawn by `scripts/plot_tuning.py`).

### 3.6 Multi-hospital validation study (December 2026)

`scripts/multisite_study.py` tests whether more patients help. Option A uses the four UCI hospitals
(918 patients, 11 shared inputs); option B adds the Z-Alizadeh Sani cohort (1,221 patients, 6 shared inputs).
Both use one frozen test set (the served model's 61 test patients plus 20% of every other source), nested
stratified CV on training patients only, seven model families, and leave-one-hospital-out checks. A beat B
(test ROC-AUC 0.853 vs 0.807 on the same 184 patients), and the served model beat both on its 61 Cleveland
test patients (0.913 vs 0.852 and 0.784). The served model was kept. Raw data, licences and hashes are in
`data/uci/README.md`; tests in `tests/test_multisite_study.py` check the data hashes, the re-coding against
`data/heart.csv`, and that no test patient is used for training.

### 3.7 Known limitations

Recall is too low for real screening: 8 of 28 disease cases (about 2 in 7) are missed on the test set and
about 1 in 5 to 1 in 6 on Train-CV. The data is small, old and from one site, the model overfits
(100% training accuracy vs about 80% Train-CV accuracy; regularising it hurt calibration), calibration is only roughly checked (Train-CV expected calibration error 0.038; the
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
top features and training data summary, all read from `models/model_metadata.json`. Note that its
`cross_validation` block and `metrics.cv_roc_auc_mean` are 303-CV figures (they include the test patients);
the `calibration` block uses Train-CV.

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

`pytest` runs 122 tests in about 25 seconds:

| Area | What is checked |
|---|---|
| Explanations | Contributions plus base value equal `predict_proba` exactly; many blocked vessels push risk up and none pull it down; `/predict` returns five ranked factors |
| Model | Risk-band boundaries, feature order, label direction (clinical sanity check), the known example patient, reproduction of the recorded ROC-AUC |
| Validation | Missing, unknown, out-of-range and wrong-type fields; strict typing; NaN/Infinity return 422, not 500 |
| API | Rate limit returns 429 with `Retry-After` and leaves other endpoints alone; `/health`, `/model-info`, `/predict` shape and determinism, all 303 dataset rows accepted, a real patient in each band, label consistent with threshold |
| Brier score | Raw score equals scikit-learn's; reliability − resolution + uncertainty + remainder equals the score; zero remainder when bins hold one value; perfect forecast; base-rate forecast has zero skill; metadata matches a fresh training-only CV recomputation; `/model-info` adds the fields without changing old ones |
| Audit reproduction | Folds never contain test patients; scaling is fitted inside each fold; the four models keep the original `src/models.py` settings; saved results agree with `reports/tuning/summary.json` and the metadata; a fast subset reproduces the saved fold ROC-AUCs exactly on repeated runs |
| Rate limit security | Changing `X-Forwarded-For`, `True-Client-IP` or other headers does not give a client a fresh limit; no proxy is trusted by default, even from private addresses; when a proxy is trusted, its client header is read only when it holds exactly one valid address; IPv6 clients count per /64; the per-client and global limits work independently (each can be turned off alone) and a global cap holds whatever the identities; idle clients are cleaned up without resetting active ones; the client table never exceeds its exact maximum, overflow bucket included; limits hold under concurrent requests; a real uvicorn server started with the Dockerfile settings rejects spoofed requests |
| Web | Frontend and static files served, OpenAPI paths, security headers present (and absent on `/docs`) |

CI (GitHub Actions) runs the tests on Python 3.12, builds the Docker image and smoke-tests `/health` and
`/predict` inside the running container.

## 8. Deployment

- **Image:** `python:3.12-slim`, only runtime files copied, non-root user, `HEALTHCHECK` on `/health`,
  listens on `$PORT`. Uvicorn runs with `--no-proxy-headers`, so it never takes the client address from
  `X-Forwarded-For`; the app reads it itself (section 9).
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
| Abuse | `POST /predict` is limited to 30 requests per client per minute (sliding window, `RATE_LIMIT_PER_MINUTE`) and 300 per minute for the whole service (`RATE_LIMIT_GLOBAL_PER_MINUTE`); `0` turns off one limit without affecting the other. Over a limit returns 429 with `Retry-After`; the frontend shows the message. See "Client identification" below |
| Frontend | No `innerHTML`, no inline scripts or styles, no third-party assets |
| Container | Non-root user, slim base, no secrets, only runtime files copied |
| Data | Patient inputs are not intentionally stored: each is used for one prediction and not written to disk or a database. Not an absolute guarantee: the rate limiter keeps a client's IP address in memory until the first cleanup after it has been idle for a minute (cleanup runs at most once a minute, when a request arrives), uvicorn's access log records the connecting address, method, path and status, and Render keeps its own request logs |
| Supply chain | Pinned dependencies; Dependabot for GitHub Actions and pip (scikit-learn excluded on purpose) |

**Client identification (rate limiting).** Until December 2026 uvicorn ran with `--proxy-headers` and
`FORWARDED_ALLOW_IPS=*`, so it took the client address from the left-most `X-Forwarded-For` entry, which the
client itself writes. Sending a different made-up address on every request gave a fresh limit every time.
Now:

- Uvicorn runs with `--no-proxy-headers`; `X-Forwarded-For` is never used.
- `app/client_ip.py` keys the limit on the direct connection address, which cannot be forged.
- Optional, off by default: if the connection comes from a network listed in `TRUSTED_PROXY_CIDRS`, the app
  reads one header, `CLIENT_IP_HEADER` (default `True-Client-IP`), and only if it holds exactly one valid IP
  address. Anything else falls back to the connection address. The Dockerfile sets `TRUSTED_PROXY_CIDRS=""`.
- The two limits are independent: `RATE_LIMIT_PER_MINUTE=0` turns off only the per-client limit and
  `RATE_LIMIT_GLOBAL_PER_MINUTE=0` turns off only the global limit. Negative values stop the app at startup.
- Memory: rejected requests are not stored; a client never holds more timestamps than its limit and the
  global list never more than the global limit; expired entries are swept once a minute; the client table
  holds at most 10,000 entries in total (9,999 clients plus one shared overflow bucket that new clients use
  when the table is full; nobody is evicted).

**What this means on Render.** No proxy is trusted, because Render does not document what it needs:

- Render's [DDoS article](https://render.com/articles/how-render-handles-ddos-attacks) says all traffic passes
  through Cloudflare and Render's load balancers, so the app "sees the proxy's IP by default", and tells apps
  to read `X-Forwarded-For`. It does not say how many entries Render adds or which addresses its proxies use,
  so the real client cannot be picked safely from that header.
- Cloudflare's `True-Client-IP` header is an Enterprise-only Managed Transform that the zone owner turns on
  ([Cloudflare docs](https://developers.cloudflare.com/network/true-client-ip-header/)). On `onrender.com`
  that owner is Render, and Render does not document whether it is on. Public tests by other users suggest
  it is, but that is not proof for this service.
- Render's [private network](https://render.com/docs/private-network) is shared by services in the same
  workspace and region; free web services cannot receive private traffic. Render publishes no address ranges.

So on Render every visitor currently counts against the bucket of the Render proxy connection that delivered
the request. This is stricter than per-visitor limiting and cannot be bypassed with headers; the
300-per-minute global cap applies on top. For a low-traffic demo the cost is that heavy simultaneous use can
see 429s sooner.

To enable per-visitor limits later, first confirm with Render support, in writing: (1) that requests to
`*.onrender.com` web services always carry `True-Client-IP` set by Cloudflare, overwriting any value the
client sent; (2) the address ranges Render's proxies connect from; (3) that nothing else (other services in
the workspace, other tenants) can connect to the service from those ranges. The app logs a one-time warning,
"Ignoring true-client-ip from untrusted peer <address>", which shows the proxy address that Render actually
uses. Then set `TRUSTED_PROXY_CIDRS` to the confirmed ranges in the Render dashboard.

**Accepted risks (portfolio scope):** no authentication, so anyone can call the free API. The rate limiter is
in-memory: it resets on restart and suits one instance. Visitors behind Render share the proxy's bucket (see
above). It stops casual abuse, not a distributed attack. Also:
`/docs` is public; the joblib model file is trusted (pickle files must never be loaded from untrusted sources).

## 10. Future improvements

1. Overfitting: a regularised forest was tested and rejected because it hurt calibration (section 3.5).
   A next step could be a regularised forest plus Platt scaling, if explanations are adapted to the calibrated output.
2. External validity: an 11-input model was validated across the four UCI sites (section 3.6). The served
   13-input model still cannot be, because the other sites lack ca and thal.
3. Compare the path-based explanations with exact TreeSHAP values (the `shap` package) on the dataset.
4. A shared rate-limit store (for example Redis) if the app ever runs on several instances, plus request logging without personal data.
5. Retrain under the latest scikit-learn and save to a portable format (skops or ONNX) instead of pickle.
6. Map the Kaggle codes back to clinical labels after checking them against the UCI source.
