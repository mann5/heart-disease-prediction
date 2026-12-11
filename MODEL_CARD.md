# Model Card: CardioRisk Random Forest

## Model details

| | |
|---|---|
| Model | `RandomForestClassifier` (scikit-learn 1.9.1) |
| Parameters | `n_estimators=100`, `max_depth=10`, `random_state=42`, other settings default |
| Input | 13 numeric clinical features, unscaled |
| Output | Probability of heart disease, 0/1 prediction at a 0.5 threshold, risk band |
| File | `models/random_forest.joblib` (trained during the original internship project, unchanged) |

## Intended use

An educational and portfolio demonstration of deploying a classical ML model as a web API.
**Not intended for clinical use**, diagnosis, triage or any decision about a real patient.

## Training data

- UCI Heart Disease (Cleveland) data, Kaggle `heart.csv` copy: 303 patients, 13 features, binary `target`.
- No missing values. One duplicated row (rows 163 and 164) was kept to stay identical to the original analysis.
- Split: stratified 80/20, `random_state=42` → 242 training and 61 test patients.
- SHA-256 of the CSV is recorded in `models/model_metadata.json`.

### Label direction

In this copy, `target = 1` behaves like the **healthy** group:

| Group mean | target = 0 | target = 1 |
|---|---|---|
| Age | 56.6 | 52.5 |
| Max heart rate (thalach) | 139.1 | 158.5 |
| ST depression (oldpeak) | 1.59 | 0.58 |
| Major vessels (ca) | 1.17 | 0.36 |

Of the 99 patients with exercise-induced angina, 76 are `target = 0`. The class sizes (138 / 165) also
closely match the original UCI counts of diseased / healthy patients. The API therefore treats
`target = 0` as heart disease (`DISEASE_CLASS = 0` in `app/model.py`). The original internship report
used the opposite reading.

### Feature encoding

Coded fields (`cp`, `restecg`, `slope`, `ca`, `thal`) follow the Kaggle file, which is re-coded from the
original UCI values: `cp` runs 0–3 instead of 1–4, `ca` includes the value 4 (5 rows) and `thal`
includes 0 (2 rows). In the UCI source these extra values stood for missing data. The API accepts every
value present in the training data.

## Evaluation

Computed by `scripts/evaluate_model.py` on the 61-patient test set, with heart disease as the positive class.

| Metric | Value |
|---|---|
| ROC-AUC | 0.9129 |
| 5-fold stratified CV ROC-AUC | 0.9039 ± 0.0448 |
| Accuracy | 0.8361 |
| Precision | 0.9500 |
| Recall (sensitivity) | 0.6786 |
| F1 | 0.7917 |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted healthy | Predicted disease |
|---|---|---|
| Actual healthy (33) | 32 | 1 |
| Actual disease (28) | 9 | 19 |

Top features by Gini importance: `cp` 0.158, `thalach` 0.119, `oldpeak` 0.113, `thal` 0.107, `chol` 0.088.

## Limitations

- **Small data.** 303 patients from one hospital (Cleveland, 1988). The test set has 61 patients, so
  metrics carry wide uncertainty (CV standard deviation ≈ 0.045 ROC-AUC).
- **Misses some disease at the default threshold.** Recall is 68%: 9 of 28 test patients with disease were
  predicted healthy. The Medium band (40–70%) flags borderline cases; lowering the threshold would
  trade precision for recall.
- **Probabilities are not calibrated.** Random Forest vote shares often reach 0% or 100%; treat them as
  scores, not exact risks.
- **Population bias.** About 68% of the patients are male, and the data reflects one US clinic in the
  1980s. Performance on other populations is unknown.
- **Re-coded features.** The Kaggle encoding differs from the UCI documentation, so values from other
  sources must be mapped carefully.

## Ethical considerations

Every prediction is returned with a disclaimer. The service stores no input data. A real clinical tool
would need prospective validation, calibration, fairness analysis and regulatory approval.

## How to reproduce

```bash
pip install -r requirements-dev.txt
python scripts/evaluate_model.py   # rewrites models/model_metadata.json
pytest
```
