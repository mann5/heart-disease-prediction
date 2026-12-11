# Model Card: CardioRisk Random Forest

## Model details

| | |
|---|---|
| Model | `RandomForestClassifier` (scikit-learn 1.9.1) |
| Parameters | `n_estimators=100`, `max_depth=10`, `random_state=42`, other settings default |
| Input | 13 numeric clinical features, unscaled |
| Output | Probability of heart disease, 0/1 prediction at a 0.40 threshold, risk band |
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

Computed by `scripts/evaluate_model.py`, with heart disease as the positive class.

| Metric | Hold-out test (61) | 5-fold CV, out-of-fold (303) |
|---|---|---|
| ROC-AUC | 0.9129 | 0.9039 ± 0.0448 (per fold) |
| Recall | 0.7143 | 0.8406 |
| Precision | 0.8000 | 0.8000 |
| Accuracy | 0.7869 | 0.8317 |
| F1 | 0.7547 | 0.8198 |
| Brier score | 0.1292 | – |
| Training accuracy | 1.0000 | – |

Test confusion matrix at threshold 0.40 (rows = actual, columns = predicted):

| | Predicted healthy | Predicted disease |
|---|---|---|
| Actual healthy (33) | 28 | 5 |
| Actual disease (28) | 8 | 20 |

Risk bands on the test set: Low = 28 healthy / 8 disease, Medium = 5 / 8, High = 0 / 12.

### Decision threshold

The original model used 0.5. **Selection (leakage-free):** 5-fold CV on the 242 training patients only, no
test labels involved:

| Threshold | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| 0.30 | 0.882 | 0.693 | 0.776 | 0.769 |
| 0.35 | 0.864 | 0.736 | 0.795 | 0.798 |
| **0.40** | **0.809** | **0.748** | **0.777** | **0.789** |
| 0.45 | 0.800 | 0.759 | 0.779 | 0.793 |
| 0.50 | 0.736 | 0.786 | 0.761 | 0.789 |

On training data alone, 0.40 raises recall by 7 points over 0.5 at the same accuracy. It is not the F1 optimum
(0.35 is), but it was kept because it matches the Medium band, so the label and the band never disagree.

**Reporting:** out-of-fold CV on all 303 patients (used only to estimate performance, since these folds include
the test patients):

| Threshold | Recall | Precision | Accuracy |
|---|---|---|---|
| 0.30 | 0.899 | 0.685 | 0.766 |
| 0.35 | 0.877 | 0.742 | 0.805 |
| **0.40** | **0.841** | **0.800** | **0.832** |
| 0.45 | 0.775 | 0.817 | 0.818 |
| 0.50 | 0.739 | 0.823 | 0.809 |

On all 303 patients, 0.40 raises recall by 10 points over 0.5 for a 2-point precision cost. On the small test set it raises recall from 0.68 to 0.71
(9 → 8 missed) and lowers accuracy from 0.84 to 0.79: with only 28 disease cases, one patient moves recall
by 3.6 points, so the cross-validated figures are the more reliable guide.

Top features by Gini importance: `cp` 0.158, `thalach` 0.119, `oldpeak` 0.113, `thal` 0.107, `chol` 0.088.

### Calibration

Calibration asks whether a predicted 30% really means about 30 in 100 such patients have disease.
It was checked with 5-fold cross-validation on the 242 training patients only, so no test labels were used
(`scripts/evaluate_model.py`, figure `reports/figures/calibration_curve.png`).

| Method (5-fold CV, training split) | Brier score | Expected calibration error | ROC-AUC |
|---|---|---|---|
| **None (served model)** | **0.136** | **0.038** | **0.887** |
| Platt scaling (sigmoid) | 0.132 | 0.032 | 0.892 |
| Isotonic regression | 0.136 | 0.039 | 0.882 |

The raw forest is already close to calibrated. Platt scaling helps by less than half a Brier point,
which is within the noise of 242 patients, and would move every probability, the 0.40 threshold and the
risk bands. So the served model stays uncalibrated, and the check is reported instead. On the
hold-out test set the ECE is 0.093, driven by small bins: all 7 patients scored 60–80% had disease.

### Per-prediction explanations

`POST /predict` returns the five features that moved each estimate most, computed by following every
tree's decision path from the root (the average training disease rate, 0.45) to the leaf and crediting each
split's change in probability to its feature. The contributions of all 13 features add up exactly to
the prediction (checked in the tests). The method is fast and dependency-free, but it is not SHAP: credit
can depend on split order, and the explanation describes the model's behaviour, not medical causation.

## Limitations

- **Recall is not good enough for screening.** On the hold-out test set (recall 0.71), 8 of 28 disease cases
  (about 2 in 7) are missed, and all 8 fall in the Low band. In 5-fold cross-validation (recall 0.84) about 16%
  (1 in 6) are missed. A real screening tool would need much higher
  sensitivity and prospective validation.
- **Small data.** 303 patients from one hospital (Cleveland, 1988). Test-set metrics carry wide uncertainty
  (CV ROC-AUC standard deviation ≈ 0.045).
- **Overfitting.** `max_depth=10` reaches 100% training accuracy against about 83% cross-validated.
- **Calibration is only roughly checked.** In 5-fold CV on the training patients, predicted and observed
  disease rates differ by about 4 points on average (expected calibration error 0.038), and the model slightly
  under-states risk between 60% and 80%. The 61-patient test set is too small to confirm this (ECE 0.093,
  with 5 to 21 patients per bin). About 1 in 6 patients get a score at or below 2% or at or above 98%,
  so read extreme scores as "very likely / very unlikely", not exact risks.
- **Population bias.** About 68% of patients are male. In cross-validation at the 0.5 threshold, recall was
  0.73 for men and 0.79 for women (ROC-AUC 0.88 vs 0.92). Performance on other populations is unknown.
- **Re-coded features.** The Kaggle encoding differs from the UCI documentation, so values from other
  sources must be mapped carefully.

## Ethical considerations

Every prediction is returned with a disclaimer. The service stores no input data. A real clinical tool
would need prospective validation, calibration on the target population, fairness analysis and regulatory approval.

## How to reproduce

```bash
pip install -r requirements-dev.txt
python scripts/evaluate_model.py   # rewrites models/model_metadata.json
pytest
```
