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

**How to read the CV column.** The "5-fold CV (303)" column uses all patients, including the 61 test
patients. It is reported for comparison only and is never used to choose anything. Choices are made on
CV of the 242 training patients alone, where accuracy at 0.40 is about 80% rather than 83%.

**Historical test-set selection (original project).** The original pipeline (`src/train.py`) trained four
models and picked the Random Forest because it had the highest ROC-AUC *on the test set*. Choosing a model
by its test score makes that same test score optimistic, so treat the 0.913 test ROC-AUC as a slightly
favourable estimate. Training-only CV puts the forest at about 0.89–0.90. Everything added since (the threshold,
the calibration check, the overfitting study and the Brier score breakdown) uses training-only CV for its
decisions, and the test set is only reported. The original model choice was not redone, because that
would mean retraining.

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

### Overfitting study (v1.2.0 review, model kept)

The forest reaches 100% training accuracy, so a tuning study checked whether a more regularised forest
generalises better (`scripts/tune_model.py`, results in `reports/tuning/`, chart
`reports/figures/overfitting_study.png`). It used only the 242 training patients: every setting was scored
on the same 10 repeats of stratified 5-fold cross-validation, so the 61 test patients played no part.
504 combinations of `max_depth` (3–None), `min_samples_leaf` (1–12), `min_samples_split` (2–20) and
`n_estimators` (100–500) were compared with v1.1.0. Metrics at the 0.40 threshold:

| Configuration | Leaves/tree | Train AUC | CV AUC | Gap | Train acc | CV acc | CV recall | CV precision | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| **v1.1.0: depth 10, leaf 1, 100 trees (kept)** | 34 | 1.000 | 0.895 | 0.105 | 100% | 80.4% | 84.2% | 75.5% | 0.131 | **0.039** |
| leaf 4, 300 trees | 17 | 0.983 | 0.904 | 0.079 | 92.8% | 80.8% | 84.9% | 75.8% | **0.128** | 0.064 |
| depth 6, leaf 8, 500 trees (best CV AUC) | 10 | 0.961 | **0.907** | 0.054 | 87.4% | 80.2% | 85.7% | 74.5% | 0.131 | 0.082 |
| depth 3, leaf 12, 100 trees (simplest) | 6 | 0.944 | 0.904 | **0.040** | 84.7% | 79.6% | 86.1% | 73.5% | 0.136 | 0.099 |

Findings:

- Regularising (bigger leaves, shallower trees) cuts the train–validation AUC gap from 0.105 to as low as 0.040,
  and CV ROC-AUC rises by about 0.01 (better in roughly 40 of the 50 folds).
- At the decision threshold, accuracy, recall and precision change by less than one percentage point, so the
  yes/no decisions barely change.
- Calibration gets clearly worse: bigger leaves average more patients and pull every probability toward 50%.
  ECE rises from 0.039 to 0.06–0.10, against a repeat-to-repeat noise of about ±0.008.
- The selection rule coded in `scripts/tune_model.py` was set before the grid was run: keep configurations
  whose CV AUC is within one standard error (0.021) of the best and not below v1.1.0 on the same folds, then
  choose the simplest (fewest leaves per tree). The rule turned out to be loose: 500 of the 504 configurations
  passed it. It selected depth 3, leaf 12, 100 trees (`chosen` in `reports/tuning/summary.json`).
- Calibration was not part of the coded rule. After reviewing the results, the rule's choice was overridden
  because its probabilities were less well calibrated than v1.1.0 (ECE 0.099 vs 0.039, Brier 0.136 vs 0.131,
  same 10x5 CV). This was a judgement made after seeing the results, not a pre-set condition.

**Decision:** v1.1.0 is kept. The API shows users a probability and a risk band, so trustworthy
probabilities matter more than a 0.01 AUC gain that doesn't change decisions. The test set was never used to
make this decision.

The threshold was re-checked on the same training-only CV (v1.1.0, averaged over the 10 repeats). It did not
confirm 0.40 as the best cut-off: 0.45 gave better accuracy (0.822 vs 0.804) and F1 (0.806 vs 0.796), while
0.40 kept better recall (0.842 vs 0.815). 0.40 is retained as a recall-first policy choice that matches the
start of the Medium risk band, so the yes/no label and the band never disagree.
Note that the "83% cross-validated accuracy" quoted elsewhere comes from CV on all 303 patients, which
includes the test patients. On the 242 training patients alone it is about 80%.

### Brier score and its decomposition

The **Brier score** is the mean squared difference between the predicted disease probability and what
happened (1 = disease, 0 = healthy). Lower is better: 0 is perfect, and always predicting the base rate
scores the "uncertainty" below. It rewards **both** good calibration and good separation, so it is **not a
pure calibration metric**. ECE (calibration only) and ROC-AUC (ranking only) cover the two halves separately.

The raw score is exact. To see where it comes from, `brier_decomposition()` in `scripts/evaluate_model.py`
splits it with Murphy's decomposition, using **10 equal-width probability bins** (0–0.1, …, 0.9–1.0):

- **Reliability** = Σ (share of patients in bin) × (mean prediction − observed disease rate)². This is the
  calibration part. Lower is better.
- **Resolution** = Σ (share in bin) × (observed rate in bin − overall rate)². This measures how well the model
  sorts patients into groups with different real risk. Higher is better, and it is what moves with ROC-AUC.
- **Uncertainty** = overall rate × (1 − overall rate). It is fixed by the data, and no model changes it.
- **Binning remainder** = Brier − (reliability − resolution + uncertainty). The identity is exact only if every
  prediction in a bin is identical. Here they vary within each bin, so a small remainder is left over. It is
  reported, never hidden, and it shrinks with narrower bins.
- **Brier skill score** = 1 − Brier / uncertainty: 0 means no better than always guessing the base rate,
  and 1 means perfect.

| Served model | Brier | Reliability | Resolution | Uncertainty | Remainder | Skill score |
|---|---|---|---|---|---|---|
| 5-fold CV, 242 training patients (used for decisions) | 0.136 | 0.005 | 0.116 | 0.248 | −0.001 | 0.45 |
| Hold-out test, 61 patients (reported only) | 0.129 | 0.027 | 0.143 | 0.248 | −0.003 | 0.48 |

In plain words, almost all of the model's Brier error is the part it can't separate (0.248 − 0.116), and only
0.005 comes from miscalibration. That fits the ECE of 0.038. On the test set, reliability looks worse (0.027),
but with 61 patients spread over 10 bins most bins hold only a handful of patients, so that figure is
noisy.

The overfitting study (`reports/tuning/`) reports the same breakdown for every configuration (10x5 CV on
training patients, averaged over repeats):

| Configuration | Brier | Reliability | Resolution | Skill score | ECE (5 bins) |
|---|---|---|---|---|---|
| v1.1.0 (depth 10, leaf 1, 100 trees) | 0.131 | 0.005 | 0.122 | 0.472 | 0.039 |
| leaf 4, 300 trees | 0.128 | 0.009 | 0.128 | 0.485 | 0.064 |
| depth 6, leaf 8, 500 trees | 0.131 | 0.014 | 0.131 | 0.473 | 0.082 |
| depth 3, leaf 12, 100 trees | 0.136 | 0.017 | 0.128 | 0.450 | 0.099 |

Regularising trades calibration for separation. For leaf 4 the trade is slightly positive overall (skill
0.485 vs 0.472, a difference about the size of the CV noise), while for the most regularised models
reliability grows faster than resolution. The model was kept because users see the probability itself,
and its calibration error would rise by about two thirds (ECE 0.039 → 0.064).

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
- **Overfitting.** `max_depth=10` reaches 100% training accuracy against about 80% cross-validated on the training
  patients. Regularised forests close the gap but give less reliable probabilities (see "Overfitting study").
- **Test ROC-AUC is slightly optimistic.** The original project chose the Random Forest by its test score
  (see "Historical test-set selection").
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
python scripts/tune_model.py       # optional, ~30 min: the overfitting study in reports/tuning/
pytest
```
