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

Heart disease is the positive class and the threshold is 0.40 unless stated. Every number in this card is
labelled with the patients it was measured on:

| Label | Patients | What it measures |
|---|---|---|
| **Train** | 242 training patients, scored by the model that learned them | How well the model fits data it has seen. Not a generalisation estimate |
| **Train-CV** | 242 training patients, cross-validated | Each patient is scored by a model that did not see them. **The primary validation result** |
| **303-CV** | All 303 patients, cross-validated | Includes the 61 test patients. **Not an independent estimate**; kept only for comparison with the original project |
| **Test** | 61 held-out patients | Never used to fit the model, but not fully independent of development. The original project chose the Random Forest by its test ROC-AUC (direct use, see "Model selection"), and the 0.40 threshold was first chosen on 303-CV, whose folds contained these patients (indirect use). The later threshold re-check, calibration check and overfitting study used Train-CV only; for those, test results were reported, not used to decide |

| Metric | Train-CV, 10×5-fold (primary) | Train-CV, single 5-fold | Test (61) |
|---|---|---|---|
| ROC-AUC, pooled out-of-fold | 0.895 | 0.887 | 0.913 |
| ROC-AUC, mean of folds (SD) | 0.895 (SD 0.050, 50 folds) | 0.877 (SD 0.064, 5 folds) | – |
| Recall | 0.842 | 0.809 | 0.714 |
| Precision | 0.755 | 0.748 | 0.800 |
| Accuracy | 0.804 | 0.789 | 0.787 |
| F1 | 0.796 | 0.777 | 0.755 |
| Brier score | 0.131 | 0.136 | 0.129 |

Train accuracy is 1.000: the forest fits its training patients perfectly, which is why Train numbers are
never used as performance estimates.

How the columns are computed. **10×5-fold**: 10 repeats of stratified 5-fold CV, as in the overfitting
study; metrics are computed on each repeat's out-of-fold predictions and averaged over the repeats
(`reports/tuning/summary.json`, `baseline_v1_1_0`). **Single 5-fold**: one stratified 5-fold split, seed 42
(`threshold_selection` and `calibration` in `models/model_metadata.json`). **Pooled out-of-fold ROC-AUC**
scores all out-of-fold predictions together; **mean of folds** averages the ROC-AUC of each fold, and its
standard deviation shows how much a single fold can vary. The two are close but not the same number. The
single-run fold mean and SD, and the 10×5 fold spread, come from `scripts/reproduce_audit_metrics.py` (`reports/audit/audit_metrics.json`). **Test**: `metrics` in `models/model_metadata.json`.

**303-CV, for comparison only** (`cross_validation` and `metrics.cv_roc_auc_*` in the metadata): pooled
out-of-fold ROC-AUC 0.901; mean of folds 0.904 (SD 0.045, 5 folds); at 0.40, recall 0.841, precision 0.800,
accuracy 0.832, F1 0.820. Its validation folds contain the 61 test patients, and the 0.40 threshold was first
chosen from it, so it is not an independent validation estimate and is not this project's headline result.

Test confusion matrix at threshold 0.40 (rows = actual, columns = predicted):

| | Predicted healthy | Predicted disease |
|---|---|---|
| Actual healthy (33) | 28 | 5 |
| Actual disease (28) | 8 | 20 |

Risk bands on the test set: Low = 28 healthy / 8 disease, Medium = 5 / 8, High = 0 / 12.

### Model selection

The original pipeline (`src/train.py`) trained four models and kept the Random Forest because it had the
highest ROC-AUC **on the test set**. Choosing a model by its test score makes that score optimistic, so treat
the 0.913 test ROC-AUC as a favourable estimate.

Compared on Train-CV instead (the same 10×5 folds as the overfitting study, mean of folds, original model
settings, scaling fitted inside each fold), the four models rank by mean-of-folds ROC-AUC: Logistic
Regression 0.896, Random Forest 0.895, neural network 0.873, decision tree 0.761. By pooled out-of-fold
ROC-AUC (averaged over the 10 repeats) Logistic Regression and the Random Forest are both 0.895. The forest
scored higher than Logistic Regression in 29 of the 50 folds and lower in 21. **The Random Forest is
therefore not shown to be the best model: it is practically tied with Logistic Regression on this data** (no
formal significance test was run). All of these figures are produced by `scripts/reproduce_audit_metrics.py` (`reports/audit/audit_metrics.json`).

Keeping the Random Forest is still a defensible project decision. It performs as well as the best alternative on
Train-CV; this repository's goal is to deploy and document the model from the original project, not to
re-select it; and the explanations, calibration check, overfitting study and tests are all built around it.
Switching models would change every prediction without a demonstrated gain. The original model choice was
not redone.

### Decision threshold

The API says "heart disease likely" at a probability of 0.40 or above; the original model used 0.5.

**History.** 0.40 was first chosen from a threshold sweep on 303-CV, where it had the best accuracy and F1.
That sweep included the test patients, so the original choice was not leakage-free. The threshold was later
re-checked on Train-CV without test labels:

| Threshold | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|
| 0.30 | 0.903 | 0.681 | 0.776 | 0.764 |
| 0.35 | 0.871 | 0.721 | 0.789 | 0.788 |
| **0.40 (used)** | **0.842** | **0.755** | **0.796** | **0.804** |
| 0.45 | 0.815 | 0.798 | 0.806 | 0.822 |
| 0.50 | 0.768 | 0.826 | 0.796 | 0.821 |

(Train-CV, 10×5-fold, averaged over repeats; `reports/tuning/summary.json`.)

On Train-CV, 0.40 is **not** the best cut-off by accuracy or F1: 0.45 is (accuracy 0.822 vs 0.804, F1 0.806
vs 0.796). A single 5-fold run puts the F1 optimum at 0.35 instead, which shows how unstable the optimum is
on 242 patients. 0.40 keeps more recall than 0.45 (0.842 vs 0.815).

**Why 0.40 is kept.** It is a recall-first policy choice: missing a patient with disease is treated as worse
than a false alarm, and 0.40 is the start of the Medium risk band, so the yes/no label and the band never
disagree. It is not an objectively optimal threshold.

On the test set (reported only), 0.40 gives recall 0.714 and accuracy 0.787; 0.5 gives recall 0.679 and
accuracy 0.836 (9 → 8 missed). With only 28 disease cases, one patient moves recall by 3.6 points.

Top features by Gini importance (from the training fit): `cp` 0.158, `thalach` 0.119, `oldpeak` 0.113, `thal` 0.107, `chol` 0.088.

### Calibration

Calibration asks whether a predicted 30% really means about 30 in 100 such patients have disease.
It was checked on Train-CV (single 5-fold run on the 242 training patients), so no test labels were used
(`scripts/evaluate_model.py`, figure `reports/figures/calibration_curve.png`).

| Method (Train-CV, single 5-fold) | Brier score | Expected calibration error | ROC-AUC |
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
`n_estimators` (100–500) were compared with v1.1.0. Metrics at the 0.40 threshold (Train = scores on each
fold's own training patients, so they show fit, not generalisation; Train-CV = 10×5-fold averages):

| Configuration | Leaves/tree | Train AUC | Train-CV AUC | Gap | Train acc | Train-CV acc | Train-CV recall | Train-CV precision | Train-CV Brier | Train-CV ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| **v1.1.0: depth 10, leaf 1, 100 trees (kept)** | 34 | 1.000 | 0.895 | 0.105 | 100% | 80.4% | 84.2% | 75.5% | 0.131 | **0.039** |
| leaf 4, 300 trees | 17 | 0.983 | 0.904 | 0.079 | 92.8% | 80.8% | 84.9% | 75.8% | **0.128** | 0.064 |
| depth 6, leaf 8, 500 trees (best Train-CV AUC) | 10 | 0.961 | **0.907** | 0.054 | 87.4% | 80.2% | 85.7% | 74.5% | 0.131 | 0.082 |
| depth 3, leaf 12, 100 trees (simplest) | 6 | 0.944 | 0.904 | **0.040** | 84.7% | 79.6% | 86.1% | 73.5% | 0.136 | 0.099 |

Findings:

- Regularising (bigger leaves, shallower trees) cuts the train–validation AUC gap from 0.105 to as low as 0.040,
  and Train-CV ROC-AUC rises by about 0.01 (better in roughly 40 of the 50 folds).
- At the decision threshold, accuracy, recall and precision change by less than one percentage point, so the
  yes/no decisions barely change.
- Calibration gets clearly worse: bigger leaves average more patients and pull every probability toward 50%.
  ECE rises from 0.039 to 0.06–0.10, against a repeat-to-repeat noise of about ±0.008.
- The selection rule coded in `scripts/tune_model.py` was set before the grid was run: keep configurations
  whose Train-CV AUC is within one standard error (0.021) of the best and not below v1.1.0 on the same folds, then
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
| Train-CV, single 5-fold, 242 training patients (used for decisions) | 0.136 | 0.005 | 0.116 | 0.248 | −0.001 | 0.45 |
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

### Multi-hospital validation study (December 2026, model kept)

The served model was compared with two candidate models built from more patients. Code:
`scripts/multisite_study.py`; results: `reports/multisite/results.json`; data and licences: `data/uci/README.md`.
Research only: nothing in the API changed.

- **Option A:** the four UCI Heart Disease hospitals (Cleveland 303, Hungary 293, Long Beach VA 199,
  Switzerland 123 = **918 patients** after removing 2 exact duplicates), using the **11 inputs** all four
  recorded (ca and thal are missing for most non-Cleveland patients).
- **Option B:** option A plus the Z-Alizadeh Sani cohort from Tehran (303 patients, angiography, at least 50%
  narrowing) = **1,221 patients**, using the **6 inputs** both share: age, sex, chest pain type, resting blood
  pressure, fasting blood sugar and resting ECG. It loses max heart rate, exercise angina, ST depression,
  slope and cholesterol.
- **Validation:** one frozen test set (the served model's own 61 Cleveland test patients plus 20% of every
  other source, stratified); nested stratified CV (5 outer folds x 2 repeats, 3-fold randomised search inside)
  on training patients only; 7 models compared (logistic regression, random forest, extra trees, HistGB,
  XGBoost, LightGBM, RBF SVM); threshold and calibration chosen on training out-of-fold predictions; one look
  at the test set with bootstrap 95% intervals.

| On the same 184 UCI test patients | A: 918 patients, 11 inputs | B: 1,221 patients, 6 inputs |
|---|---|---|
| Nested CV ROC-AUC (training patients) | 0.878 | 0.837 |
| Test ROC-AUC (95% CI) | 0.853 (0.79-0.91) | 0.807 (0.74-0.87) |
| Test PR-AUC | 0.862 | 0.816 |
| Accuracy / precision / recall / specificity / F1 | 0.766 / 0.776 / 0.814 / 0.707 / 0.794 | 0.739 / 0.737 / 0.824 / 0.634 / 0.778 |
| Brier / ECE / calibration slope | 0.153 / 0.074 / 0.99 | 0.178 / 0.088 / 0.92 |

Logistic regression was chosen in both options (all 7 models were within 0.013 ROC-AUC). On the served
model's 61 Cleveland test patients, ROC-AUC was **0.913 for the served model**, 0.852 for A and 0.784 for B
(paired bootstrap: served minus A +0.061, 95% CI -0.004 to +0.136; served minus B +0.129, +0.026 to +0.239).
Leaving one hospital out (training patients only, hyperparameters re-tuned without the held-out hospital), A scored
ROC-AUC 0.88 (Cleveland), 0.90 (Hungary), 0.75 (Switzerland) and 0.75 (Long Beach). B transferred poorly between
countries (trained on UCI, tested on Tehran training patients: ROC-AUC 0.77 but recall 0.39 at 0.5).

**Decision:** B was rejected, and the served model was kept because it ranks Cleveland patients best using ca
and thal. A is kept as evidence of how an 11-input model behaves at hospitals it never saw. The served
model itself still has no validation outside Cleveland.

### Per-prediction explanations

`POST /predict` returns the five features that moved each estimate most, computed by following every
tree's decision path from the root (the average training disease rate, 0.45) to the leaf and crediting each
split's change in probability to its feature. The contributions of all 13 features add up exactly to
the prediction (checked in the tests). The method is fast and dependency-free, but it is not SHAP: credit
can depend on split order, and the explanation describes the model's behaviour, not medical causation.

## Limitations

- **Recall is not good enough for screening.** On the test set (recall 0.71), 8 of 28 disease cases
  (about 2 in 7) are missed, and all 8 fall in the Low band. On Train-CV, recall is 0.81 (single 5-fold) to
  0.84 (10×5 average), so about 1 in 5 to 1 in 6 disease cases are missed. A real screening tool would need much higher
  sensitivity and prospective validation.
- **Small data.** 303 patients from one hospital (Cleveland, 1988). Test-set metrics carry wide uncertainty,
  and Train-CV ROC-AUC varies a lot between folds: SD 0.050 across the 50 folds of 10×5 CV (range 0.78–0.99)
  and SD 0.064 across a single 5-fold run (range 0.78–0.95; both in `reports/audit/audit_metrics.json`). The often-quoted ±0.045 is the fold SD of
  303-CV, which includes the test patients.
- **Overfitting.** `max_depth=10` reaches 100% Train accuracy against about 80% Train-CV accuracy. Regularised forests close the gap but give less reliable probabilities (see "Overfitting study").
- **Test ROC-AUC is optimistic, and the model choice is not established.** The original project chose the
  Random Forest by its test score, and on Train-CV it is tied with Logistic Regression (see "Model selection").
- **Calibration is only roughly checked.** On Train-CV (single 5-fold), predicted and observed
  disease rates differ by about 4 points on average (expected calibration error 0.038), and the model slightly
  under-states risk between 60% and 80%. The 61-patient test set is too small to confirm this (ECE 0.093,
  with 7 to 21 patients per bin). Scores at or below 2% or at or above 98% are much rarer for patients the
  model has not seen: 3 of 61 on the test set (4.9%) and 15 of 242 out-of-fold on Train-CV (6.2%). The
  earlier figure of "about 1 in 6" counted all 303 patients, including the 242 training patients, of whom
  46 (19%) get such scores because the model has memorised them (`reports/audit/audit_metrics.json`). Read extreme scores as "very likely /
  very unlikely", not exact risks.
- **Population bias.** About 68% of patients are male. On Train-CV (single 5-fold) at the 0.40 threshold:
  men (165 patients, 89 with disease) recall 0.81 (72 of 89), specificity 0.70 (53 of 76), ROC-AUC 0.86;
  women (77 patients, 21 with disease) recall 0.81 (17 of 21), specificity 0.88 (49 of 56), ROC-AUC 0.92.
  Recall is similar; men receive more false alarms. With only 21 women with disease these figures are very
  uncertain, and this is not a fairness assessment (counts in `reports/audit/audit_metrics.json`). Performance on other populations is unknown.
- **No external validation of the served model.** It needs ca and thal, which the other UCI hospitals
  mostly did not record, so it cannot be tested there. An 11-input model tested across four hospitals
  dropped to ROC-AUC 0.75 at two of them (see "Multi-hospital validation study").
- **Re-coded features.** The Kaggle encoding differs from the UCI documentation, so values from other
  sources must be mapped carefully.

## Ethical considerations

Every prediction is returned with a disclaimer. The application does not intentionally store patient inputs:
each request is used for one prediction and is not written to a file or database. This is not an absolute
privacy guarantee: the rate limiter keeps a client's IP address in memory until the first cleanup after it has been
idle for a minute (cleanup runs at most once a minute, when a request arrives), uvicorn writes an access-log line per request (connecting address, method, path, status), and the hosting provider keeps
its own request logs. A real clinical tool
would need prospective validation, calibration on the target population, fairness analysis and regulatory approval.

## How to reproduce

```bash
pip install -r requirements-dev.txt
python scripts/evaluate_model.py   # rewrites models/model_metadata.json
python scripts/tune_model.py       # optional, ~30 min: the overfitting study in reports/tuning/
python scripts/multisite_study.py  # ~6 min: multi-hospital study in reports/multisite/
python scripts/reproduce_audit_metrics.py  # ~15 s: model comparison, fold spreads, threshold sweeps,
                                           # extreme scores and sex breakdown in reports/audit/
pytest
```
