# Heart Disease Prediction Using Machine Learning

Classification models and comparative analysis for predicting heart disease from 13 clinical features
(UCI Heart Disease dataset, 303 patients). Built during my AI internship with EdiGlobe (Dec 2025 – Feb 2026).

**Models:** Logistic Regression · Decision Tree · Random Forest · Neural Network (MLP)
**Metrics:** Accuracy · Precision · Recall · F1-Score · ROC-AUC

![ROC curves](reports/figures/roc_curves.png)

## Results (hold-out test set, 61 patients)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8033 | 0.7692 | 0.9091 | 0.8333 | 0.8690 |
| Decision Tree | 0.7869 | 0.7500 | 0.9091 | 0.8219 | 0.8176 |
| **Random Forest** | **0.8361** | **0.7805** | **0.9697** | **0.8649** | **0.9129** |
| Neural Network | 0.7869 | 0.7941 | 0.8182 | 0.8060 | 0.8301 |

5-fold stratified cross-validation (ROC-AUC, mean ± std):
Random Forest 0.904 ± 0.045 · Logistic Regression 0.890 ± 0.047 · Neural Network 0.873 ± 0.054 · Decision Tree 0.747 ± 0.057

**Random Forest is the best model** (ROC-AUC ≈ 0.91 on the test set, ≈ 0.90 in cross-validation), with
Logistic Regression as a close, more interpretable runner-up.

### Most important features (Random Forest, Gini importance)

| Rank | Feature | Importance |
|---|---|---|
| 1 | cp (chest pain type) | 0.158 |
| 2 | thalach (max heart rate) | 0.119 |
| 3 | oldpeak (ST depression) | 0.113 |
| 4 | thal (thalassemia) | 0.107 |
| 5 | chol (cholesterol) | 0.088 |
| 6 | ca (major vessels) | 0.086 |
| 7 | age | 0.077 |

The top five features account for about 58% of the model's importance.

### Strongest correlations with the target

exang −0.44 · cp +0.43 · oldpeak −0.43 · thalach +0.42 · ca −0.39 · slope +0.35

## Project structure

```
heart-disease-prediction/
├── data/heart.csv                     # UCI Heart Disease dataset (303 × 14)
├── notebooks/
│   └── Heart_Disease_Prediction.ipynb # full walkthrough with outputs and plots
├── src/
│   ├── config.py      # paths, seed, feature lists
│   ├── data.py        # loading, stratified 80/20 split, scaling
│   ├── eda.py         # exploratory analysis + plots
│   ├── models.py      # the 4 model configurations + GridSearch grid
│   ├── evaluate.py    # metrics, confusion matrices, ROC curves, feature importance
│   ├── train.py       # end-to-end pipeline
│   └── predict.py     # prediction function for new patients
├── models/            # saved models (.joblib)
├── reports/
│   ├── figures/       # all generated plots
│   └── *.csv / *.json # metrics, CV results, feature importance, grid search
└── docs/Heart_Disease_Prediction_Report.pdf
```

## ML pipeline

1. **Data understanding & cleaning** — 303 samples, 13 features, no missing values; 165 with disease (54.5%), 138 without (45.5%).
2. **EDA** — target distribution, feature distributions by class, categorical breakdowns, correlation matrix.
3. **Preprocessing** — stratified 80/20 train/test split; `StandardScaler` for Logistic Regression and the neural network; original scale for tree models.
4. **Training**
   - Logistic Regression: `max_iter=1000`, `solver='lbfgs'`, L2
   - Decision Tree: `max_depth=5`, `criterion='gini'`
   - Random Forest: `n_estimators=100`, `max_depth=10`
   - Neural Network (MLP): layers `(64, 32, 16)`, `relu`, `adam`, `max_iter=1000`
   - All with `random_state=42`
5. **Evaluation** — five metrics, confusion matrices, ROC curves, 5-fold cross-validation, GridSearchCV tuning for Random Forest, feature importance.

## How to run

```bash
pip install -r requirements.txt

# full pipeline: EDA, training, evaluation, tuning, saving models and figures
python src/train.py

# predict for an example patient using the saved model
python src/predict.py
```

Or open `notebooks/Heart_Disease_Prediction.ipynb` in Jupyter.

### Predicting for a new patient

```python
from predict import predict_patient   # run from inside src/

predict_patient({
    "age": 57, "sex": 1, "cp": 2, "trestbps": 130, "chol": 236, "fbs": 0,
    "restecg": 1, "thalach": 174, "exang": 0, "oldpeak": 0.0,
    "slope": 2, "ca": 0, "thal": 2,
})
# {'prediction': 1, 'probability': 0.8861, 'risk_band': 'High', ...}
```

Risk bands: Low (0–40%), Medium (40–70%), High (70–100%).

## Tech stack

Python 3.8+ · pandas · numpy · scikit-learn · matplotlib · seaborn · joblib · Jupyter

## Note on the numbers

This repository was rebuilt in December 2026 from the original project report (`docs/`), after the original
code was lost. The data, pipeline and model settings follow the report, and the overall conclusions hold:
Random Forest ranks first, ROC-AUC is about 0.90, and chest pain type, max heart rate and ST depression are top predictors.
The exact per-model test scores differ from the report's table because they depend on the precise random split,
and the figures above are the ones this code actually produces.

## Disclaimer

For research and educational purposes only. This model must not be used as the sole basis for medical
decisions. Always consult qualified healthcare professionals.
