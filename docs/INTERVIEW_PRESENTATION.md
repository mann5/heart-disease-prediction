# CardioRisk: Interview Presentation Outline

A 5–7 minute walkthrough, with a 2-minute version at the end. Open the live app
(https://cardiorisk-api-kn3c.onrender.com) a minute before the interview so the free instance is awake.

## Slide 1 · Title (15 s)
- **CardioRisk: a deployed heart disease risk API**
- Mann Sharma · Python, scikit-learn, FastAPI, Docker, Render
- One line: "I took my internship ML model from a notebook to a tested, documented, live web service."

## Slide 2 · Problem and motivation (30 s)
- Heart disease is a leading cause of death; early risk flags help prioritise care.
- My internship produced a good model, but it only ran inside a notebook.
- Goal: make it usable, trustworthy and honest about its limits.

## Slide 3 · Data (40 s)
- UCI Heart Disease (Cleveland), 303 patients, 13 clinical features.
- **Story to tell:** while testing, I found the Kaggle copy's label is inverted (`target=1` is the healthy group).
  Evidence: that group is younger, has a higher max heart rate, and less angina and ST depression.
  I corrected it in the API and documented it, rather than shipping clinically backwards predictions.

## Slide 4 · Model (60 s)
- Compared Logistic Regression, Decision Tree, Random Forest and MLP. Random Forest won on ROC-AUC.
- Metrics (disease = positive): ROC-AUC 0.913 on the test set, 0.904 ± 0.045 in 5-fold CV.
- **Threshold choice:** moved from 0.5 to 0.40, checked with cross-validation on the training
  split only (no test labels): recall 0.74 → 0.81 at the same accuracy. Across all 303 patients, CV recall is 0.84. In healthcare, a missed case costs more than a false alarm.
- Be upfront about misses, and say which number you mean: 8 of 28 test patients with disease (about 2 in 7,
  recall 0.71) and about 1 in 6 in cross-validation (recall 0.84). Either way, it is not a screening tool.

## Slide 5 · Architecture (60 s)
- Diagram: Browser → FastAPI (Pydantic validation) → Random Forest in memory → JSON.
- Model loaded once at startup; metrics come from a generated JSON file (single source of truth).
- Endpoints: `POST /predict`, `GET /model-info`, `GET /health`; Swagger docs at `/docs`.

## Slide 6 · Engineering quality (60 s)
- 40 pytest tests: validation edge cases, label-direction sanity check, metric reproduction.
- CI on GitHub Actions: tests, Docker build and a container smoke test.
- Docker: slim, non-root image with a health check. Render deploys automatically only after CI passes.
- Security: strict input types, CSP and other headers, no input echoed back in errors, per-IP rate limit (429).
- Bug I found and fixed: sending `NaN` crashed the error handler with a 500; it now returns a 422.

## Slide 7 · Live demo (60 s)
1. Load the "High" example and press Assess risk: High band, with the meter and the interpretation.
2. Load "Medium": 44.7%, "likely". Explain the 40% threshold, then the "Why this result" bars: chest pain type pushes it up, normal thal and no blocked vessels pull it down.
3. Open `/docs` and run `/predict` with `age: 150` to show the 422 validation error.
4. Scroll to "Model transparency": the limitations are shown in the product itself.

## Slide 8 · Limitations and next steps (40 s)
- Small, old, single-site, 68% male data; overfits (100% training accuracy; regularising it was tested and hurt calibration); calibration only checked on small data.
- Done since: a calibration check (CV ECE 0.038; Platt scaling not worth it) and per-prediction explanations in the API and UI.
- Next: external validation on the other UCI sites, a shallower forest, compare with exact SHAP, a shared rate-limit store.

## Slide 9 · What I learned (30 s)
- Deployment work exposes data problems that notebooks hide (the label flip, version pinning).
- Choosing a threshold is a product decision, not only a modelling one.
- Tests and documentation make a project credible.

---

## 2-minute version
"I built CardioRisk, a live web API that estimates heart disease risk. It started as my internship project,
where a Random Forest reached 0.90 ROC-AUC in cross-validation. I wrapped it in FastAPI with Pydantic
validation, a responsive frontend, 53 tests, CI and Docker, and deployed it on Render. Two things I'm proud of:
I discovered the dataset's label was inverted and fixed it with evidence, and I moved the decision threshold to
improve recall, validated on the training data only so the test set stayed untouched. I'm also clear that it still misses disease cases,
about 2 in 7 on my test set and 1 in 6 in cross-validation, so it's a learning project, not a medical tool."

## Likely questions and short answers
| Question | Answer |
|---|---|
| Why Random Forest? | Best ROC-AUC of the four models, needs no scaling, robust on small tabular data, and gives feature importances. |
| Why ROC-AUC rather than accuracy? | It is threshold-independent and handles class imbalance; I then picked the threshold separately for recall. |
| How do you know the label was flipped? | Group means for age, thalach, oldpeak and ca, the angina split, and class counts matching the UCI originals. |
| How did you avoid overfitting the threshold? | I validated it on CV of the 242 training patients only, so test labels never influenced it. The test set is reported afterwards. |
| Is the model overfitting? | Yes: 100% training vs about 80% CV accuracy on the training patients. I tested 504 regularised settings on training-only CV. They closed the gap and gained about 0.01 AUC, but decisions barely changed and calibration error more than doubled, so I kept the original model. |
| What does the Brier score tell you that ROC-AUC doesn't? | ROC-AUC only checks ranking. The Brier score checks the probabilities themselves. Its decomposition shows my model's error is almost all limited separation (resolution 0.116 out of an uncertainty of 0.248), with very little miscalibration (reliability 0.005). It isn't a pure calibration metric. |
| Any leakage you found? | Yes, in the original project: it picked the Random Forest by test ROC-AUC, so 0.913 is slightly optimistic. Everything I added since chooses using training-only CV. |
| Why not just pick the model with the smallest gap? | The gap is a symptom, not the goal. My pre-set rule used validation AUC only: within one standard error of the best, not below the current model, then the simplest. It picked depth 3 / leaf 12, but after looking at the results I overrode it because its probabilities were worse calibrated (ECE 0.099 vs 0.039), and users see the probability. That calibration check was a judgement after the results, not part of the rule, and the rule was loose: 500 of 504 settings passed it. |
| Are the probabilities trustworthy? | Roughly: in CV, predicted and observed rates differ by about 4 points on average. I compared Platt and isotonic calibration on training-split CV and neither helped enough to justify moving the threshold. |
| How does it explain a prediction? | It follows each tree's path and credits each split's change in probability to its feature. The contributions add up exactly to the prediction, and a test checks that. |
| How would you make it production-grade? | External validation, calibration, monitoring for drift, authentication and rate limits, audit logging, regulatory review. |
| Why pin scikit-learn? | The pickled model fails to load on 1.10. Pinning guarantees the served model is the evaluated one. |
| How does the API handle bad input? | Strict Pydantic schema: types, ranges, no extra fields, finite numbers only. Errors come back as clear 422s. |
