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
- Compared Logistic Regression, Decision Tree, Random Forest and MLP. The original project picked the Random
  Forest by **test** ROC-AUC. On training-only CV it ties with Logistic Regression (mean fold ROC-AUC 0.895 vs 0.896), so say
  "tied", not "won", and explain why I kept it (next section of answers).
- Metrics (disease = positive): ROC-AUC 0.895 on training-only CV (primary result) and 0.913 on the 61-patient
  test set (optimistic, because the model was chosen by it).
- **Threshold choice:** moved from 0.5 to 0.40. Be honest about the history: 0.40 was first chosen on CV over
  all 303 patients, which included the test set. Re-checked on training-only CV, 0.45 has better accuracy and
  F1, and 0.40 has better recall (0.84 vs 0.81). I kept 0.40 as a recall-first policy that matches the Medium band.
- Be upfront about misses, and say which number you mean: 8 of 28 test patients with disease (about 2 in 7,
  recall 0.71) and about 1 in 5 to 1 in 6 on training-only CV (recall 0.81 to 0.84). Either way, it is not a
  screening tool.

## Slide 5 · Architecture (60 s)
- Diagram: Browser → FastAPI (Pydantic validation) → Random Forest in memory → JSON.
- Model loaded once at startup; metrics come from a generated JSON file (single source of truth).
- Endpoints: `POST /predict`, `GET /model-info`, `GET /health`; Swagger docs at `/docs`.

## Slide 6 · Engineering quality (60 s)
- 122 pytest tests: validation edge cases, label-direction sanity check, metric reproduction, Brier score checks, no-leakage checks for the audit script, rate-limit spoofing tests.
- CI on GitHub Actions: tests, Docker build and a container smoke test.
- Docker: slim, non-root image with a health check. Render deploys automatically only after CI passes.
- Security: strict input types, CSP and other headers, no input echoed back in errors, rate limit (429) keyed on the connection address, ignoring spoofable forwarding headers, plus a global cap.
- Bug I found and fixed: sending `NaN` crashed the error handler with a 500; it now returns a 422.

## Slide 7 · Live demo (60 s)
1. Load the "High" example and press Assess risk: High band, with the meter and the interpretation.
2. Load "Medium": 44.7%, "likely". Explain the 40% threshold, then the "Why this result" bars: chest pain type pushes it up, normal thal and no blocked vessels pull it down.
3. Open `/docs` and run `/predict` with `age: 150` to show the 422 validation error.
4. Scroll to "Model transparency": the limitations are shown in the product itself.

## Slide 8 · Limitations and next steps (40 s)
- Small, old, single-site, 68% male data; overfits (100% training accuracy; regularising it was tested and hurt calibration); calibration only checked on small data.
- Done since: a calibration check (CV ECE 0.038; Platt scaling not worth it) and per-prediction explanations in the API and UI.
- Done since: a multi-hospital study (918 and 1,221 patients, nested CV, frozen test set). More patients with fewer inputs did worse, so the served model stayed.
- Next: a shallower forest, compare with exact SHAP, a shared rate-limit store.

## Slide 9 · What I learned (30 s)
- Deployment work exposes data problems that notebooks hide (the label flip, version pinning).
- Choosing a threshold is a product decision, not only a modelling one.
- Tests and documentation make a project credible.

---

## 2-minute version
"I built CardioRisk, a live web API that estimates heart disease risk. It started as my internship project,
where a Random Forest reached about 0.89 ROC-AUC on training-only cross-validation, level with Logistic Regression. I wrapped it in FastAPI with Pydantic
validation, a responsive frontend, 122 tests, CI and Docker, and deployed it on Render. Two things I'm proud of:
I discovered the dataset's label was inverted and fixed it with evidence, and I audited my own evaluation: I found
the model and the first threshold had been chosen with test patients involved, and I re-reported everything on
training-only cross-validation. I'm also clear that it still misses disease cases, about 2 in 7 on my test set
and 1 in 5 to 1 in 6 on training-only CV, so it's a learning project, not a medical tool."

## Likely questions and short answers
| Question | Answer |
|---|---|
| Why Random Forest? | Honestly, it is not proven best: it was picked by test ROC-AUC, and on training-only CV it ties with Logistic Regression (mean fold ROC-AUC 0.895 vs 0.896; `scripts/reproduce_audit_metrics.py`). I kept it because it matches the best alternative, needs no scaling, handles small tabular data well, and the explanations, calibration check and tests are built around it. Switching would change every prediction for no demonstrated gain. |
| Why ROC-AUC rather than accuracy? | It is threshold-independent and handles class imbalance; I then picked the threshold separately for recall. |
| How do you know the label was flipped? | Group means for age, thalach, oldpeak and ca, the angina split, and class counts matching the UCI originals. |
| How did you avoid overfitting the threshold? | At first I didn't fully: 0.40 was chosen from CV over all 303 patients, which included the test set. I re-checked it on CV of the 242 training patients only. There 0.45 has better accuracy and F1, and 0.40 better recall, so I kept 0.40 as a recall-first policy matching the Medium band, not as the optimum. |
| Is the model overfitting? | Yes: 100% training accuracy vs about 80% on training-only CV. I tested 504 regularised settings on training-only CV. They closed the gap and gained about 0.01 AUC, but decisions barely changed and calibration error rose (ECE 0.039 to 0.06–0.10), so I kept the original model. |
| What does the Brier score tell you that ROC-AUC doesn't? | ROC-AUC only checks ranking. The Brier score checks the probabilities themselves. Its decomposition shows my model's error is almost all limited separation (resolution 0.116 out of an uncertainty of 0.248), with very little miscalibration (reliability 0.005). It isn't a pure calibration metric. |
| Any leakage you found? | Yes, twice. The original project picked the Random Forest by test ROC-AUC, so 0.913 is optimistic. And my first threshold sweep used CV over all 303 patients, including the test set. Calibration and tuning decisions since then use training-only CV, and my headline numbers are now training-only CV. |
| Why not just pick the model with the smallest gap? | The gap is a symptom, not the goal. My pre-set rule used validation AUC only: within one standard error of the best, not below the current model, then the simplest. It picked depth 3 / leaf 12, but after looking at the results I overrode it because its probabilities were worse calibrated (ECE 0.099 vs 0.039), and users see the probability. That calibration check was a judgement after the results, not part of the rule, and the rule was loose: 500 of 504 settings passed it. |
| Are the probabilities trustworthy? | Roughly: on training-only CV, predicted and observed rates differ by about 4 points on average. I compared Platt and isotonic calibration on training-split CV and neither helped enough to justify moving the threshold. |
| How does it explain a prediction? | It follows each tree's path and credits each split's change in probability to its feature. The contributions add up exactly to the prediction, and a test checks that. |
| Did you try more data? | Yes. No public source has 1,000 genuine patients with all 13 inputs and an angiography diagnosis. I compared 918 patients from four UCI hospitals (11 inputs) with 1,221 patients adding an Iranian cohort (6 inputs), on the same frozen test patients with nested CV. The 11-input model won (test ROC-AUC 0.853 vs 0.807), and my served model still beat both on its own test patients (0.913), so I kept it and documented the study. |
| How would you make it production-grade? | External validation, calibration, monitoring for drift, authentication and rate limits, audit logging, regulatory review. |
| Why pin scikit-learn? | The pickled model fails to load on 1.10. Pinning guarantees the served model is the evaluated one. |
| How does the API handle bad input? | Strict Pydantic schema: types, ranges, no extra fields, finite numbers only. Errors come back as clear 422s. |
