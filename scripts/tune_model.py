"""Tune the Random Forest to reduce overfitting, using the 242 training patients only.

The 61 test patients are split off first and never used here: not to choose settings,
not to choose the decision threshold. Every configuration is scored on exactly the same
folds (10 repeats of stratified 5-fold CV), so differences between them are fair.

What it does
1. Validation curves: change one setting at a time from the v1.1.0 model and record
   training vs validation scores (shows how each setting affects overfitting).
2. Grid search over max_depth, min_samples_leaf, min_samples_split and n_estimators.
3. Selection with rules fixed in advance (see SELECTION RULES below).
4. Threshold sweep for the selected model, again on training-only CV.

Validation columns include the raw Brier score and its binned decomposition (10 bins, see
brier_decomposition in evaluate_model.py): brier_reliability (calibration part, lower is better),
brier_resolution (separation part, higher is better) and brier_skill_score.

Outputs go to reports/tuning/. Run from the project root (takes several minutes):
    python scripts/tune_model.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import DECISION_THRESHOLD, DISEASE_CLASS, FEATURES  # noqa: E402
from scripts.evaluate_model import brier_decomposition, ece  # noqa: E402  (shared metric code)

OUT_DIR = ROOT / "reports" / "tuning"
SEED = 42
N_SPLITS, N_REPEATS = 5, 10
THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50)

BASELINE = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1, "min_samples_split": 2}

CURVES = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None],
    "min_samples_leaf": [1, 2, 3, 4, 6, 8, 10, 12, 15, 20],
    "min_samples_split": [2, 5, 10, 15, 20, 30, 40],
    "n_estimators": [25, 50, 100, 200, 300, 500],
}
GRID = {
    "max_depth": [3, 4, 5, 6, 8, 10, None],
    "min_samples_leaf": [1, 2, 4, 6, 8, 12],
    "min_samples_split": [2, 5, 10, 20],
    "n_estimators": [100, 300, 500],
}


def at_threshold(y_true, proba, t):
    y_pred = (proba >= t).astype(int)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}


def make_model(params):
    return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)


def evaluate(params, X, y, folds):
    """Train and validation scores for one configuration, averaged over all folds and repeats."""
    y_d = (y == DISEASE_CLASS).astype(int).to_numpy()
    fold_auc, train_rows, leaves = [], [], []
    oof = np.zeros((N_REPEATS, len(y)))
    for i, (tr, va) in enumerate(folds):
        m = make_model(params).fit(X.iloc[tr], y.iloc[tr])
        col = list(m.classes_).index(DISEASE_CLASS)
        p_tr = m.predict_proba(X.iloc[tr])[:, col]
        p_va = m.predict_proba(X.iloc[va])[:, col]
        oof[i // N_SPLITS, va] = p_va
        fold_auc.append(roc_auc_score(y_d[va], p_va))
        train_rows.append({"auc": roc_auc_score(y_d[tr], p_tr), "brier": brier_score_loss(y_d[tr], p_tr),
                           **at_threshold(y_d[tr], p_tr, DECISION_THRESHOLD)})
        leaves.append(np.mean([t.get_n_leaves() for t in m.estimators_]))

    # Validation metrics come from the out-of-fold probabilities of each repeat (every
    # training patient predicted once by a model that never saw them), then averaged.
    val_rows = []
    for p in oof:
        dec = brier_decomposition(y_d, p)
        val_rows.append({"auc": roc_auc_score(y_d, p), "brier": brier_score_loss(y_d, p), "ece": ece(y_d, p),
                         "brier_reliability": dec["reliability"], "brier_resolution": dec["resolution"],
                         "brier_skill_score": dec["brier_skill_score"],
                         **at_threshold(y_d, p, DECISION_THRESHOLD)})
    tr, va = pd.DataFrame(train_rows).mean(), pd.DataFrame(val_rows).mean()
    row = {**{k: params[k] for k in BASELINE}, "avg_leaves": np.mean(leaves)}
    row |= {f"train_{k}": v for k, v in tr.items()} | {f"val_{k}": v for k, v in va.items()}
    row |= {"val_auc_fold_std": np.std(fold_auc), "auc_gap": tr["auc"] - va["auc"],
            "accuracy_gap": tr["accuracy"] - va["accuracy"]}
    return row, np.array(fold_auc), oof


def run(configs, X, y, folds):
    return Parallel(n_jobs=-1)(delayed(evaluate)(p, X, y, folds) for p in configs)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "heart.csv")
    X, y = df[FEATURES], df["target"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, y_train = X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    folds = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                         random_state=SEED).split(X_train, y_train))

    base_row, base_folds, base_oof = evaluate(BASELINE, X_train, y_train, folds)

    # 1. Validation curves: one setting at a time, the rest as in v1.1.0.
    curves = []
    for name, values in CURVES.items():
        for res, _, _ in run([BASELINE | {name: v} for v in values], X_train, y_train, folds):
            curves.append({"varied": name, **res})
    pd.DataFrame(curves).round(4).to_csv(OUT_DIR / "validation_curves.csv", index=False)
    print("Validation curves saved.")

    # 2. Grid search. min_samples_split <= 2 * min_samples_leaf has no extra effect, but we
    #    keep every combination so the table is complete.
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    results = run(configs, X_train, y_train, folds)
    grid = pd.DataFrame([r for r, _, _ in results])
    # Paired comparison with v1.1.0 on identical folds.
    grid["auc_diff_vs_baseline"] = [float(np.mean(f - base_folds)) for _, f, _ in results]
    grid["folds_better_than_baseline"] = [int(np.sum(f > base_folds)) for _, f, _ in results]
    grid.round(4).to_csv(OUT_DIR / "grid_search.csv", index=False)

    # 3. SELECTION RULES (fixed before looking at results):
    #    a. one-standard-error rule: keep configs whose validation AUC is within one SE of the
    #       best (SE = fold std / sqrt(5), i.e. the uncertainty of a single 5-fold CV);
    #    b. and whose validation AUC is not below v1.1.0 on the same folds;
    #    c. from those, pick the simplest model (fewest leaves per tree); ties -> fewer trees.
    best = grid.loc[grid.val_auc.idxmax()]
    se = best.val_auc_fold_std / np.sqrt(N_SPLITS)
    ok = grid[(grid.val_auc >= best.val_auc - se) & (grid.auc_diff_vs_baseline >= 0)]
    chosen = ok.sort_values(["avg_leaves", "n_estimators"]).iloc[0]
    chosen_params = {k: (None if pd.isna(chosen[k]) else int(chosen[k])) for k in BASELINE}

    # 4. Threshold sweep on training-only out-of-fold probabilities (metrics averaged over repeats).
    idx = next(i for i, c in enumerate(configs) if c == chosen_params)
    oof = results[idx][2]
    y_d = (y_train == DISEASE_CLASS).astype(int)
    sweep = {name: {f"{t:.2f}": pd.DataFrame([at_threshold(y_d, p, t) for p in probs]).mean().to_dict()
                    for t in THRESHOLDS}
             for name, probs in (("v1.1.0", base_oof), ("chosen", oof))}

    summary = {
        "data": f"{len(y_train)} training patients only, {N_REPEATS}x stratified {N_SPLITS}-fold CV",
        "baseline_v1_1_0": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base_row.items()},
        "best_by_val_auc": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in best.items()},
        "one_se": round(float(se), 4),
        "candidates_within_rules": int(len(ok)),
        "chosen": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in chosen.items()},
        "chosen_params": chosen_params,
        "threshold_sweep_oof_mean_over_repeats": {m: {t: {k: round(v, 4) for k, v in s.items()} for t, s in d.items()}
                                     for m, d in sweep.items()},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
