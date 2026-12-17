"""Multi-hospital validation study (December 2026). Research only: the served model is not changed.

Option A: UCI Heart Disease, 4 hospitals (Cleveland, Hungary, Switzerland, Long Beach VA), 11 shared inputs.
Option B: Option A + Z-Alizadeh Sani (Tehran), 6 shared inputs.
Both use the same frozen test patients (the served model's 61 Cleveland test patients + 20% of every other
source), nested stratified CV on the training patients only, and one final look at the test set.

    python scripts/multisite_study.py      # about 6 minutes on 4 CPUs; writes reports/multisite/

Needs requirements-dev.txt (xgboost, lightgbm, openpyxl). Data: data/uci/README.md.
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak",
        "slope", "ca", "thal", "num"]
SITES = {"cleveland": "Cleveland", "hungarian": "Hungary", "switzerland": "Switzerland", "va": "Long Beach VA"}
FEATS_A = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope"]
FEATS_B = ["age", "sex", "cp", "trestbps", "fbs", "restecg"]
NUM = {"age", "trestbps", "chol", "thalach", "oldpeak"}
CAT = {"cp", "restecg", "slope"}
BIN = {"sex", "fbs", "exang"}
MODEL_NAMES = ["Logistic regression", "Random forest", "Extra trees", "Gradient boosting (HistGB)",
               "XGBoost", "LightGBM", "SVM (RBF)"]


# ---------------------------------------------------------------- data
def load_uci(uci_dir):
    frames = []
    for key, name in SITES.items():
        df = pd.read_csv(Path(uci_dir) / f"processed.{key}.data", header=None, names=COLS, na_values="?")
        df["site"] = name
        df["site_row"] = np.arange(len(df))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    raw_counts = df["site"].value_counts().to_dict()
    # Zero cholesterol / blood pressure are missing-value codes, not measurements.
    zero_chol = int((df["chol"] == 0).sum())
    zero_bp = int((df["trestbps"] == 0).sum())
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    df["y"] = (df["num"] > 0).astype(int)
    dup = df.duplicated(subset=COLS, keep="first")
    dups = df.loc[dup, ["site", "site_row"]].to_dict("records")
    df = df.loc[~dup].reset_index(drop=True)
    return df, {"raw_counts": raw_counts, "zero_chol_set_missing": zero_chol,
                "zero_bp_set_missing": zero_bp, "exact_duplicates_dropped": dups}


def load_zalizadeh(path):
    z = pd.read_excel(path)
    z.columns = [str(c).strip() for c in z.columns]
    col = {c.lower().replace(" ", "").replace("-", ""): c for c in z.columns}

    def g(name):
        return z[col[name.lower().replace(" ", "")]]

    yn = lambda s: s.astype(str).str.strip().str.upper().isin(["Y", "YES", "1"])
    out = pd.DataFrame({
        "age": g("Age").astype(float),
        "sex": g("Sex").astype(str).str.strip().str.lower().str.startswith("m").astype(int),
        "trestbps": g("BP").astype(float),
        "fbs": (g("FBS").astype(float) > 120).astype(int),
    })
    typical = g("Typical Chest Pain").astype(str).str.strip().isin(["1", "Y"])
    atyp, nonang = yn(g("Atypical")), yn(g("Nonanginal"))
    # UCI cp: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic
    out["cp"] = np.select([typical, atyp, nonang], [1, 2, 3], default=4).astype(float)
    lvh = yn(g("LVH"))
    stt = yn(g("St Elevation")) | yn(g("St Depression")) | yn(g("Tinversion"))
    # UCI restecg: 0 normal, 1 ST-T abnormality, 2 LVH (approximate mapping)
    out["restecg"] = np.select([lvh, stt], [2, 1], default=0).astype(float)
    out["y"] = g("Cath").astype(str).str.strip().str.lower().str.startswith("cad").astype(int)
    out["site"] = "Z-Alizadeh Sani (Tehran)"
    out["site_row"] = np.arange(len(out))
    for c in FEATS_A:
        if c not in out:
            out[c] = np.nan
    dup = out.duplicated(subset=FEATS_B + ["y"], keep="first")
    info = {"rows": len(out), "exact_duplicates_on_shared_inputs": int(dup.sum()),
            "cp_counts": out["cp"].value_counts().sort_index().to_dict(),
            "restecg_counts": out["restecg"].value_counts().sort_index().to_dict(),
            "prevalence": float(out["y"].mean())}
    # Rows identical on 6 inputs + label may be different people; keep them all, only report.
    return out, info


def match_production_test(uci, repo):
    """Find the 61 Cleveland patients that are the production model's test set."""
    heart = pd.read_csv(Path(repo) / "data" / "heart.csv", encoding="utf-8-sig")
    X = heart.drop(columns="target")
    y = heart["target"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cle = uci[uci["site"] == "Cleveland"]
    keys = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak"]
    matched, used = [], set()
    for i, r in X_te.iterrows():
        m = cle.index[np.all([np.isclose(cle[k].fillna(-1), r[k]) for k in keys], axis=0)]
        m = [j for j in m if j not in used]
        if len(m) != 1:
            raise RuntimeError(f"heart.csv row {i}: {len(m)} Cleveland matches")
        used.add(m[0])
        matched.append(m[0])
    # Label direction check: disease in UCI must equal target==0 in heart.csv
    agree = float((uci.loc[matched, "y"].values == (y_te.values == 0)).mean())
    # Full-file mapping check on all 303 rows
    all_ok = 0
    for i, r in X.iterrows():
        m = cle.index[np.all([np.isclose(cle[k].fillna(-1), r[k]) for k in keys], axis=0)]
        all_ok += int(len(m) >= 1 and bool((cle.loc[m, "y"] == int(y[i] == 0)).any()))
    return matched, X_te, y_te, {"label_agreement_test61": agree, "heart_csv_rows_matched": all_ok,
                                 "heart_csv_rows": len(X)}


# ---------------------------------------------------------------- models
def preprocessor(feats):
    num = [f for f in feats if f in NUM]
    cat = [f for f in feats if f in CAT]
    bin_ = [f for f in feats if f in BIN]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_),
    ])


def model_specs():
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "Logistic regression": (LogisticRegression(max_iter=5000), {"m__C": loguniform(1e-3, 1e2)}),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
                          {"m__max_depth": [3, 5, 8, None], "m__min_samples_leaf": [1, 3, 5, 10],
                           "m__max_features": ["sqrt", 0.5]}),
        "Extra trees": (ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
                        {"m__max_depth": [3, 5, 8, None], "m__min_samples_leaf": [1, 3, 5, 10],
                         "m__max_features": ["sqrt", 0.5]}),
        "Gradient boosting (HistGB)": (HistGradientBoostingClassifier(random_state=SEED),
                                       {"m__learning_rate": [0.03, 0.1], "m__max_depth": [2, 3, None],
                                        "m__max_leaf_nodes": [8, 15, 31], "m__min_samples_leaf": [10, 20, 40],
                                        "m__l2_regularization": [0.0, 1.0]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", verbosity=0),
                    {"m__n_estimators": [100, 300], "m__max_depth": [2, 3, 4], "m__learning_rate": [0.03, 0.1],
                     "m__subsample": [0.7, 1.0], "m__colsample_bytree": [0.7, 1.0], "m__min_child_weight": [1, 5]}),
        "LightGBM": (LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1),
                     {"m__n_estimators": [100, 300], "m__num_leaves": [4, 8, 16], "m__learning_rate": [0.03, 0.1],
                      "m__min_child_samples": [10, 20, 40], "m__subsample": [0.8, 1.0]}),
        "SVM (RBF)": (SVC(probability=True, random_state=SEED),
                      {"m__C": loguniform(1e-1, 1e1), "m__gamma": ["scale", 0.01, 0.1]}),
    }


def search(name, feats, n_iter=10, inner=3, seed=SEED):
    est, grid = model_specs()[name]
    pipe = Pipeline([("pre", preprocessor(feats)), ("m", est)])
    return RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="roc_auc",
                              cv=StratifiedKFold(inner, shuffle=True, random_state=seed),
                              random_state=seed, n_jobs=-1, refit=True)


# ---------------------------------------------------------------- metrics
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def calib_slope_intercept(y, p):
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def metrics(y, p, thr):
    y = np.asarray(y); p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sd = lambda a, b: float(a / b) if b else float("nan")
    prec, rec = sd(tp, tp + fp), sd(tp, tp + fn)
    return {"n": int(len(y)), "positives": int(y.sum()), "accuracy": sd(tp + tn, len(y)), "precision": prec,
            "recall": rec, "specificity": sd(tn, tn + fp),
            "f1": sd(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan"),
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "pr_auc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def bootstrap_ci(y, p, thr, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc", "brier"]
    vals = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        m = metrics(y[i], p[i], thr)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def youden(y, p):
    best, thr = -1, 0.5
    for t in np.round(np.arange(0.10, 0.91, 0.01), 2):
        m = metrics(y, p, t)
        j = m["recall"] + m["specificity"] - 1
        if j > best:
            best, thr = j, float(t)
    return thr


# ---------------------------------------------------------------- experiment
def nested_cv(train, feats, outer_splits=5, repeats=2, n_iter=10):
    strata = train["site"] + "_" + train["y"].astype(str)
    res = {}
    for name in model_specs():
        rows = []
        for r in range(repeats):
            skf = StratifiedKFold(outer_splits, shuffle=True, random_state=SEED + r)
            for tr, va in skf.split(train, strata):
                s = search(name, feats, n_iter=n_iter, seed=SEED + r)
                s.fit(train.iloc[tr][feats], train.iloc[tr]["y"])
                p = s.predict_proba(train.iloc[va][feats])[:, 1]
                rows.append(metrics(train.iloc[va]["y"], p, 0.5))
        df = pd.DataFrame(rows).drop(columns=["confusion_matrix", "n", "positives"])
        res[name] = {"mean": df.mean().round(4).to_dict(), "sd": df.std().round(4).to_dict(),
                     "folds": len(rows)}
        print(f"  {name}: AUC {res[name]['mean']['roc_auc']:.3f} +/- {res[name]['sd']['roc_auc']:.3f}", flush=True)
    return res


def choose(cv, tol=0.005):
    best = max(cv, key=lambda k: cv[k]["mean"]["roc_auc"])
    lr = "Logistic regression"
    if cv[best]["mean"]["roc_auc"] - cv[lr]["mean"]["roc_auc"] <= tol:
        return lr, best
    return best, best


def final_fit(name, train, feats):
    s = search(name, feats, n_iter=20, inner=5)
    s.fit(train[feats], train["y"])
    best = s.best_estimator_
    cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_raw = cross_val_predict(clone(best), train[feats], train["y"], cv=cv5, method="predict_proba")[:, 1]
    cal = CalibratedClassifierCV(clone(best), method="sigmoid", cv=5)
    oof_cal = cross_val_predict(cal, train[feats], train["y"], cv=cv5, method="predict_proba")[:, 1]
    y = train["y"].values
    use_cal = brier_score_loss(y, oof_cal) < brier_score_loss(y, oof_raw) - 0.002
    oof = oof_cal if use_cal else oof_raw
    model = cal.fit(train[feats], train["y"]) if use_cal else best
    thr = youden(y, oof)
    return model, {"best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                                   for k, v in s.best_params_.items()},
                   "inner_cv_auc": round(float(s.best_score_), 4),
                   "train_oof_brier_uncalibrated": round(float(brier_score_loss(y, oof_raw)), 4),
                   "train_oof_brier_sigmoid": round(float(brier_score_loss(y, oof_cal)), 4),
                   "calibration_used": "sigmoid" if use_cal else "none",
                   "threshold_youden_train_oof": thr,
                   "train_oof_at_threshold": metrics(y, oof, thr)}, best


def leave_one_site_out(name, data, feats):
    """Train on the other sources' training patients, test on one source's training patients.

    Hyperparameters are re-tuned inside each fold, so the held-out source never influences them."""
    out = {}
    for site in data["site"].unique():
        tr, te = data[data["site"] != site], data[data["site"] == site]
        if te["y"].nunique() < 2:
            continue
        pipe = search(name, feats)
        pipe.fit(tr[feats], tr["y"])
        p = pipe.predict_proba(te[feats])[:, 1]
        m = metrics(te["y"], p, 0.5)
        out[site] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
        out[site]["calibration_slope"], out[site]["calibration_intercept"] = [round(x, 3) for x in calib_slope_intercept(te["y"].values, p)]
    return out


def make_splits(uci, za, test_cle_idx):
    """Frozen test set: the served model's 61 Cleveland test patients + 20% of each other source."""
    uci, za = uci.copy(), za.copy()
    test_idx = set(test_cle_idx)
    rest = uci[uci["site"] != "Cleveland"]
    _, te_rest = train_test_split(rest, test_size=0.2, random_state=SEED,
                                  stratify=rest["site"] + rest["y"].astype(str))
    test_idx |= set(te_rest.index)
    uci["split"] = np.where(uci.index.isin(test_idx), "test", "train")
    _, za_te = train_test_split(za, test_size=0.2, random_state=SEED, stratify=za["y"])
    za["split"] = np.where(za.index.isin(za_te.index), "test", "train")
    pooled = pd.concat([uci, za], ignore_index=True)
    return (uci[uci.split == "train"], uci[uci.split == "test"],
            pooled[pooled.split == "train"], pooled[pooled.split == "test"], uci, za)


def paired_auc_diff(y, a, b, n=4000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    return {"mean_difference": round(float(d.mean()), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])],
            "share_of_resamples_first_not_better": round(float((d <= 0).mean()), 4)}


def main(uci_dir, za_path, repo, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    report = {}
    uci, uinfo = load_uci(uci_dir)
    za, zinfo = load_zalizadeh(za_path)
    test_cle_idx, X61, y61, minfo = match_production_test(uci, repo)
    report["data"] = {"uci": uinfo, "uci_after_dedup": uci["site"].value_counts().to_dict(),
                      "uci_prevalence_by_site": uci.groupby("site")["y"].mean().round(3).to_dict(),
                      "uci_missing_by_site": uci.groupby("site")[FEATS_A + ["ca", "thal"]].apply(lambda d: d.isna().sum()).to_dict("index"),
                      "zalizadeh": zinfo, "production_test_match": minfo}
    trainA, testA, trainB, testB, uci, za = make_splits(uci, za, test_cle_idx)
    report["splits"] = {"A": {"train": len(trainA), "test": len(testA), "total": len(uci)},
                        "B": {"train": len(trainB), "test": len(testB), "total": len(trainB) + len(testB)},
                        "test_by_site": testB["site"].value_counts().to_dict()}
    pd.DataFrame({"site": testB["site"], "site_row": testB["site_row"]}).sort_values(["site", "site_row"]).to_csv(
        out / "test_ids.csv", index=False)
    assert not set(map(tuple, trainB[["site", "site_row"]].values)) & set(map(tuple, testB[["site", "site_row"]].values))
    print(report["splits"], flush=True)

    fitted = {}
    for opt, tr, feats in [("A", trainA, FEATS_A), ("B", trainB, FEATS_B)]:
        print(f"Nested CV option {opt}", flush=True)
        cv = nested_cv(tr, feats)
        chosen, top = choose(cv)
        model, info, best_pipe = final_fit(chosen, tr, feats)
        fitted[opt] = model
        report[f"option_{opt}"] = {"features": feats, "nested_cv": cv, "top_by_auc": top,
                                   "chosen": chosen, "final": info}
        # ---- LOSO on training rows only
        report[f"option_{opt}"]["leave_one_site_out"] = leave_one_site_out(chosen, tr, feats)
    # ---- the one look at the test set
    thrA = report["option_A"]["final"]["threshold_youden_train_oof"]
    thrB = report["option_B"]["final"]["threshold_youden_train_oof"]
    mA, mB = fitted["A"], fitted["B"]
    res = {}
    pA = mA.predict_proba(testA[FEATS_A])[:, 1]
    pB_uci = mB.predict_proba(testA[FEATS_B])[:, 1]
    pB_all = mB.predict_proba(testB[FEATS_B])[:, 1]
    for key, y, p, thr in [("A_on_uci_test", testA["y"], pA, thrA), ("B_on_uci_test", testA["y"], pB_uci, thrB),
                           ("B_on_full_B_test", testB["y"], pB_all, thrB),
                           ("B_on_zalizadeh_test", testB[testB.site.str.startswith("Z")]["y"],
                            pB_all[testB.site.str.startswith("Z").values], thrB)]:
        y = np.asarray(y)
        r = metrics(y, p, thr)
        r["at_0.40"] = metrics(y, p, 0.40); r["at_0.50"] = metrics(y, p, 0.50)
        r["ci95"] = bootstrap_ci(y, p, thr)
        r["calibration_slope"], r["calibration_intercept"] = calib_slope_intercept(y, p)
        res[key] = r
    # per-site and per-sex on the common UCI test set
    for opt, p, thr in [("A", pA, thrA), ("B", pB_uci, thrB)]:
        res[f"{opt}_by_site"] = {s: metrics(testA["y"].values[(testA.site == s).values], p[(testA.site == s).values], thr)
                                 for s in testA.site.unique()}
        res[f"{opt}_by_sex"] = {("male" if s == 1 else "female"): metrics(testA["y"].values[(testA.sex == s).values],
                                p[(testA.sex == s).values], thr) for s in [0, 1]}
    # ---- production model on its own 61 test patients vs A and B on the same patients
    prod = joblib.load(Path(repo) / "models" / "random_forest.joblib")
    cls = list(prod.classes_).index(0)
    p_prod = prod.predict_proba(X61)[:, cls]
    y61d = (y61.values == 0).astype(int)
    sel = testA.index.isin(test_cle_idx)
    order = [list(testA.index[sel]).index(i) for i in test_cle_idx]
    yA61 = testA["y"].values[sel][order]
    assert (yA61 == y61d).all()
    res["cleveland61"] = {
        "production_v1.1.0_at_0.40": metrics(y61d, p_prod, 0.40),
        "A_at_own_threshold": metrics(yA61, pA[sel][order], thrA), "A_at_0.40": metrics(yA61, pA[sel][order], 0.40),
        "B_at_own_threshold": metrics(yA61, pB_uci[sel][order], thrB), "B_at_0.40": metrics(yA61, pB_uci[sel][order], 0.40),
    }
    # reliability curve data
    def rel(y, p, bins=5):
        e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
        return [{"bin": f"{e[b]:.1f}-{e[b+1]:.1f}", "n": int((idx == b).sum()),
                 "mean_pred": float(p[idx == b].mean()) if (idx == b).any() else None,
                 "observed": float(np.asarray(y)[idx == b].mean()) if (idx == b).any() else None} for b in range(bins)]
    res["reliability"] = {"A": rel(testA["y"].values, pA), "B_uci": rel(testA["y"].values, pB_uci)}
    # permutation importance of A on test (report only): what B loses
    pi = permutation_importance(mA, testA[FEATS_A], testA["y"], scoring="roc_auc", n_repeats=30, random_state=SEED)
    res["A_permutation_importance_auc_drop"] = dict(sorted(zip(FEATS_A, pi.importances_mean.round(4)), key=lambda x: -x[1]))
    res["paired_bootstrap_roc_auc"] = {
        "A_minus_B_on_uci_test": paired_auc_diff(testA["y"].values, pA, pB_uci),
        "production_minus_A_on_cleveland61": paired_auc_diff(y61d, p_prod, pA[sel][order]),
        "production_minus_B_on_cleveland61": paired_auc_diff(y61d, p_prod, pB_uci[sel][order]),
    }
    report["test"] = res
    # external: B trained on UCI train only, tested on all Z-A rows; and trained on Z-A train, tested on UCI test
    nameB = report["option_B"]["chosen"]
    ext = {}
    # Training patients only on both sides, so the frozen test set is still used once.
    for label, tr, te in [("train_UCI_test_Iran", trainA, za[za.split == "train"]),
                          ("train_Iran_test_UCI", za[za.split == "train"], trainA)]:
        s = search(nameB, FEATS_B); s.fit(tr[FEATS_B], tr["y"])
        p = s.predict_proba(te[FEATS_B])[:, 1]
        ext[label] = metrics(te["y"], p, 0.5)
        ext[label]["calibration_slope"], ext[label]["calibration_intercept"] = calib_slope_intercept(te["y"].values, p)
    report["external_B"] = ext
    (out / "results.json").write_text(json.dumps(report, indent=1, default=float))
    print("done", flush=True)


ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    main(ROOT / "data" / "uci", ROOT / "data" / "uci" / "z_alizadeh_sani.xlsx", ROOT, ROOT / "reports" / "multisite")
