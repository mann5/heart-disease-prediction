"""Tests for scripts/multisite_study.py and its saved output reports/multisite/results.json.

They check that the external data is the unchanged UCI download, that the re-coded Cleveland rows match
data/heart.csv, that the frozen test set holds the served model's 61 test patients and never overlaps
training, and that the saved results agree with themselves. The study itself takes minutes and is not
re-run here.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from app.model import ROOT
from scripts import multisite_study as study

UCI = ROOT / "data" / "uci"
RESULTS = json.loads((ROOT / "reports" / "multisite" / "results.json").read_text())
TEST_IDS = pd.read_csv(ROOT / "reports" / "multisite" / "test_ids.csv")

HASHES = {
    "processed.cleveland.data": "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
    "processed.hungarian.data": "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    "processed.switzerland.data": "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    "processed.va.data": "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
    "z_alizadeh_sani.xlsx": "90fefd4ecdb6263b3f2a260bb2b5d3b9fa92ba35d626dd56ad8c6db5fbbad163",
}


@pytest.fixture(scope="module")
def uci():
    return study.load_uci(UCI)


@pytest.fixture(scope="module")
def prod_match(uci):
    return study.match_production_test(uci[0], ROOT)


@pytest.mark.parametrize("name, digest", HASHES.items())
def test_external_files_are_the_unchanged_download(name, digest):
    assert hashlib.sha256((UCI / name).read_bytes()).hexdigest() == digest


def test_patient_counts_and_duplicates(uci):
    df, info = uci
    assert info["raw_counts"] == {"Cleveland": 303, "Hungary": 294, "Switzerland": 123, "Long Beach VA": 200}
    assert len(info["exact_duplicates_dropped"]) == 2
    assert len(df) == 918
    assert not df.duplicated(subset=study.COLS).any()


def test_zero_cholesterol_and_blood_pressure_are_missing(uci):
    df, info = uci
    assert info["zero_chol_set_missing"] == 172 and info["zero_bp_set_missing"] == 1
    assert not (df["chol"] == 0).any() and not (df["trestbps"] == 0).any()
    assert df.loc[df.site == "Switzerland", "chol"].isna().all()


def test_every_heart_csv_row_matches_raw_cleveland_with_same_label(prod_match):
    _, _, _, info = prod_match
    assert info["heart_csv_rows_matched"] == info["heart_csv_rows"] == 303
    assert info["label_agreement_test61"] == 1.0


def test_frozen_test_set_holds_production_test_patients_and_never_trains(uci, prod_match):
    df = uci[0]
    test_cle_idx = prod_match[0]
    trainA, testA, *_ = study.make_splits(df, _fake_za_for_split(), test_cle_idx)
    assert len(testA) == 184 and len(trainA) == 734
    assert set(testA.index) >= set(test_cle_idx)
    assert set(trainA.index).isdisjoint(testA.index)
    saved = set(map(tuple, TEST_IDS[~TEST_IDS.site.str.startswith("Z")].values))
    assert saved == set(zip(testA.site, testA.site_row))


def test_no_patient_repeated_across_train_and_test(uci):
    df = uci[0]
    key = pd.Series([str(tuple(r)) for r in df[study.FEATS_A].fillna(-999).round(2).values], index=df.index)
    assert not key.duplicated().any()  # no two UCI patients share all 11 inputs, so none can straddle the split


def _fake_za_for_split():
    # The A split does not depend on the Iranian cohort; a placeholder with the right size is enough.
    return pd.DataFrame({"y": [1] * 216 + [0] * 87, "site": "Z-Alizadeh Sani (Tehran)", "site_row": range(303)})


def test_saved_results_sizes_and_choices():
    assert RESULTS["splits"]["A"] == {"train": 734, "test": 184, "total": 918}
    assert RESULTS["splits"]["B"] == {"train": 976, "test": 245, "total": 1221}
    assert RESULTS["option_A"]["features"] == study.FEATS_A
    assert RESULTS["option_B"]["features"] == study.FEATS_B
    for opt in "AB":
        assert set(RESULTS[f"option_{opt}"]["nested_cv"]) == set(study.MODEL_NAMES)
        assert RESULTS[f"option_{opt}"]["chosen"] == "Logistic regression"


def test_saved_test_metrics_are_consistent():
    for key in ["A_on_uci_test", "B_on_uci_test", "B_on_full_B_test"]:
        m = RESULTS["test"][key]
        cm = m["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == m["n"]
        assert m["recall"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fn"]))
        assert m["specificity"] == pytest.approx(cm["tn"] / (cm["tn"] + cm["fp"]))
        lo, hi = m["ci95"]["roc_auc"]
        assert lo <= m["roc_auc"] <= hi


def test_production_row_matches_served_model_metadata():
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())["metrics"]
    prod = RESULTS["test"]["cleveland61"]["production_v1.1.0_at_0.40"]
    assert prod["n"] == meta["test_set_size"] == 61
    assert prod["roc_auc"] == pytest.approx(meta["roc_auc"], abs=1e-4)
    assert prod["accuracy"] == pytest.approx(meta["accuracy"], abs=1e-4)
    assert prod["recall"] == pytest.approx(meta["recall"], abs=1e-4)


def test_metrics_helper_on_a_hand_checked_case():
    m = study.metrics([0, 0, 1, 1], np.array([0.1, 0.6, 0.4, 0.9]), 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == 0.5 and m["roc_auc"] == 0.75
