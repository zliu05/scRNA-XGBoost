"""Tests for the PBMC 3k XGBoost pipeline. Run from the repo root: python -m pytest"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from scrna_xgb.data import SHA256, download, load_pbmc3k, sha256sum, split_indices
from scrna_xgb.run import make_xgb

ROOT = Path(__file__).resolve().parents[1]
MARKERS = {"CD79A", "MS4A1", "NKG7", "GNLY", "CCL5", "S100A8", "PPBP", "FCER1A",
           "FCGR3A", "CST3", "LST1", "GZMB", "PF4", "CD79B", "PRF1"}


@pytest.fixture(scope="module")
def data():
    path = download(ROOT / "data/pbmc3k.h5ad")
    return load_pbmc3k(path)


@pytest.fixture(scope="module")
def encoded(data):
    X, y, genes, umap, cells = data
    return X, LabelEncoder().fit_transform(y), genes


@pytest.fixture(scope="module")
def quick_model(encoded):
    X, y, _ = encoded
    tr, te = split_indices(y, seed=0)
    model = make_xgb(0, max_depth=3, learning_rate=0.3, n_estimators=50).fit(X[tr], y[tr])
    return model, tr, te


def test_checksum_matches():
    assert sha256sum(ROOT / "data/pbmc3k.h5ad") == SHA256


def test_data_shapes_and_values(data):
    X, y, genes, umap, cells = data
    assert X.shape == (2638, 1838)
    assert len(y) == len(cells) == len(umap) == 2638
    assert umap.shape == (2638, 2)
    assert np.isfinite(X).all()
    assert X.min() >= 0, "log-normalized expression should be non-negative"
    assert len(set(genes)) == len(genes)
    assert len(set(y)) == 8
    assert "B cells" in set(y) and "Megakaryocytes" in set(y)


def test_split_disjoint_stratified_reproducible(data):
    y = data[1]
    tr, te = split_indices(y, seed=3)
    assert set(tr).isdisjoint(te)
    assert len(tr) + len(te) == len(y)
    assert abs(len(te) / len(y) - 0.2) < 0.005
    for c in set(y):
        frac_all = np.mean(y == c)
        frac_te = np.mean(y[te] == c)
        assert abs(frac_all - frac_te) < 0.01, c
        assert c in set(y[tr]) and c in set(y[te])
    tr2, te2 = split_indices(y, seed=3)
    assert np.array_equal(tr, tr2) and np.array_equal(te, te2)


def test_model_beats_baseline_and_is_deterministic(encoded, quick_model):
    X, y, _ = encoded
    model, tr, te = quick_model
    pred = model.predict(X[te])
    acc = np.mean(pred == y[te])
    majority = np.mean(y[te] == np.bincount(y[tr]).argmax())
    assert acc > 0.85
    assert acc > majority + 0.3
    again = make_xgb(0, max_depth=3, learning_rate=0.3, n_estimators=50).fit(X[tr], y[tr])
    assert np.array_equal(pred, again.predict(X[te]))


def test_top_genes_include_known_markers(encoded, quick_model):
    _, _, genes = encoded
    model, _, _ = quick_model
    top = set(genes[np.argsort(-model.feature_importances_)[:50]])
    assert len(top & MARKERS) >= 5, sorted(top & MARKERS)


@pytest.mark.skipif(not (ROOT / "results/metrics.json").exists(), reason="run the pipeline first")
def test_saved_results_are_consistent():
    res = ROOT / "results"
    metrics = json.loads((res / "metrics.json").read_text())
    cm = pd.read_csv(res / "confusion_matrix.csv", index_col=0)
    acc_from_cm = np.trace(cm.values) / cm.values.sum()
    assert metrics["seed0_test_scores"]["xgboost"]["accuracy"] == pytest.approx(acc_from_cm)
    assert cm.values.sum() == 528

    pred = pd.read_csv(res / "predictions_test.csv")
    assert len(pred) == 528
    assert (pred["true"] == pred["predicted"]).mean() == pytest.approx(acc_from_cm)

    assert len(metrics["per_seed_test_scores"]) == metrics["n_seeds"]
    mean_acc = np.mean([s["xgboost"]["accuracy"] for s in metrics["per_seed_test_scores"]])
    assert metrics["summary_over_seeds"]["xgboost"]["accuracy"]["mean"] == pytest.approx(mean_acc)

    top = pd.read_csv(res / "top_genes_per_class.csv")
    assert top["cell_type"].nunique() == 8 and len(top) == 40
    for fig in ["confusion_matrix", "feature_importance", "umap_predictions", "model_comparison"]:
        assert (ROOT / f"figures/{fig}.png").stat().st_size > 10_000
