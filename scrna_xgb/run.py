"""Train and evaluate an XGBoost cell-type classifier on PBMC 3k.

Usage:  python -m scrna_xgb.run [--seeds 5] [--out .]
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from scrna_xgb.data import download, load_pbmc3k, split_indices

GRID = {"max_depth": [2, 4], "learning_rate": [0.1, 0.3], "n_estimators": [100, 300]}


def make_xgb(seed, **params):
    return XGBClassifier(
        objective="multi:softprob", tree_method="hist", subsample=0.8,
        colsample_bytree=0.5, eval_metric="mlogloss", importance_type="gain",
        random_state=seed, n_jobs=2, **params)


def fit_xgb_grid(Xtr, ytr, seed):
    """Pick hyperparameters with 3-fold CV on the training cells only."""
    gs = GridSearchCV(
        make_xgb(seed), GRID, scoring="f1_macro", refit=True, n_jobs=1,
        cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    gs.fit(Xtr, ytr)
    return gs


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def run_seed(X, y_enc, seed):
    """Split, tune and fit XGBoost plus two baselines for one seed."""
    tr, te = split_indices(y_enc, seed=seed)
    gs = fit_xgb_grid(X[tr], y_enc[tr], seed)
    models = {
        "xgboost": gs.best_estimator_,
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y_enc[tr]),
        "sklearn_hist_gb": HistGradientBoostingClassifier(
            random_state=seed).fit(X[tr], y_enc[tr]),
    }
    preds = {k: m.predict(X[te]) for k, m in models.items()}
    res = {k: scores(y_enc[te], p) for k, p in preds.items()}
    return {"tr": tr, "te": te, "models": models, "preds": preds, "scores": res,
            "best_params": gs.best_params_, "cv_macro_f1": float(gs.best_score_)}


def shap_contribs(model, X, genes):
    """Per-class SHAP-style contributions from XGBoost (pred_contribs)."""
    booster = model.get_booster()
    dm = xgb.DMatrix(X, feature_names=list(genes))
    contribs = booster.predict(dm, pred_contribs=True)  # (cells, classes, genes+1)
    return contribs[:, :, :-1]


def plot_confusion(cm, labels, path):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("XGBoost confusion matrix (test cells, counts)")
    fig.colorbar(im, ax=ax, label="row fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(df_gain, df_shap, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    for ax, df, col, title in [
        (axes[0], df_gain.head(20), "gain", "Top 20 genes by gain"),
        (axes[1], df_shap.head(20), "mean_abs_shap", "Top 20 genes by mean |SHAP|"),
    ]:
        ax.barh(df["gene"][::-1], df[col][::-1], color="#3b6ea5")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_umap(umap, y, te, pred, classes, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cmap = plt.get_cmap("tab10")
    for k, c in enumerate(classes):
        m = y == k
        axes[0].scatter(umap[m, 0], umap[m, 1], s=4, color=cmap(k), label=c)
        mt = (y[te] == k)
        axes[1].scatter(umap[te][mt, 0], umap[te][mt, 1], s=6, color=cmap(k))
    wrong = pred != y[te]
    axes[2].scatter(umap[:, 0], umap[:, 1], s=3, color="lightgray")
    axes[2].scatter(umap[te][~wrong, 0], umap[te][~wrong, 1], s=6, color="#3b6ea5",
                    label="correct")
    axes[2].scatter(umap[te][wrong, 0], umap[te][wrong, 1], s=22, color="red",
                    label="misclassified")
    axes[0].set_title("True cell types (all cells)")
    axes[1].set_title("XGBoost predictions (test cells)")
    axes[2].set_title("Test-cell errors")
    axes[0].legend(markerscale=3, fontsize=7, loc="best")
    axes[2].legend(markerscale=1, fontsize=8)
    for ax in axes:
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_models(per_seed, path):
    names = list(per_seed[0].keys())
    data = [[s[n]["accuracy"] for s in per_seed] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(data, tick_labels=names)
    for i, d in enumerate(data, start=1):
        ax.scatter([i] * len(d), d, color="black", s=12, zorder=3)
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Model comparison over {len(per_seed)} random splits")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, help="number of random splits")
    ap.add_argument("--out", default=".", help="repo root for results/ and figures/")
    ap.add_argument("--data", default="data/pbmc3k.h5ad")
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    path = download(args.data)
    X, y, genes, umap, cells = load_pbmc3k(path)
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    classes = list(le.classes_)
    print(f"{X.shape[0]} cells, {X.shape[1]} genes, {len(classes)} classes")

    runs = []
    for seed in range(args.seeds):
        r = run_seed(X, y_enc, seed)
        runs.append(r)
        print(f"seed {seed}: " + ", ".join(
            f"{k}={v['accuracy']:.4f}" for k, v in r["scores"].items()), flush=True)

    # Detailed outputs for seed 0
    r0 = runs[0]
    model, te = r0["models"]["xgboost"], r0["te"]
    pred0 = r0["preds"]["xgboost"]
    cm = confusion_matrix(y_enc[te], pred0, labels=range(len(classes)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        out / "results/confusion_matrix.csv")
    rep = classification_report(y_enc[te], pred0, target_names=classes,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "results/classification_report.csv")

    gain = pd.DataFrame({"gene": genes, "gain": model.feature_importances_}) \
        .sort_values("gain", ascending=False).reset_index(drop=True)
    contribs = shap_contribs(model, X[te], genes)  # (test cells, classes, genes)
    shap_global = np.abs(contribs).mean(axis=(0, 1))
    shap_df = pd.DataFrame({"gene": genes, "mean_abs_shap": shap_global}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    gain.head(50).to_csv(out / "results/feature_importance_gain.csv", index=False)
    shap_df.head(50).to_csv(out / "results/feature_importance_shap.csv", index=False)

    rows = []
    for k, c in enumerate(classes):
        sel = y_enc[te] == k
        mean_c = contribs[sel, k, :].mean(axis=0)
        for rank, gi in enumerate(np.argsort(-mean_c)[:5], start=1):
            rows.append({"cell_type": c, "rank": rank, "gene": genes[gi],
                         "mean_contribution": float(mean_c[gi]), "n_test_cells": int(sel.sum())})
    pd.DataFrame(rows).to_csv(out / "results/top_genes_per_class.csv", index=False)

    proba = model.predict_proba(X[te])
    pd.DataFrame({"cell": cells[te], "true": le.inverse_transform(y_enc[te]),
                  "predicted": le.inverse_transform(pred0),
                  "confidence": proba.max(axis=1)}).to_csv(
        out / "results/predictions_test.csv", index=False)

    plot_confusion(cm, classes, out / "figures/confusion_matrix.png")
    plot_importance(gain, shap_df, out / "figures/feature_importance.png")
    plot_umap(umap, y_enc, te, pred0, classes, out / "figures/umap_predictions.png")
    plot_models([r["scores"] for r in runs], out / "figures/model_comparison.png")

    summary = {}
    for name in runs[0]["scores"]:
        summary[name] = {m: {"mean": float(np.mean([r["scores"][name][m] for r in runs])),
                             "std": float(np.std([r["scores"][name][m] for r in runs], ddof=1))
                             if len(runs) > 1 else 0.0}
                         for m in runs[0]["scores"][name]}
    metrics = {
        "dataset": {"name": "PBMC 3k (10x Genomics), Scanpy-processed", "cells": int(X.shape[0]),
                    "genes": int(X.shape[1]), "classes": classes, "test_fraction": 0.2},
        "seed0_test_scores": r0["scores"],
        "seed0_xgboost_best_params": r0["best_params"],
        "seed0_xgboost_cv_macro_f1": r0["cv_macro_f1"],
        "n_seeds": args.seeds,
        "per_seed_test_scores": [r["scores"] for r in runs],
        "per_seed_xgboost_best_params": [r["best_params"] for r in runs],
        "summary_over_seeds": summary,
        "library_versions": {"xgboost": xgb.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "results/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done in {metrics['runtime_seconds']} s")
    return metrics


if __name__ == "__main__":
    main()
