# scRNA-XGBoost

Practice project: classify cell types in public single-cell RNA-seq data with XGBoost.

## Data

10x Genomics **PBMC 3k** (peripheral blood mononuclear cells, 2,638 cells), in the form
processed for the Scanpy clustering tutorial: 1,838 highly variable genes and 8 cell types
annotated from marker genes. The file is fetched from the `example-dataset` folder of the
[chanzuckerberg/cellxgene](https://github.com/chanzuckerberg/cellxgene) repository and
checked against a SHA-256 hash. It is not stored in this repo.

Features are log-normalized expression values of the 1,838 genes, taken from the object's
`.raw` layer (its main matrix is scaled and clipped, so it is not used). Labels are the
cell types stored in the `louvain` column.

## Method

1. Hold out 20% of cells as a test set, stratified by cell type.
2. Tune XGBoost (`max_depth`, `learning_rate`, `n_estimators`) with 3-fold cross-validation
   on the training cells only, optimizing macro F1.
3. Score on the held-out cells. Compare with logistic regression (standardized features)
   and scikit-learn's `HistGradientBoostingClassifier`.
4. Repeat for 5 random splits, with tuning redone inside each split.
5. Explain the seed 0 model with XGBoost gain importance and per-class SHAP contributions.

## Results

Test-set scores, mean ± standard deviation over 5 random splits:

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---|
| XGBoost | 0.939 ± 0.011 | 0.884 ± 0.057 | 0.908 ± 0.048 | 0.938 ± 0.011 |
| Logistic regression | 0.943 ± 0.009 | 0.891 ± 0.034 | 0.916 ± 0.027 | 0.942 ± 0.009 |
| scikit-learn HistGradientBoosting | 0.938 ± 0.010 | 0.897 ± 0.049 | 0.916 ± 0.038 | 0.937 ± 0.010 |

Accuracy for each split:

| Seed | XGBoost | Logistic regression | HistGradientBoosting | XGBoost best params |
|---|---|---|---|---|
| 0 | 0.9318 | 0.9508 | 0.9299 | depth 4, lr 0.1, 100 trees |
| 1 | 0.9451 | 0.9318 | 0.9489 | depth 2, lr 0.3, 100 trees |
| 2 | 0.9413 | 0.9413 | 0.9356 | depth 2, lr 0.1, 300 trees |
| 3 | 0.9261 | 0.9394 | 0.9280 | depth 2, lr 0.3, 300 trees |
| 4 | 0.9527 | 0.9527 | 0.9470 | depth 2, lr 0.3, 300 trees |

**XGBoost reaches about 94% accuracy, but it does not beat plain logistic regression
here.** The three models are within one standard deviation of each other. With 2,638 cells and
well-separated PBMC types, a linear model is already close to the ceiling.

Per-cell-type scores for the seed 0 XGBoost model (accuracy 0.932):

| Cell type | Precision | Recall | F1 | Test cells |
|---|---|---|---|---|
| B cells | 1.000 | 0.986 | 0.993 | 69 |
| CD14+ Monocytes | 0.941 | 0.990 | 0.964 | 96 |
| CD4 T cells | 0.928 | 0.956 | 0.942 | 229 |
| CD8 T cells | 0.831 | 0.778 | 0.803 | 63 |
| Dendritic cells | 1.000 | 0.857 | 0.923 | 7 |
| FCGR3A+ Monocytes | 0.923 | 0.800 | 0.857 | 30 |
| Megakaryocytes | 1.000 | 1.000 | 1.000 | 3 |
| NK cells | 0.966 | 0.903 | 0.933 | 31 |

Of the 36 test cells misclassified, 22 are confusions between CD4 and CD8 T cells and
5 are FCGR3A+ monocytes predicted as CD14+ monocytes. These are neighbouring populations in
the UMAP. Dendritic cells and
megakaryocytes have only 7 and 3 test cells, so their scores are noisy.

### Genes the model relies on

The genes with the largest positive SHAP contribution for each class are canonical
PBMC markers:

| Cell type | Top genes (by mean SHAP contribution) |
|---|---|
| B cells | CD79A, MS4A1, CD79B, HLA-DPB1, HLA-DQA1 |
| CD14+ Monocytes | S100A8, LGALS2, CST3, FCN1, LST1 |
| CD4 T cells | HLA-DRB1, NKG7, HLA-DPB1, TYROBP, CYBA |
| CD8 T cells | CCL5, NKG7, GZMK, CST7, LYAR |
| Dendritic cells | FCER1A, HLA-DPB1, CLEC10A, HLA-DPA1, GPX1 |
| FCGR3A+ Monocytes | LST1, AIF1, FCGR3A, COTL1, FCER1G |
| Megakaryocytes | PPBP, PF4, GPX1, RGS18, SDPR |
| NK cells | GNLY, GZMB, NKG7, PRF1, FGFBP2 |

A contribution can also come from a gene being absent (for example, low `NKG7` pushes a
cell toward CD4 T cells).

![UMAP](figures/umap_predictions.png)
![Confusion matrix](figures/confusion_matrix.png)
![Feature importance](figures/feature_importance.png)
![Model comparison](figures/model_comparison.png)

## Caveats

- The labels come from clustering the same data, then naming clusters by marker genes. The
  classifier is therefore learning to reproduce that clustering, not an independent ground truth.
- The 1,838 highly variable genes were chosen using all cells, including the test cells.
  This is a small leak and probably makes the scores slightly optimistic.
- This is a practice project on a small dataset, not a benchmark.

## Reproduce

```bash
pip install -r requirements.txt
python -m scrna_xgb.run --seeds 5      # about 16 min on 2 CPU cores; writes results/ and figures/
python -m pytest                       # 6 tests
```

## Files

- `scrna_xgb/data.py`: download, checksum, loading, stratified split
- `scrna_xgb/run.py`: tuning, baselines, metrics, figures
- `tests/test_pipeline.py`: data checks, split checks, determinism, marker-gene check, and consistency of the saved results
- `results/`: `metrics.json`, classification report, confusion matrix, feature importances, top genes per class, test-set predictions
- `figures/`: plots shown above
