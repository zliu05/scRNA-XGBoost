"""Download, load and split the PBMC 3k dataset."""
import hashlib
import shutil
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split

# 10x Genomics PBMC 3k, processed as in the Scanpy clustering tutorial
# (2,638 cells, 1,838 highly variable genes, cell types annotated from marker genes).
# Hosted in the example-dataset folder of the chanzuckerberg/cellxgene repository.
URL = ("https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/"
       "example-dataset/pbmc3k.h5ad")
SHA256 = "0db367b991dd95809732b218539ede489bea99113807f62ebd7ccc970025fe38"
DEFAULT_PATH = Path("data/pbmc3k.h5ad")


def sha256sum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(path=DEFAULT_PATH, url=URL, force=False):
    """Download the dataset if missing and verify its checksum."""
    path = Path(path)
    if force or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    digest = sha256sum(path)
    if digest != SHA256:
        raise ValueError(f"Checksum mismatch for {path}: {digest}")
    return path


def load_pbmc3k(path=DEFAULT_PATH, label_col="louvain"):
    """Return (X, y, genes, umap, cells).

    X holds log-normalized expression (from ``.raw``) restricted to the highly
    variable genes kept in ``.X``. ``.X`` itself is scaled and clipped, so it is
    not used. y holds the annotated cell-type labels.
    """
    a = ad.read_h5ad(path)
    genes = np.asarray(a.var_names)
    X = a.raw[:, list(genes)].X
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    X = X.astype(np.float32)
    y = a.obs[label_col].astype(str).to_numpy()
    umap = np.asarray(a.obsm["X_umap"])
    cells = np.asarray(a.obs_names)
    return X, y, genes, umap, cells


def split_indices(y, test_size=0.2, seed=0):
    """Stratified train/test split; returns (train_idx, test_idx)."""
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
