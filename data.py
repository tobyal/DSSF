"""Load the ten multi-view benchmarks in Table II order."""

import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse
from sklearn.preprocessing import MinMaxScaler

DATASETS = (
    "3Sources", "MSRCv1", "EYaleB10", "MNIST_USPS", "COIL20",
    "Hdigit", "BBCSport", "Handwritten", "Scene_15", "Caltech101-20",
)


def load_views(path):
    mat = loadmat(path)
    for key in ("Y", "gt", "y", "truth", "truelabel", "labels", "gnd"):
        if key in mat:
            labels = mat[key]
            if labels.dtype == object:
                labels = labels.flat[0]
            _, labels = np.unique(labels.ravel().astype(np.int64), return_inverse=True)
            break
    else:
        raise ValueError(f"{path}: no sample labels found")

    if "X" in mat:
        cells = mat["X"].flat if mat["X"].dtype == object else [mat["X"]]
    elif "data" in mat and mat["data"].dtype == object:
        cells = mat["data"].flat
    else:
        keys = [k for k in mat if k.startswith("X") and k[1:].isdigit()]
        cells = [mat[k] for k in sorted(keys, key=lambda k: int(k[1:]))]

    views = []
    for cell in cells:
        x = np.asarray(cell.toarray() if issparse(cell) else cell, dtype=np.float32)
        if x.ndim != 2 or len(labels) not in x.shape:
            raise ValueError(f"{path}: view {x.shape} incompatible with {len(labels)} labels")
        if len(x) != len(labels):
            x = x.T
        x = x.copy()
        if path.stem in ("MSRCv1", "COIL20"):
            x = MinMaxScaler().fit_transform(x).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x))) + 1e-6
        views.append((x / rms).astype(np.float32).copy())
    if len(views) < 2:
        raise ValueError(f"{path}: expected at least two views")
    return views, labels
