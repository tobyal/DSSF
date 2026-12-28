"""Final-epoch evaluation in a single global spectral frame."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fusion import fuse, polar
from structure import affinities, filter_inputs

FULL_BATCH_LIMIT = 2500


@torch.no_grad()
def final_embedding(model, views, last_pi, static_graphs):
    model.eval()
    parts = [[] for _ in views]
    for start in range(0, len(views[0]), FULL_BATCH_LIMIT):
        batch = [x[start:start + FULL_BATCH_LIMIT] for x in views]
        graphs = static_graphs if static_graphs is not None else affinities(batch)
        inputs = filter_inputs(batch, graphs, model.pi_ema)
        assignments, _ = model.encode(inputs)
        for chunks, p in zip(parts, assignments):
            chunks.append(p)
    # Orthogonalize after concatenation. The EMA is only used for filtering.
    embeddings = [polar(torch.cat(chunks, dim=0)) for chunks in parts]
    return fuse(embeddings, last_pi).cpu().numpy()


def evaluate(embedding, labels):
    labels = np.asarray(labels, dtype=np.int64).ravel()
    k = len(np.unique(labels))
    x = np.asarray(embedding, dtype=np.float64)
    predicted = KMeans(n_clusters=k, n_init=20, random_state=23).fit(x).labels_
    counts = np.zeros((k, k), dtype=np.int64)
    np.add.at(counts, (predicted, labels), 1)
    rows, cols = linear_sum_assignment(counts.max() - counts)
    acc = counts[rows, cols].sum() / len(labels)
    nmi = normalized_mutual_info_score(labels, predicted)
    ari = adjusted_rand_score(labels, predicted)
    return 100.0 * np.array([acc, nmi, ari])
