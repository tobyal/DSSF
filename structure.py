"""Local affinities and view reliability (Section III-B)."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def affinities(views):
    """Symmetric 5-NN graphs with each sample's own neighborhood scale."""
    n = len(views[0])
    k = max(1, min(5, n - 1))
    eye = torch.eye(n, device=views[0].device)
    graphs = []
    for x in views:
        x = F.normalize(x, p=2, dim=1, eps=1e-8)
        cosine = (x @ x.T).clamp(-1.0, 1.0)
        dist2 = (2.0 - 2.0 * cosine).clamp(min=0.0)
        values, idx = torch.topk(dist2 + 1e6 * eye, k, dim=1, largest=False)
        scale = values[:, -1].clamp(min=1e-6).sqrt()
        weights = torch.exp(-values / (scale[:, None] * scale[idx] + 1e-6))
        graph = torch.zeros((n, n), device=x.device, dtype=torch.float32)
        graph.scatter_(1, idx, weights)
        graphs.append(0.5 * (graph + graph.T) * (1.0 - eye))
    return graphs


def weighted_sum(matrices, pi):
    return sum(pi[v] * matrix for v, matrix in enumerate(matrices))


@torch.no_grad()
def filter_inputs(views, graphs, pi_ema):
    """Two propagation steps using the weights from preceding batches."""
    graph = weighted_sum(graphs, pi_ema)
    graph = graph + 1e-4 * torch.eye(len(graph), device=graph.device, dtype=graph.dtype)
    scale = graph.sum(dim=1).clamp(min=1e-8).rsqrt()
    propagation = (graph * scale[:, None]) * scale[None, :]
    filtered = []
    for x in views:
        h = x
        for _ in range(2):
            h = 0.7 * (propagation @ h) + 0.3 * x
        filtered.append(h)
    return filtered


def laplacian_trace(graph, embedding):
    degree = graph.sum(dim=1)
    scale = torch.where(degree > 1e-8, degree.clamp(min=1e-8).rsqrt(),
                        torch.zeros_like(degree))
    scaled = embedding * scale[:, None]
    smooth = torch.sum(scaled * (graph @ scaled))
    return (torch.sum(embedding * embedding) - smooth) / float(embedding.size(1))


@torch.no_grad()
def reliability(embeddings, graphs):
    """Combine subspace agreement and graph smoothness without gradients."""
    count = len(embeddings)
    device = embeddings[0].device
    k = float(embeddings[0].size(1))
    agreement = torch.zeros((count, count), device=device)
    for v in range(count):
        for u in range(v + 1, count):
            value = torch.sum((embeddings[v].T @ embeddings[u]) ** 2) / k
            agreement[v, u] = agreement[u, v] = value
    cross = agreement.sum(dim=1) / (count - 1)
    intra = torch.zeros(count, device=device)
    for v in range(count):
        intra[v] = (1.0 - laplacian_trace(graphs[v], embeddings[v])).clamp(0.0, 1.0)
    return F.softmax((0.5 * cross + 0.5 * intra) / 0.2, dim=0)
