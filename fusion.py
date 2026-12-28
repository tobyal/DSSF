"""Differentiable spectral fusion and graph-guided contrast (Section III-C)."""

import torch

from structure import weighted_sum


class ExactSymInvSqrt(torch.autograd.Function):
    """Symmetric inverse square root with a derivative valid at repeated eigenvalues."""

    @staticmethod
    def forward(ctx, matrix, floor):
        a = 0.5 * (matrix.double() + matrix.double().T)
        values, vectors = torch.linalg.eigh(a)
        roots = values.clamp(min=floor).sqrt()
        inverse = (vectors * (1.0 / roots).unsqueeze(0)) @ vectors.T
        ctx.save_for_backward(vectors, roots)
        ctx.dtype = matrix.dtype
        return inverse.to(matrix.dtype)

    @staticmethod
    def backward(ctx, grad):
        vectors, roots = ctx.saved_tensors
        grad = 0.5 * (grad.double() + grad.double().T)
        projected = vectors.T @ grad @ vectors
        a, b = roots[:, None], roots[None, :]
        derivative = -1.0 / ((a * b) * (a + b))
        result = vectors @ (projected * derivative) @ vectors.T
        return result.to(ctx.dtype), None


def polar(p):
    eps = 1e-4
    eye = torch.eye(p.size(1), device=p.device, dtype=p.dtype)
    gram = p.T @ p
    matrix = 0.5 * (gram + gram.T) + eps * eye
    return p @ ExactSymInvSqrt.apply(matrix, eps * 0.1)


def fuse(embeddings, pi):
    return polar(weighted_sum(embeddings, pi))


def weighted_lse(a, b, weights, *, keep_self=False):
    """Contrast a weighted positive sum against the unweighted negative sum."""
    norm_a = torch.norm(a, dim=1, keepdim=True)
    norm_b = torch.norm(b, dim=1, keepdim=True)
    cosine = (a @ b.T) / (norm_a @ norm_b.T + 1e-8)
    logits = cosine / 0.5

    off_diag = 1.0 - torch.eye(len(a), device=a.device)
    positives = weights if keep_self else weights * off_diag
    mass = positives.sum(dim=1, keepdim=True)
    valid = mass.squeeze(1) > 1e-8
    if not valid.any():
        return logits.new_tensor(0.0)
    normalized = positives / mass.clamp(min=1e-8)
    negatives = off_diag * (positives <= 1e-8).float()

    peak = logits.max(dim=1, keepdim=True).values.detach()
    scores = torch.exp(logits - peak)

    def log_sum(mask):
        return torch.log((scores * mask).sum(dim=1).clamp(min=1e-12)) + peak.squeeze(1)

    loss = -(log_sum(normalized) - log_sum(negatives))
    return loss[valid].mean()


def contrastive_loss(embeddings, consensus, graphs, graph, pi):
    refinement = weighted_lse(consensus, consensus, graph)
    preservation = alignment = 0.0
    identity = torch.eye(len(graph), device=graph.device)
    for v, embedding in enumerate(embeddings):
        local = 0.5 * graphs[v] + 0.5 * graph
        preservation = preservation + pi[v] * weighted_lse(embedding, embedding, local)
        # Only alignment uses the same sample as a positive across spaces.
        alignment = alignment + pi[v] * weighted_lse(
            embedding, consensus, graph + identity, keep_self=True
        )
    return refinement + preservation + alignment
