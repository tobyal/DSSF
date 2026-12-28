"""Dual-Space Reliability-Guided Spectral Fusion."""

import torch
from torch import nn

from fusion import contrastive_loss, fuse, polar
from structure import filter_inputs, laplacian_trace, reliability, weighted_sum


def mlp(widths):
    layers = []
    for i, (source, target) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(source, target))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DSSF(nn.Module):
    def __init__(self, input_sizes, clusters):
        super().__init__()
        count = len(input_sizes)
        self.register_buffer("pi_ema", torch.full((count,), 1.0 / count))
        widths = (256, 512, 512)
        self.encoders = nn.ModuleList(mlp((d, *widths)) for d in input_sizes)
        self.decoders = nn.ModuleList(mlp((*reversed(widths), d)) for d in input_sizes)
        self.head = nn.Sequential(nn.Linear(widths[-1], 256), nn.Linear(256, clusters))

    def encode(self, views):
        assignments, reconstructions = [], []
        for x, encoder, decoder in zip(views, self.encoders, self.decoders):
            z = encoder(x)
            assignments.append(torch.softmax(self.head(z), dim=1))
            reconstructions.append(decoder(z))
        return assignments, reconstructions

    def forward(self, views, graphs):
        filtered = filter_inputs(views, graphs, self.pi_ema)
        assignments, reconstructions = self.encode(filtered)
        embeddings = [polar(p) for p in assignments]
        pi = reliability(embeddings, graphs)
        if self.training:
            self.pi_ema.mul_(0.8).add_(0.2 * pi)
        consensus = fuse(embeddings, pi)
        return reconstructions, embeddings, consensus, pi

    @staticmethod
    def compute_loss(views, graphs, reconstructions, embeddings, consensus, pi):
        """Section III-D. Reconstruct the preprocessed inputs before filtering."""
        rec = 0.0
        for x, decoded in zip(views, reconstructions):
            rec = rec + ((x - decoded) ** 2).mean() / x.var().detach().clamp(min=1e-4)
        rec = rec / len(views)

        local = 0.0
        for v, embedding in enumerate(embeddings):
            local = local + pi[v] * laplacian_trace(graphs[v], embedding)
        graph = weighted_sum(graphs, pi)
        spectral = 0.5 * local + 0.5 * laplacian_trace(graph, consensus)
        contrast = contrastive_loss(embeddings, consensus, graphs, graph, pi)
        return rec + 1.0 * contrast + 0.05 * spectral
