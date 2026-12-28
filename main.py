"""Train DSSF and evaluate the final model on the Table II benchmarks."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from data import DATASETS, load_views
from evaluation import FULL_BATCH_LIMIT, evaluate, final_embedding
from model import DSSF
from structure import affinities

SEEDS = (10, 20, 30, 40, 50)
BATCH_SIZE = 2000


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def schedule(n):
    if n <= FULL_BATCH_LIMIT:
        return n, 200
    return BATCH_SIZE, max(80, round(400 / (n // BATCH_SIZE)))


def train(views, clusters):
    n = len(views[0])
    device = views[0].device
    size, epochs = schedule(n)
    model = DSSF([x.size(1) for x in views], clusters).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    static_graphs = affinities(views) if size == n else None

    model.train()
    for _ in range(epochs):
        order = torch.randperm(n, device=device) if size < n else None
        for start in range(0, n - size + 1, size):
            if order is None:
                batch, graphs = views, static_graphs
            else:
                index = order[start:start + size]
                batch = [x[index] for x in views]
                graphs = affinities(batch)
            output = model(batch, graphs)
            loss = model.compute_loss(batch, graphs, *output)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            last_pi = output[-1].detach()

    return final_embedding(model, views, last_pi, static_graphs)


def run(path, seed, device):
    set_seed(seed)
    data, labels = load_views(path)
    views = [torch.from_numpy(x).to(device) for x in data]
    embedding = train(views, len(np.unique(labels)))
    return evaluate(embedding, labels)


def report(name, scores, std=None):
    fields = []
    for i, metric in enumerate(("ACC", "NMI", "ARI")):
        value = f"{scores[i]:.2f}"
        if std is not None:
            value += f" ± {std[i]:.2f}"
        fields.append(f"{metric} {value}%")
    print(f"{name:<14} " + "  ".join(fields), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=DATASETS, help="Default: all ten datasets")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Default: all five seeds")
    args = parser.parse_args()

    names = (args.dataset,) if args.dataset else DATASETS
    paths = [args.data_dir / f"{name}.mat" for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Missing dataset files: " + ", ".join(missing))

    seeds = (args.seed,) if args.seed is not None else SEEDS
    means = []
    for path in paths:
        scores = np.array([run(path, seed, args.device) for seed in seeds])
        means.append(scores.mean(axis=0))
        report(path.stem, means[-1], scores.std(axis=0, ddof=0) if len(seeds) > 1 else None)
    if len(names) == len(DATASETS):
        report("Macro average", np.mean(means, axis=0))


if __name__ == "__main__":
    main()
