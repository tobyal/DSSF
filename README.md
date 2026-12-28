# DSSF

**How Much Should Each Neighbor Matter? Reliability-Guided Spectral Fusion for Multi-View Clustering**

DSSF uses view reliability to fuse local graphs and spectral embeddings, then combines structural affinity and spectral similarity to weight positive neighbors.

## Setup

Tested on Linux with Python 3.10 and PyTorch 2.3.1 (CUDA 11.8). In a fresh environment, run

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Data

Download the MAT files from the linked snapshots and put them directly in `data/`, keeping the names and capitalization below.

- [Cai et al., MCSF](https://github.com/bingly/MCSF/tree/a19b41d5659ada8cf274be698b3b741e61b699ef/datasets) — `3Sources.mat`, `MSRCv1.mat`, `EYaleB10.mat`, `MNIST_USPS.mat`
- [Multi-view Datasets](https://github.com/zhou572/Multi-view-Datasets/tree/f38a4c706d5b08d7dc7d58b232fa711a40eeb88c) — `COIL20.mat`, `Hdigit.mat`, `BBCSport.mat`, `Handwritten.mat`, `Scene_15.mat`, `Caltech101-20.mat`

## Reproduce Table II

```bash
python main.py --data-dir ./data --dataset 3Sources
python main.py --data-dir ./data
```

Use `--device cpu` or `--device cuda:0` to select a device and `--seed 10` for a single run.

ACC, NMI and ARI are percentages. The default reports mean ± population standard deviation over seeds 10, 20, 30, 40 and 50, then averages the unrounded means equally across all ten datasets for the full run.
