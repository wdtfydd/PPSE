# Fast and Temporally Stable 3D Human Pose and Shape Estimation from Monocular Videos

Kai Chen · Guoyu Fang · Xiaodong Zhao · Yanxin Wang · Anlei Zhang · Shujie Kong · Lu Liu

**PPSE** · Pedestrian Pose and Shape Estimation · [中文](README_CN.md) · [Video and data guide](docs/data.md)

![PPSE architecture from the manuscript](docs/fig1.png)

## Overview

PPSE estimates a person's 3D pose and shape over a monocular video. A Kalman filter stabilizes 17 tracked keypoints. An LSTM uses the initial 3D skeleton and bounding box geometry to predict joints. Vision-Motion Fusion Cross-Attention (VMFCA) queries the current frame's spatial image features before a recurrent decoder estimates SMPL parameters.

This repository reconstructs the method from the manuscript. Original trained PPSE weights are unavailable. The code uses **12 visual tokens per frame** to give attention multiple regions to select from. The [implementation notes](docs/data.md) describe this change and the optional world motion branch.

## Linux quick start

Use Python 3.9+ and PyTorch. The CPU smoke test generates synthetic inputs in a temporary directory, runs one optimization step, reloads the checkpoint, exports predictions and computes errors. It needs no body model or external weights.

```bash
git clone https://github.com/wdtfydd/PPSE.git
cd PPSE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m unittest discover -s tests -v
bash tests/smoke.sh
```

## Training, inference and evaluation

Prepare one NPZ per person per clip using the [data contract](docs/data.md). Training and evaluation require labels. Use separate directories for different splits. The commands below run on cached features. Add `--body` in the configured video environment for SMPL meshes and joint regression.

```bash
python -m ppse train --config configs/ppse.yaml --data data/train --epochs 10 --device cuda
python -m ppse predict --config configs/ppse.yaml --data data/test --checkpoint runs/ppse.pt --device cuda
python -m ppse evaluate --config configs/ppse.yaml --data data/test --checkpoint runs/ppse.pt --device cuda
```

Use `--transfer PATH` during training to initialize compatible layers from a trusted external checkpoint. The loader reports copied, skipped and newly initialized parameters. Prediction and evaluation require a complete PPSE checkpoint. Never use a smoke-test checkpoint for research results.

## Results reported in the manuscript

The following numbers come from Tables 1 and 2. They have not been remeasured with this reconstruction. Timing covers the reconstruction network on an RTX 3060 and excludes preprocessing and visualization.

| Dataset | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ | ACCEL ↓ |
|---|---:|---:|---:|---:|
| 3DPW | 57.7 | 36.0 | 68.2 | — |
| MPI-INF-3DHP | 86.8 | 56.9 | — | 6.7 |

### 3DPW · Ablation

| Variant | MPJPE ↓ | PA-MPJPE ↓ | PVE ↓ | s/frame ↓ |
|---|---:|---:|---:|---:|
| Transformer | 57.9 | 36.2 | 69.1 | 0.094 |
| w/o Kalman filter | 59.5 | 37.2 | 69.6 | 0.014 |
| w/o image features | 61.7 | 39.0 | 72.1 | 0.013 |
| w/o VMFCA | 61.6 | 38.3 | 71.6 | 0.011 |
| w/o full-image loss | 58.0 | 36.9 | 69.6 | 0.016 |
| **Full model** | **57.7** | **36.0** | **68.2** | **0.016** |

![Qualitative reconstruction examples from the manuscript](docs/fig6.png)

## Citation

```bibtex
@misc{chen_ppse,
  title = {Fast and Temporally Stable 3D Human Pose and Shape Estimation from Monocular Videos},
  author = {Chen, Kai and Fang, Guoyu and Zhao, Xiaodong and Wang, Yanxin and Zhang, Anlei and Kong, Shujie and Liu, Lu},
  howpublished = {Manuscript},
  url = {https://github.com/wdtfydd/PPSE}
}
```

## Acknowledgements

The [recurrent blocks](ppse/recurrent.py) adapt [WHAM](https://github.com/yohanshin/WHAM/tree/2b54f7797391c94876848b905ed875b154c4a295) by Soyong Shin and collaborators. See the [upstream MIT notice](ppse/LICENSE.upstream) and [paper](https://arxiv.org/abs/2312.07531). The optional video pipeline relies on ViTPose, HMR 2.0 and SMPL. Their models, datasets and weights are distributed separately under their respective terms.
