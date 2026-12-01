# MEFlow

Research reproducibility edition v1.0.0 (2026-11-29).

Authors: Juan Deng, Yunlong Wang, and Shujun Liu.

The source code in this repository is publicly accessible to facilitate
independent verification and reproducibility. Please see the LICENSE for
permitted uses; raw datasets and pretrained checkpoints are not included.

Official research code for **Generative Multimodal Remote Sensing Image
Classification Using Conditional Flows**.

MEFlow formulates center-pixel classification as conditional transport from a
fixed optical projection to a class-label state. A two-level U-Net predicts the
velocity field using the interpolated state and auxiliary modality as its main
input. Independently encoded optical, auxiliary, and temporal conditions are
injected at three resolutions. Pure-PyTorch two-dimensional Mamba modules are
used in the full-resolution input branch and both condition encoders.

This repository contains the final model configuration used for
Houston, Trento, and GRSS-DFC-2007. Ablation-only architectures, raw datasets,
and pretrained checkpoints are not included.

## Method defaults

| Setting | Value |
| --- | --- |
| Patch size | 23 x 23 |
| Center position | 11 (zero based) |
| Random seed | 42 |
| Epochs | 800 |
| Batch size | 64 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Scheduler | Cosine annealing |
| Gradient clipping | 1.0 |
| Euler steps | 1 |

## Repository layout

```text
MEFlow/
├── configs/                 reference configurations for three datasets
├── data/                    generated .pt files (not tracked)
├── licenses/                retained third-party license text
├── outputs/                 checkpoints and results (not tracked)
├── preprocess_houston.py
├── preprocess_trento.py
├── preprocess_grss.py
├── train.py
├── evaluate.py
├── predict_full_scene.py
├── model.py
├── projector.py             fixed QR-orthogonal 1 x 1 projector
├── loss.py
├── mamba.py
├── mamba_2d_crossscan.py
├── pscan.py
├── metrics.py
├── seed.py
├── THIRD_PARTY_NOTICES.md
└── LICENSE
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Data preparation

The datasets must be obtained from their respective providers. The current
preprocessing scripts expect the following MATLAB fields:

| Dataset | Optical | Auxiliary | Ground truth |
| --- | --- | --- | --- |
| Houston | `HSI_data` | `LiDAR_data` | `ground` |
| Trento | `HSI_data` | `LiDAR_data` | `ground` |
| GRSS-DFC-2007 | `Landsat1994` | `ERS94_oct_03` | `GT` |

```bash
python preprocess_houston.py --raw /path/Houston_data.mat --output data/houston_patch23.pt
python preprocess_trento.py --raw /path/trento_data.mat --output data/trento_patch23.pt
python preprocess_grss.py --raw /path/2007_LANDSAT_ERS_Pavia.mat --output data/grss_patch23.pt
```

All scripts use class-wise sampling with seed 42 and 23 x 23 center-labeled
patches. PCA (with whitening) and min-max normalization are fitted on the full
scene, matching the reported experimental protocol. Processed labels are
stored as zero-based class indices.

## Training

The YAML files under `configs/` contain the complete paper settings. Run each
experiment twice by changing `--run` from 1 to 2.

```bash
python train.py --config configs/houston.yaml --run 1
python train.py --config configs/trento.yaml --run 1
python train.py --config configs/grss.yaml --run 1
```

Paths in the YAML files are repository-relative and can be changed for local
use. Run commands from the repository root.

Training saves the checkpoint with the best validation OA, an epoch-history
CSV, and a training-summary CSV.

## Evaluation

```bash
python evaluate.py --config configs/houston.yaml --run 1
```

The evaluator reports OA, AA, Kappa, per-class accuracy, and inference time.

## Full-scene prediction

```bash
python predict_full_scene.py \
  --config configs/houston.yaml \
  --data data/houston_patch23.pt \
  --raw /path/Houston_data.mat \
  --checkpoint outputs/houston/run1/H51_run1_best.pth \
  --output outputs/houston/run1/prediction_map.png \
  --mask-background
```

With `--mask-background`, inference is performed only at labeled ground-truth
pixels and unlabeled pixels remain black. This is substantially faster than
full-scene inference. Omit the option to classify every pixel in the scene.
Reduce `--batch-size` when GPU memory is limited.

## Reproducibility notes

- The fixed spectral projector is initialized by QR decomposition with seed
  42 and is frozen by default.
- The flow target is the class-label state minus the projected optical state.
- Training applies MSE supervision at the patch center only.
- Inference uses one Euler update followed by center-position argmax.
- GPU kernels and software versions can still produce small numerical
  differences across machines.

## Third-party code

The provenance of the Mamba and parallel-scan modules is documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The upstream MIT license is
preserved under `licenses/`.

## Citation

Please cite the authors' original work when referring to MEFlow. Until the
paper's publication metadata is finalized, use the software citation in
[`CITATION.cff`](CITATION.cff).

## License

The original MEFlow project code is provided to authorized recipients for
non-commercial academic verification and reproducibility only. See
[`LICENSE`](LICENSE). Third-party portions remain governed by the licenses
and notices identified in `THIRD_PARTY_NOTICES.md`.
