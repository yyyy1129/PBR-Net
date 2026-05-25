# PBR-Net

Official implementation scaffold for **PBR-Net: Prototype-Based Material Evidence Bridging Network for Hyperspectral Street-Scene Semantic Segmentation**.

PBR-Net is designed for hyperspectral semantic segmentation in driving scenes. The model keeps the architecture intentionally compact: shallow hyperspectral feature-channel adaptation, a prototype-based material evidence bridge, and lightweight semantic-guided decoding.

![PBR-Net overview](assets/pbrnet_overview.png)

## Highlights

- **Shallow feature-channel adaptation.** HSSA is applied to the shallow encoder stages to prepare material-sensitive feature cues before high-level semantic abstraction.
- **Prototype-based material evidence bridge.** PBRB converts shallow spectral evidence and deeper semantic evidence into compact material and semantic tokens, then transfers material-aware guidance through cross-attention.
- **Lightweight decoder guidance.** SGM injects the bridge output into the decoder without adding a heavy decoder adapter.
- **Paper default.** The final reported model uses 8 material tokens and a 2x2 semantic token grid.

## Repository Structure

```text
PBR-Net/
  pbrnet/
    models/pbr_net.py          # Core PBR-Net architecture
  configs/
    pbrnet_hyko2.yaml          # HyKo2-VIS paper protocol
    pbrnet_hsidrive.yaml       # HSI-Drive paper protocol
    ablations/                 # Paper-facing component ablations
    token_sensitivity/         # Token count sensitivity configs
  scripts/
    smoke_test.py              # Import and forward-pass check
    train_hyko2.sh             # Training wrapper template
    train_hsidrive.sh          # Training wrapper template
    eval_hyko2.sh              # Evaluation wrapper template
    eval_hsidrive.sh           # Evaluation wrapper template
  tools/
    profile_model.py           # Lightweight parameter/FLOP helper
  docs/
    DATASETS.md
    RESULTS.md
    REPRODUCIBILITY.md
    MODEL_ZOO.md
  assets/
    pbrnet_overview.png
    sgm_module.png
```

## Installation

```bash
git clone https://github.com/yyyy1129/PBR-Net.git
cd PBR-Net
conda create -n pbrnet python=3.10 -y
conda activate pbrnet
pip install -r requirements.txt
pip install -e .
```

The model code is framework-light and only requires PyTorch. Full training in the paper follows the HS3-Bench-style protocol and can be integrated into HyperSeg/MMSeg-style segmentation trainers.

## Quick Check

Run a CPU forward-pass test with a dummy hierarchical backbone:

```bash
python scripts/smoke_test.py --device cpu --in-channels 15 --height 128 --width 128 --num-classes 10
```

Expected output:

```text
PBR-Net smoke test passed: input=(1, 15, 128, 128), output=(1, 10, 128, 128)
```

## Using the Model

```python
import torch
from pbrnet.models import build_pbr_net_compact

backbone = ...  # must return [C1, C2, C3, C4]
model = build_pbr_net_compact(backbone, num_classes=10)

x = torch.randn(1, 15, 256, 512)
logits = model(x)
```

The supplied backbone must return four hierarchical feature maps with stage channels `(64, 128, 320, 512)` by default. Different encoders can be used by passing `stage_channels` to `build_pbr_net_compact`.

The SGM block used by the decoder is shown below.

![SGM module](assets/sgm_module.png)

## Dataset Layout

Datasets are not redistributed in this repository. Please download them from their official sources and organize them under a local dataset root. See [docs/DATASETS.md](docs/DATASETS.md).

```text
data/
  HyKo2-VIS/
  HSI-Drive/
```

## Training

Paper protocol:

- HyKo2-VIS: 500 epochs
- HSI-Drive: 300 epochs
- Metrics: mIoU/Jaccard, macro-F1, mean accuracy, and overall accuracy

Training wrappers are provided as clean templates:

```bash
bash scripts/train_hyko2.sh /path/to/HyKo2-VIS /path/to/output
bash scripts/train_hsidrive.sh /path/to/HSI-Drive /path/to/output
```

These scripts intentionally avoid private server paths or local queue logic. They should be connected to your local HS3-Bench/HyperSeg training entrypoint.

## Main Results

Final paper version: PBR-Net with 8 material tokens and a 2x2 semantic token grid.

| Dataset | Epochs | Jaccard | F1 | Mean Acc. | Overall Acc. |
|---|---:|---:|---:|---:|---:|
| HyKo2-VIS | 500 | 0.6440 | 0.7478 | 0.7353 | 0.8980 |
| HSI-Drive | 300 | 0.7553 | 0.8489 | 0.8360 | 0.9692 |

More result tables and paper-facing ablations are in [docs/RESULTS.md](docs/RESULTS.md).

## Citation

If this repository helps your research, please cite:

```bibtex
@article{pbrnet2026,
  title   = {PBR-Net: Prototype-Based Material Evidence Bridging Network for Hyperspectral Street-Scene Semantic Segmentation},
  author  = {Yuan, Fuqiang and Zhang, Hongkun and Li, Wenjun and Wang, Shuaijun and Wu, Beiqi and Liu, Yihao},
  journal = {Under review},
  year    = {2026}
}
```

## License

This repository is released under the MIT License. Dataset licenses and third-party framework licenses remain with their original owners.

## Acknowledgements

This codebase builds on common semantic segmentation practice and is designed for integration with HS3-Bench/HyperSeg-style training pipelines. We thank the maintainers of the public hyperspectral driving-scene datasets and open-source segmentation frameworks.
