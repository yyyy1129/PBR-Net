# Reproducibility Notes

## Training Schedule

The paper follows an HS3-Bench-style epoch protocol:

| Dataset | Epochs |
|---|---:|
| HyKo2-VIS | 500 |
| HSI-Drive | 300 |

## Default PBR-Net Configuration

| Item | Value |
|---|---|
| Encoder stages adapted by HSSA | C1, C2 |
| Bridge stages | C1, C2, C3, C4 |
| Decoder guidance | SGM |
| Material tokens | 8 |
| Semantic token grid | 2x2 |
| Embedding dimension | 256 |

## Reporting

Report at least the following metrics:

- Jaccard / mIoU
- Macro-F1
- Mean class accuracy
- Overall pixel accuracy

When comparing methods, use the same data split, crop policy, input bands, training epochs, and augmentation policy.

## Randomness

For a reproducible run, fix the seed in the training framework and record:

- PyTorch version
- CUDA version
- GPU model
- Dataset split
- Config file
- Checkpoint path
