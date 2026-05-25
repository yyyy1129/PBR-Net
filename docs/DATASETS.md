# Datasets

This repository does not redistribute hyperspectral datasets. Please obtain each dataset from its official release channel and follow the corresponding license.

## Expected Layout

```text
data/
  HyKo2-VIS/
    images/
    labels/
    splits/
  HSI-Drive/
    images/
    labels/
    splits/
```

The exact folder names may differ depending on the benchmark code you use. The training wrappers in `scripts/` are intentionally templates so that the repository remains free of private paths and server-specific queue logic.

## Paper Protocol

| Dataset | Input | Epochs |
|---|---|---:|
| HyKo2-VIS | visible-range hyperspectral street scenes | 500 |
| HSI-Drive | hyperspectral driving scenes | 300 |

Use the official train/validation/test splits when available. If you create new splits, record them in `splits/` and report the split definition together with the results.
