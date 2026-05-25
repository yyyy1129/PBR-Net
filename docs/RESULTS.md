# Results

The paper-facing model is **PBR-Net** with HSSA, PBRB, SGM, 8 material tokens, and a 2x2 semantic token grid.

## Main Results

| Dataset | Epochs | Jaccard | F1 | Mean Acc. | Overall Acc. |
|---|---:|---:|---:|---:|---:|
| HyKo2-VIS | 500 | 0.6440 | 0.7478 | 0.7353 | 0.8980 |
| HSI-Drive | 300 | 0.7553 | 0.8489 | 0.8360 | 0.9692 |

## Component Ablation

These ablations remove components that exist in the final architecture.

| Variant | HyKo2 Jaccard | HyKo2 F1 | HSI-Drive Jaccard | HSI-Drive F1 |
|---|---:|---:|---:|---:|
| PBR-Net | 0.6440 | 0.7478 | 0.7553 | 0.8489 |
| w/o PBRB-guided pathway | 0.6308 | 0.7316 | 0.7489 | 0.8438 |
| w/o HSSA | 0.6272 | 0.7380 | 0.7578 | 0.8512 |
| w/o SGM | 0.6065 | 0.7148 | 0.7584 | 0.8518 |

The table shows the contribution of the final architecture components under the full training protocol. The complete bridge-guided pathway gives the clearest gain on HyKo2-VIS, while the HSI-Drive results indicate that individual components interact differently with dataset scale and class distribution.

## Token Sensitivity

The final paper default uses 8 material tokens and a 2x2 semantic token grid. Dense semantic grids can improve one dataset while reducing cross-dataset balance, so the default is selected for stable overall behavior rather than a single-dataset peak.

![Token sensitivity](../assets/token_sensitivity.png)
