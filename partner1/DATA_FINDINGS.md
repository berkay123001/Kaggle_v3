# Partner 1: Data Analysis Findings

**Date:** 2026-01-29
**Status:** Baseline Ready

## Dataset Structure

| File | Shape | Description |
|------|-------|-------------|
| `training_data_means.csv` | 81 pert × 5,127 genes | **Log1p-normalized expression** (NOT delta!) |
| `training_data_ground_truth_table.csv` | 80 pert × 10,255 genes | **Delta expression** (log2 fold change, neg/pos mixed) |
| `sample_submission.csv` | 120 pert × 5,127 genes | 60 train + 60 validation perturbations |
| `training_cells.h5ad` | 17,882 cells × 19,226 genes | Single-cell RNA-seq (use in Colab only - too big for 16GB RAM) |

## Key Finding: Delta Calculation Required

**Critical:** `training_data_means.csv` contains normalized expression values, NOT delta.

To get delta expression:
```
Delta = (perturbation expression) - (non-targeting control expression)
```

The `non-targeting` row is the baseline/control.

## Verification

After subtracting non-targeting baseline:
- Training delta: mean=-0.0018, std=0.0569, min=-3.78, max=1.69
- Ground truth delta: mean=-0.0017, std=0.0569, min=-3.78, max=1.69
- **80 perturbations match perfectly between training and ground truth!**

## Validation Perturbations

Sample submission contains 120 perturbations (pert_1 to pert_120):
- These are validation perturbations
- None of them overlap with training set
- Must predict delta for genes we've never seen perturbed before

## Competition Metrics

1. **WMAE Ratio** - Weighted Mean Absolute Error compared to baseline
2. **Wcos** - Weighted Cosine Similarity with smoothstep gating
3. **Final Score** = WMAE Ratio × Wcos

**Important:** Must perform better than baseline to get positive score.

## Baseline Submissions Created

| File | Description |
|------|-------------|
| `submission_p1_mean_delta.csv` | Average delta across 80 training perturbations |
| `submission_p1_median_delta.csv` | Median delta across 80 training perturbations |
| `submission_p1_zero.csv` | All zeros (no change prediction) |

**Recommended for first submission:** `submission_p1_mean_delta.csv`

## Next Steps (Cephe 1: Local)

1. ✅ Simple baseline (mean delta) - DONE
2. ⏭️ Scanpy with PCA (50 components) - skip h5ad, use means directly
3. ⏭️ XGBoost/LightGBM on training deltas
4. ⏭️ Ensemble of baselines

## Next Steps (Cephe 2: Colab A100)

1. Load h5ad with scanpy
2. Compute gene-gene correlations
3. scGPT fine-tuning

## Notes for Partner 2

Partner 2's metric implementation may have issues - got 0 score on Kaggle.
The key is understanding that training_means needs baseline subtraction to get deltas.
