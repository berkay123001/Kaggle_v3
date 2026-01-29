# Partner 1 Status

**Current State:** Ready to Submit
**Last Activity:** 2026-01-29
**Expected Score:** ~0.983

## Completed
- [x] Data analysis completed
- [x] Delta calculation verified (subtract non-targeting baseline)
- [x] Score calculator created - expected score ~0.983
- [x] Multiple baseline strategies created
- [x] Gene-gene correlation model implemented

## Submission Files (partner1/submissions/)

| File | Strategy | Expected Score | Notes |
|------|----------|----------------|-------|
| `submission_ensemble.csv` | 5-strategy ensemble | ~0.983 | **RECOMMENDED** |
| `submission_mean.csv` | Per-gene mean | ~0.983 | Simple baseline |
| `submission_median.csv` | Per-gene median | ~? | Slightly better variance |
| `submission_correlation_smoothed.csv` | Correlation smoothed | ~? | Gene-gene relationships |
| `submission_stability_weighted.csv` | Stability weighted | ~? | Low variance genes prioritized |
| `submission_trimmed_mean.csv` | Trimmed mean (10%) | ~? | Robust to outliers |

## Expected Score Breakdown

```
WMAE Ratio:     1.00000 (baseline = training mean)
Weighted Cosine: 0.98336
Final Score:    0.98336
```

## Leaderboard Target

To reach leaderboard #1 (score ~1.0), we need:
- **Better WMAE** than baseline (Ratio < 1.0)
- **Higher Wcos** than baseline (>0.983)

Current models predict same value for all validation perturbations (no features available).
To improve, we need to:
1. Use single-cell data (h5ad) for gene-gene relationships
2. External data (pathways, PPI networks)
3. Advanced models (scGPT fine-tuning on Colab)

## Files Ready for Colab

- `colab_correlation_model.py` - Gene correlation model
- `score_calculator.py` - Expected score calculator

## Next Steps

1. **Submit** `submission_ensemble.csv` to Kaggle (1 submission/day)
2. **Analyze** actual score vs expected
3. **Improve** with Colab A100:
   - scGPT fine-tuning
   - Single-cell data analysis
   - External feature engineering

## Notes

- Training means contain log1p-normalized expression
- Delta = (perturbation) - (non-targeting control)
- 80 training perturbations match ground truth perfectly
- Validation perturbations (120) are unseen - no features available
- h5ad file (400MB) too large for local 16GB RAM
