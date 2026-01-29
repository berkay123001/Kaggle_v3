# Partner 2: Colab Strategy (A100 Ready)

**Date:** 2026-01-29
**Goal:** Leverage Colab Pro A100 for memory-intensive operations

## RAM Problem (Local)
- 16GB RAM crashes when loading `training_cells.h5ad` (~350MB uncompressed)
- Solution: Use Colab with 40GB+ RAM

## Colab Pipeline

### Phase 1: Autoencoder Pre-training
```python
# Load single-cell data (safe on A100)
adata = sc.read_h5ad('training_cells.h5ad')
# Filter to 5127 submission genes
adata = adata[:, submission_genes]
# Train Autoencoder (128-dim latent)
# Save: autoencoder.pth
```

### Phase 2: Latent Space Regression
```python
# Encode training means -> latent vectors
# Train MLP: pert_embedding -> latent
# Predict test perts -> decode -> delta
```

### Phase 3: Gene-Gene Correlation (Alternative)
```python
# Compute correlation matrix from single-cell
# Use top correlated genes to refine predictions
```

## Files to Upload to Colab
1. `partner2/src/models/autoencoder.py`
2. `partner2/train_autoencoder.py` (increase epochs to 50)
3. `Datasets/echoes-of-silenced-genes/` folder

## Expected Output
- `autoencoder.pth` (download back to local)
- `submission_p2_ae.csv`

## Sync with Partner 1
Partner 1 is working on:
- XGBoost/LightGBM baselines (local)
- Gene-gene correlation model (Colab)

**Avoid duplication:** Partner 2 focuses on Neural Networks (AE, VAE).
