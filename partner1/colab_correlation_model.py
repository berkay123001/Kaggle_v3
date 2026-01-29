#!/usr/bin/env python
"""
Gene Correlation Model for Kaggle Echoes of Silenced Genes
Uses gene-gene correlations from training perturbations to improve predictions

Idea: If Gene A and Gene B are highly correlated across perturbations,
and we know Gene A's delta for a new perturbation, we can predict Gene B's delta.

Run on Colab: !python colab_correlation_model.py
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("Gene Correlation Model")
print("=" * 60)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1] Loading data...")

# Update these paths for your environment
DATA_PATH = 'Datasets/echoes-of-silenced-genes/'  # Local
# For Colab, upload files to root and use: ''
# Or connect to Google Drive and use: '/content/drive/MyDrive/kaggle/Datasets/echoes-of-silenced-genes/'

train_means = pd.read_csv(DATA_PATH + 'training_data_means.csv')
sample_sub = pd.read_csv(DATA_PATH + 'sample_submission.csv')

gene_cols = train_means.columns[1:].tolist()
n_genes = len(gene_cols)
n_train = len(train_means) - 1  # exclude non-targeting

print(f"  Training perturbations: {n_train}")
print(f"  Genes: {n_genes}")

# ============================================
# 2. COMPUTE DELTA VALUES
# ============================================
print("\n[2] Computing delta expression...")

# Get non-targeting baseline
nt_baseline = train_means[train_means.iloc[:, 0] == 'non-targeting'].iloc[0, 1:].values

# Get training perturbations
train_perts = train_means[train_means.iloc[:, 0] != 'non-targeting'].copy()
X = train_perts.iloc[:, 1:].values - nt_baseline  # (80, 5127)

# Ensure numeric type and handle NaN
X = X.astype(np.float64)
X = np.nan_to_num(X, nan=0.0)

print(f"  Delta matrix shape: {X.shape}")
print(f"  Mean: {X.mean():.4f}, Std: {X.std():.4f}")

# ============================================
# 3. COMPUTE GENE-GENE CORRELATION
# ============================================
print("\n[3] Computing gene-gene correlations...")

# Filter out constant genes (std = 0 causes issues)
gene_std = X.std(axis=0)
varying_genes = gene_std > 1e-6
n_varying = varying_genes.sum()

print(f"  Varying genes: {n_varying}/{n_genes}")

# Use only varying genes for correlation
X_varying = X[:, varying_genes]

# Correlation matrix of varying genes
gene_corr_varying = np.corrcoef(X_varying.T)  # (n_varying, n_varying)

print(f"  Correlation matrix shape: {gene_corr_varying.shape}")

# Map back to full gene set
gene_corr = np.eye(n_genes)
varying_indices = np.where(varying_genes)[0]
gene_corr[np.ix_(varying_indices, varying_indices)] = gene_corr_varying

# For each gene, find highly correlated genes
n_neighbors = 20  # Number of correlated genes to use
correlation_strength = 0.7  # Minimum correlation threshold

print(f"  Correlation matrix computed")
print(f"  Using top {n_neighbors} correlated genes per prediction")

# ============================================
# 4. CREATE PREDICTIONS USING CORRELATION
# ============================================
print("\n[4] Creating correlation-smoothed predictions...")

# Start with simple mean baseline
mean_delta = X.mean(axis=0)  # Shape: (5127,)

# For each gene, smooth its prediction using correlated genes
smoothed_delta = mean_delta.copy()

for i in range(n_genes):
    # Get correlations for gene i
    corr_i = gene_corr[i]

    # Find highly correlated genes (positive correlation only)
    # Exclude the gene itself
    corr_i[i] = 0

    # Get top correlated genes
    top_idx = np.argsort(corr_i)[-n_neighbors:]

    # Weight genes by correlation strength
    weights = np.abs(corr_i[top_idx])
    weights = weights / (weights.sum() + 1e-10)

    # Smoothed prediction = weighted average of correlated genes' means
    smoothed_val = np.sum(weights * mean_delta[top_idx])
    if not np.isnan(smoothed_val) and not np.isinf(smoothed_val):
        smoothed_delta[i] = smoothed_val
    else:
        smoothed_delta[i] = mean_delta[i]  # Fallback to original

    if (i + 1) % 1000 == 0:
        print(f"  Processed {i + 1}/{n_genes} genes...")

# Compare predictions
print(f"\n  Original mean delta std: {mean_delta.std():.4f}")
print(f"  Smoothed delta std: {smoothed_delta.std():.4f}")

# ============================================
# 5. DIFFERENT STRATEGIES
# ============================================
print("\n[5] Creating multiple prediction strategies...")

strategies = {}

# Strategy 1: Simple mean
strategies['mean'] = mean_delta

# Strategy 2: Correlation-smoothed
strategies['correlation_smoothed'] = smoothed_delta

# Strategy 3: Median
strategies['median'] = np.median(X, axis=0)

# Strategy 4: Trimmed mean (10% each side)
from scipy.stats import trim_mean
strategies['trimmed_mean'] = np.array([trim_mean(X[:, j], 0.1) for j in range(n_genes)])

# Strategy 5: Weighted by gene stability (inverse std)
gene_std = X.std(axis=0)
stability_weights = 1 / (gene_std + 0.01)
stability_weights = stability_weights / stability_weights.sum()
weighted_mean = mean_delta * stability_weights * len(gene_cols)  # Renormalize
strategies['stability_weighted'] = weighted_mean

# Strategy 6: Ensemble of all (excluding NaN)
ensemble_pred = np.zeros_like(mean_delta)
valid_count = 0
for name, pred in strategies.items():
    if not np.any(np.isnan(pred)):
        ensemble_pred += pred
        valid_count += 1
if valid_count > 0:
    ensemble_pred /= valid_count
strategies['ensemble'] = ensemble_pred

# Remove NaN strategies
strategies = {k: v for k, v in strategies.items() if not np.any(np.isnan(v))}

# Print stats
print(f"\n  Strategy Statistics:")
for name, pred in strategies.items():
    print(f"    {name:20s}: mean={pred.mean():.5f}, std={pred.std():.5f}")

# ============================================
# 6. SAVE SUBMISSIONS
# ============================================
print("\n[6] Saving submissions...")

for name, pred in strategies.items():
    submission = sample_sub.copy()
    submission[gene_cols] = pred

    filename = f'submission_{name}.csv'
    submission.to_csv(filename, index=False)
    print(f"  Saved: {filename}")

# ============================================
# 7. RECOMMENDATION
# ============================================
print("\n" + "=" * 60)
print("RECOMMENDATION")
print("=" * 60)
print("\nFor first submission, use: submission_ensemble.csv")
print("\nThis combines:")
print("  - Simple mean")
print("  - Correlation-smoothed mean")
print("  - Median")
print("  - Trimmed mean")
print("  - Stability-weighted mean")
print("\nUpload to Kaggle and check the score!")
print("=" * 60)
