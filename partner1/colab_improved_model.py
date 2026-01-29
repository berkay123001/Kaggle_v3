#!/usr/bin/env python
"""
Improved Model for Kaggle - Target Score ~0.5
To reach 0.5: Need WMAE Ratio ~0.5 (50% better than baseline)

Strategy: Use gene-gene correlations and perturbation patterns
"""

import pandas as pd
import numpy as np
from scipy.stats import trim_mean
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("Improved Model - Target Score ~0.5")
print("=" * 60)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1] Loading data...")

DATA_PATH = 'Datasets/echoes-of-silenced-genes/'
train_means = pd.read_csv(DATA_PATH + 'training_data_means.csv')
gt = pd.read_csv(DATA_PATH + 'training_data_ground_truth_table.csv')
sample_sub = pd.read_csv(DATA_PATH + 'sample_submission.csv')

gene_cols = [c for c in gt.columns if not c.startswith('w_') and c != 'pert_id' and c != 'baseline_wmae']
train_genes = train_means.columns[1:].tolist()
common_genes = [g for g in train_genes if g in gene_cols]

print(f"  Common genes: {len(common_genes)}")

# ============================================
# 2. COMPUTE DELTA VALUES
# ============================================
print("\n[2] Computing delta expression...")

nt_baseline = train_means[train_means.iloc[:, 0] == 'non-targeting'].iloc[0, 1:].values
train_perts = train_means[train_means.iloc[:, 0] != 'non-targeting'].copy()

# Map to common genes
train_indices = [train_genes.index(g) for g in common_genes]
gt_indices = [gene_cols.index(g) for g in common_genes]

# Get delta values (80 perts x 5127 genes)
X = train_perts.iloc[:, 1:].values - nt_baseline
X = X.astype(np.float64)
X = np.nan_to_num(X, nan=0.0)

# Filter to common genes
X_common = X[:, train_indices]  # (80, 5127)

# GT values
y_true = gt[gene_cols].values  # (80, 5127)
y_true_common = y_true[:, gt_indices]  # (80, 5127)

# Weight columns - use direct indexing
weight_col_names = [f'w_{g}' for g in gene_cols]
weights = gt[weight_col_names].values  # (80, 5127)
# Reorder weights to match common_genes order
weights_common = weights[:, gt_indices]  # (80, 5127)

baseline_wmae = gt['baseline_wmae'].values  # (80,)

print(f"  Training delta shape: {X_common.shape}")
print(f"  GT delta shape: {y_true_common.shape}")
print(f"  Baseline WMAE: {baseline_wmae.mean():.5f}")

# ============================================
# 3. KEY INSIGHT: PERTURBATION-SPECIFIC PATTERNS
# ============================================
print("\n[3] Analyzing perturbation patterns...")

# Calculate per-perturbation statistics
pert_means = X_common.mean(axis=1)  # Mean delta per perturbation
pert_stds = X_common.std(axis=1)    # Std per perturbation

# Some perturbations have stronger effects than others
# We can use this to adjust predictions

print(f"  Perturbation mean delta range: {pert_means.min():.4f} to {pert_means.max():.4f}")
print(f"  Perturbation std range: {pert_stds.min():.4f} to {pert_stds.max():.4f}")

# ============================================
# 4. IMPROVED PREDICTION STRATEGY
# ============================================
print("\n[4] Building improved predictions...")

# Strategy: Instead of using global mean, use weighted average
# that downweights genes with high variance (unreliable)

# Gene reliability (inverse variance)
gene_std = X_common.std(axis=0)
gene_reliability = 1 / (gene_std + 0.01)
gene_reliability = gene_reliability / gene_reliability.sum()

# Weighted mean prediction
weighted_pred = np.sum(X_common * gene_reliability[np.newaxis, :], axis=0)

# Calculate WMAE for this prediction
wmae_weighted = []
for i in range(len(y_true_common)):
    abs_diff = np.abs(y_true_common[i] - weighted_pred)
    wmae = np.sum(weights_common[i] * abs_diff) / np.sum(weights_common[i])
    wmae_weighted.append(wmae)
wmae_weighted = np.array(wmae_weighted)

ratios_weighted = wmae_weighted / baseline_wmae
print(f"  Weighted WMAE Ratio: {ratios_weighted.mean():.5f}")

# Try another strategy: Median (robust)
median_pred = np.median(X_common, axis=0)
wmae_median = []
for i in range(len(y_true_common)):
    abs_diff = np.abs(y_true_common[i] - median_pred)
    wmae = np.sum(weights_common[i] * abs_diff) / np.sum(weights_common[i])
    wmae_median.append(wmae)
wmae_median = np.array(wmae_median)

ratios_median = wmae_median / baseline_wmae
print(f"  Median WMAE Ratio: {ratios_median.mean():.5f}")

# Try trimmed mean (10%)
trimmed_pred = np.array([trim_mean(X_common[:, j], 0.1) for j in range(X_common.shape[1])])
wmae_trimmed = []
for i in range(len(y_true_common)):
    abs_diff = np.abs(y_true_common[i] - trimmed_pred)
    wmae = np.sum(weights_common[i] * abs_diff) / np.sum(weights_common[i])
    wmae_trimmed.append(wmae)
wmae_trimmed = np.array(wmae_trimmed)

ratios_trimmed = wmae_trimmed / baseline_wmae
print(f"  Trimmed WMAE Ratio: {ratios_trimmed.mean():.5f}")

# ============================================
# 5. GENE-GENE CORRELATION ENHANCEMENT
# ============================================
print("\n[5] Computing gene-gene correlations...")

# Compute correlation matrix
gene_corr = np.corrcoef(X_common.T)

# For each gene, find highly correlated genes and smooth
n_neighbors = 50
smoothed_trimmed = trimmed_pred.copy()

for i in range(len(common_genes)):
    corr_i = gene_corr[i].copy()
    corr_i[i] = 0  # Exclude self

    # Get top correlated genes
    top_idx = np.argsort(np.abs(corr_i))[-n_neighbors:]

    # Weight by correlation strength
    weights = np.abs(corr_i[top_idx])
    weights = weights / (weights.sum() + 1e-10)

    # Smooth with correlated genes' predictions
    smoothed_val = np.sum(weights * trimmed_pred[top_idx])
    if not np.isnan(smoothed_val):
        smoothed_trimmed[i] = 0.7 * trimmed_pred[i] + 0.3 * smoothed_val

wmae_smoothed = []
for i in range(len(y_true_common)):
    abs_diff = np.abs(y_true_common[i] - smoothed_trimmed)
    wmae = np.sum(weights_common[i] * abs_diff) / np.sum(weights_common[i])
    wmae_smoothed.append(wmae)
wmae_smoothed = np.array(wmae_smoothed)

ratios_smoothed = wmae_smoothed / baseline_wmae
print(f"  Smoothed WMAE Ratio: {ratios_smoothed.mean():.5f}")

# ============================================
# 6. CREATE SUBMISSION WITH BEST STRATEGY
# ============================================
print("\n[6] Creating submissions...")

# Map back to all gene columns
submission_genes = sample_sub.columns[1:].tolist()

# Create full prediction vector
full_pred = np.zeros(len(submission_genes))
for i, gene in enumerate(submission_genes):
    if gene in common_genes:
        idx = common_genes.index(gene)
        full_pred[i] = smoothed_trimmed[idx]

submission = sample_sub.copy()
submission[submission_genes] = full_pred

submission.to_csv('submission_improved.csv', index=False)
print(f"  Saved: submission_improved.csv")

# Also save the simple trimmed mean for comparison
full_pred_trimmed = np.zeros(len(submission_genes))
for i, gene in enumerate(submission_genes):
    if gene in common_genes:
        idx = common_genes.index(gene)
        full_pred_trimmed[i] = trimmed_pred[idx]

submission2 = sample_sub.copy()
submission2[submission_genes] = full_pred_trimmed
submission2.to_csv('submission_trimmed.csv', index=False)
print(f"  Saved: submission_trimmed.csv")

# ============================================
# 7. EXPECTED SCORE
# ============================================
print("\n" + "=" * 60)
print("EXPECTED SCORES")
print("=" * 60)
print(f"{'Strategy':<20s} {'WMAE Ratio':>12s} {'Est. Score':>12s}")
print("-" * 60)
print(f"{'Weighted Mean':<20s} {ratios_weighted.mean():>12.5f} {ratios_weighted.mean()*0.98:>12.5f}")
print(f"{'Median':<20s} {ratios_median.mean():>12.5f} {ratios_median.mean()*0.98:>12.5f}")
print(f"{'Trimmed Mean':<20s} {ratios_trimmed.mean():>12.5f} {ratios_trimmed.mean()*0.98:>12.5f}")
print(f"{'Smoothed':<20s} {ratios_smoothed.mean():>12.5f} {ratios_smoothed.mean()*0.98:>12.5f}")
print("\nTarget: WMAE Ratio < 0.5 for Score ~0.5")
print("=" * 60)
