#!/usr/bin/env python
"""
Score Calculator - Estimate expected Kaggle score
Usage: python score_calculator.py
"""

import pandas as pd
import numpy as np

print("=" * 60)
print("Score Calculator - Expected Kaggle Score")
print("=" * 60)

# Load data
gt = pd.read_csv('Datasets/echoes-of-silenced-genes/training_data_ground_truth_table.csv')

# Get gene columns (all except pert_id and weight columns)
gene_cols = [c for c in gt.columns if not c.startswith('w_') and c != 'pert_id']
weight_cols = [c for c in gt.columns if c.startswith('w_')]

print(f"\nGene columns: {len(gene_cols)}")
print(f"Weight columns: {len(weight_cols)}")

# Align: make sure we have matching gene/weight pairs
# GT might have different ordering, so we pair them
gene_weight_pairs = []
for g in gene_cols:
    w = f'w_{g}'
    if w in gt.columns:
        gene_weight_pairs.append((g, w))

print(f"Paired gene-weight columns: {len(gene_weight_pairs)}")

# Extract aligned data
paired_genes = [p[0] for p in gene_weight_pairs]
paired_weights = [p[1] for p in gene_weight_pairs]

y_true = gt[paired_genes].values.astype(float)
weights = gt[paired_weights].values.astype(float)

print(f"\nData shapes:")
print(f"  y_true: {y_true.shape}")
print(f"  weights: {weights.shape}")

print(f"\nGround Truth Stats:")
print(f"  Mean: {y_true.mean():.5f}")
print(f"  Std: {y_true.std():.5f}")
print(f"  Min: {y_true.min():.5f}, Max: {y_true.max():.5f}")

# ============================================
# CALCULATE WMAE FOR DIFFERENT STRATEGIES
# ============================================

def calculate_wmae(y_true, y_pred, weights):
    """Calculate WMAE across all perturbations"""
    wmae_scores = []
    for i in range(len(y_true)):
        abs_diff = np.abs(y_true[i] - y_pred[i])
        wmae = np.sum(weights[i] * abs_diff) / np.sum(weights[i])
        wmae_scores.append(wmae)
    return np.array(wmae_scores)

# Baseline 1: All zeros (no change prediction)
baseline_zero = np.zeros_like(y_true)
wmae_zero = calculate_wmae(y_true, baseline_zero, weights)

# Baseline 2: Overall mean
overall_mean = y_true.mean()
baseline_mean = np.full_like(y_true, overall_mean)
wmae_mean = calculate_wmae(y_true, baseline_mean, weights)

# Baseline 3: Per-gene mean (from training data)
train_means = pd.read_csv('Datasets/echoes-of-silenced-genes/training_data_means.csv')
nt_baseline = train_means[train_means.iloc[:, 0] == 'non-targeting'].iloc[0, 1:].values
train_perts = train_means[train_means.iloc[:, 0] != 'non-targeting']
X = train_perts.iloc[:, 1:].values - nt_baseline
X = X.astype(np.float64)

# Map training genes to GT genes
train_genes = train_means.columns[1:].tolist()
common_genes = [g for g in train_genes if g in paired_genes]
train_indices = [train_genes.index(g) for g in common_genes]
gt_indices = [paired_genes.index(g) for g in common_genes]

print(f"\nCommon genes between train and GT: {len(common_genes)}")

# Calculate per-gene mean from training
per_gene_mean = X[:, train_indices].mean(axis=0)  # Shape: (n_common,)

# Create prediction with proper gene ordering
baseline_per_gene = np.zeros_like(y_true)
for gt_idx, train_idx in zip(gt_indices, train_indices):
    baseline_per_gene[:, gt_idx] = per_gene_mean[train_idx - train_indices[0]]

wmae_per_gene = calculate_wmae(y_true, baseline_per_gene, weights)

print("\n" + "=" * 60)
print("WMAE Results (Lower is Better)")
print("=" * 60)
print(f"{'Strategy':<25s} {'Mean WMAE':>12s} {'vs Zero':>10s}")
print("-" * 60)
print(f"{'Zero Prediction':<25s} {wmae_zero.mean():>12.5f} {1.0:>10.5f}")
print(f"{'Overall Mean':<25s} {wmae_mean.mean():>12.5f} {(wmae_mean.mean()/wmae_zero.mean()):>10.5f}")
print(f"{'Per-Gene Mean (Train)':<25s} {wmae_per_gene.mean():>12.5f} {(wmae_per_gene.mean()/wmae_zero.mean()):>10.5f}")

# WMAE Ratio (competition metric)
# According to overview: R = (1/K) * sum(WMAE_model / WMAE_baseline)
# But what is WMAE_baseline? It says "arithmetic mean of training perturbations"
# Let's assume the baseline IS the per-gene mean from training

baseline_wmae_for_ratio = wmae_per_gene  # This is our "baseline"
ratios = wmae_per_gene / wmae_per_gene  # Ratio against itself = 1.0
wmae_ratio = ratios.mean()

print(f"\nWMAE Ratio (vs training mean): {wmae_ratio:.5f}")

# ============================================
# WEIGHTED COSINE SIMILARITY
# ============================================

def smoothstep(x):
    """Smoothstep: 3x² - 2x³"""
    return 3 * x**2 - 2 * x**3

def weighted_cosine(y_true, y_pred, alpha=0.2, beta=2.0):
    """Weighted Cosine Similarity"""
    abs_true = np.abs(y_true.flatten())
    max_val = np.max(abs_true)

    if max_val == 0:
        return 0.0

    # Normalize and apply smoothstep
    normalized = abs_true / max_val
    gate_weights = smoothstep(np.clip((normalized - alpha) / (beta - alpha), 0, 1))
    weights_sq = gate_weights ** 2

    # Weighted cosine
    numerator = np.sum(weights_sq * y_true.flatten() * y_pred.flatten())
    denom1 = np.sqrt(np.sum(weights_sq * y_true.flatten()**2))
    denom2 = np.sqrt(np.sum(weights_sq * y_pred.flatten()**2))

    if denom1 * denom2 == 0:
        return 0.0
    return numerator / (denom1 * denom2)

# Calculate Wcos for our predictions
wcos_zero = weighted_cosine(y_true, baseline_zero)
wcos_mean = weighted_cosine(y_true, baseline_mean)
wcos_per_gene = weighted_cosine(y_true, baseline_per_gene)

print("\n" + "=" * 60)
print("Weighted Cosine Similarity (Higher is Better)")
print("=" * 60)
print(f"Zero Prediction:    {wcos_zero:.5f}")
print(f"Overall Mean:       {wcos_mean:.5f}")
print(f"Per-Gene Mean:      {wcos_per_gene:.5f}")

# ============================================
# FINAL SCORE
# ============================================

# Final = WMAE Ratio × Wcos
# But wait... if WMAE Ratio > 1, score is worse?
# According to overview: "submissions need to perform better than baseline"
# If we predict EXACTLY the baseline, Ratio = 1.0

# Our prediction IS the baseline (per-gene mean from training)
# So WMAE Ratio should be close to 1.0

final_score = wmae_ratio * wcos_per_gene

print("\n" + "=" * 60)
print("EXPECTED SCORE")
print("=" * 60)
print(f"WMAE Ratio:     {wmae_ratio:.5f}")
print(f"Weighted Cosine: {wcos_per_gene:.5f}")
print(f"Final Score:    {final_score:.5f}")

print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)
print("If Final Score ≈ 0.8-0.9: This is a reasonable baseline")
print("If Final Score ≈ 0.5-0.7: We're doing well!")
print("Leaderboard 1.0 is likely around Score > 0.95")
print("=" * 60)
