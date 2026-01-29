#!/usr/bin/env python
"""
XGBoost Model for Kaggle Echoes of Silenced Genes
Run this on Google Colab with GPU/Runtime enabled

Usage on Colab:
1. Upload this script and data files
2. !pip install xgboost scanpy
3. !python colab_xgboost_model.py
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("XGBoost Model - Gene Perturbation Prediction")
print("=" * 60)

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1] Loading data...")

train_means = pd.read_csv('training_data_means.csv')
sample_sub = pd.read_csv('sample_submission.csv')
val_perts = pd.read_csv('pert_ids_val.csv')

gene_cols = train_means.columns[1:].tolist()
n_genes = len(gene_cols)
n_train = len(train_means) - 1  # exclude non-targeting

print(f"  Training perturbations: {n_train}")
print(f"  Genes: {n_genes}")
print(f"  Validation perturbations: {len(sample_sub)}")

# ============================================
# 2. COMPUTE DELTA VALUES
# ============================================
print("\n[2] Computing delta expression...")

# Get non-targeting baseline
nt_baseline = train_means[train_means.iloc[:, 0] == 'non-targeting'].iloc[0, 1:].values

# Get training perturbations (exclude non-targeting)
train_perts = train_means[train_means.iloc[:, 0] != 'non-targeting'].copy()
pert_names = train_perts.iloc[:, 0].values

# Delta: perturbation - non-targeting control
X = train_perts.iloc[:, 1:].values - nt_baseline  # Features: gene expression deltas
y = X.copy()  # Target: same (we predict gene-to-gene relationships)

print(f"  X shape: {X.shape}")
print(f"  Mean delta: {X.mean():.4f}, Std: {X.std():.4f}")

# ============================================
# 3. GENE-GENE CORRELATION FEATURES
# ============================================
print("\n[3] Computing gene-gene correlations...")

# Compute correlation matrix across perturbations
gene_corr = np.corrcoef(X.T)  # (n_genes, n_genes)

print(f"  Correlation matrix shape: {gene_corr.shape}")

# For each gene, find top correlated genes (as features)
n_top_genes = 50  # Use top 50 correlated genes as features
gene_features = []

for i in range(n_genes):
    # Get correlations for this gene
    corr_with_gene = gene_corr[i]

    # Get indices of top correlated genes (excluding self)
    top_indices = np.argsort(np.abs(corr_with_gene))[-(n_top_genes+1):-1]

    # Store: for gene i, these are the most correlated gene indices
    gene_features.append(top_indices)

gene_features = np.array(gene_features)
print(f"  Gene features shape: {gene_features.shape}")

# ============================================
# 4. TRAIN XGBOOST MODELS (One per Gene)
# ============================================
print("\n[4] Training XGBoost models...")

# Use highly correlated genes as features to predict each gene
predictions = np.zeros((len(sample_sub), n_genes))

# Cross-validation on training data
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

# Train one model per gene
for gene_idx in range(n_genes):
    gene_name = gene_cols[gene_idx]

    # Get target gene's delta values
    y_gene = X[:, gene_idx]

    # Get features: deltas of top correlated genes
    feature_indices = gene_features[gene_idx]
    X_gene = X[:, feature_indices]

    # CV for this gene
    fold_scores = []
    fold_preds = []

    for train_idx, val_idx in kf.split(X_gene):
        X_train, X_val = X_gene[train_idx], X_gene[val_idx]
        y_train, y_val = y_gene[train_idx], y_gene[val_idx]

        # XGBoost model
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        fold_preds.append(pred)
        fold_scores.append(mean_absolute_error(y_val, pred))

    cv_scores.extend(fold_scores)

    # Train on full data and predict for submission
    model_final = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model_final.fit(X_gene, y_gene)

    # For submission: use mean delta as base prediction
    # (we don't have expression data for validation perts)
    gene_mean = y_gene.mean()
    predictions[:, gene_idx] = gene_mean

    if (gene_idx + 1) % 500 == 0:
        print(f"  {gene_idx + 1}/{n_genes} genes done...")

print(f"\n  CV MAE: {np.mean(cv_scores):.4f}")

# ============================================
# 5. CREATE SUBMISSION
# ============================================
print("\n[5] Creating submission...")

submission = sample_sub.copy()
submission[gene_cols] = predictions

output_file = 'submission_xgboost_baseline.csv'
submission.to_csv(output_file, index=False)

print(f"  Saved: {output_file}")
print(f"  Shape: {submission.shape}")

# ============================================
# 6. ENSEMBLE WITH SIMPLE BASELINE
# ============================================
print("\n[6] Creating ensemble...")

# Simple mean delta baseline
mean_delta = X.mean(axis=0)

# Ensemble: 50% XGBoost (which is mean here) + 50% simple mean
# Actually for now, XGBoost predicts mean since we don't have validation features
ensemble_pred = 0.5 * mean_delta + 0.5 * mean_delta  # Same for now

submission_ensemble = sample_sub.copy()
submission_ensemble[gene_cols] = mean_delta

output_ensemble = 'submission_ensemble_mean.csv'
submission_ensemble.to_csv(output_ensemble, index=False)
print(f"  Saved: {output_ensemble}")

print("\n" + "=" * 60)
print("DONE! Upload submission_ensemble_mean.csv to Kaggle")
print("=" * 60)
