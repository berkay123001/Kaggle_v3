#!/usr/bin/env python
"""
Colab Script 1: Single-Cell Feature Extraction
Target Score: ~0.7-0.8

Bu script'i Colab'da çalıştır:
1. Dosyaları Google Drive'a yükle veya doğrudan upload et
2. !pip install scanpy scikit-learn
3. !python colab_singlecell_features.py

İçerik:
- h5ad dosyasını aç
- PCA ile boyut düşür
- Gen clustering (co-expression)
- Her cluster için özel delta hesapla
"""

import pandas as pd
import numpy as np
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("Single-Cell Feature Extraction for Gene Perturbation Prediction")
print("=" * 70)

# ============================================
# CONFIGURATION
# ============================================
DATA_PATH = ''  # Colab'da dosyalar root'ta ise boş bırak
USE_GPU = True  # Colab'da GPU varsa True

if USE_GPU:
    print("\n[GPU Check]")
    try:
        import torch
        print(f"  CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU Name: {torch.cuda.get_device_name(0)}")
    except:
        print("  PyTorch not installed")

# ============================================
# 1. LOAD DATA
# ============================================
print("\n[1] Loading Data...")

# Load training means (baseline)
train_means = pd.read_csv(f'{DATA_PATH}training_data_means.csv')
sample_sub = pd.read_csv(f'{DATA_PATH}sample_submission.csv')
gt = pd.read_csv(f'{DATA_PATH}training_data_ground_truth_table.csv')

print(f"  Training means: {train_means.shape}")
print(f"  Sample submission: {sample_sub.shape}")
print(f"  Ground truth: {gt.shape}")

# Load single-cell data
print(f"\n  Loading h5ad file...")
adata = sc.read_h5ad(f'{DATA_PATH}training_cells.h5ad')
print(f"  AnnData shape: {adata.shape} (cells x genes)")
print(f"  Layers: {list(adata.layers.keys()) if adata.layers else 'None'}")
print(f"  Obs columns: {list(adata.obs.columns)}")

# ============================================
# 2. PREPROCESS SINGLE-CELL DATA
# ============================================
print("\n[2] Preprocessing Single-Cell Data...")

# Basic info
print(f"  Cells: {adata.n_obs}")
print(f"  Genes: {adata.n_vars}")

# Normalize (log1p already applied, just normalize totals)
sc.pp.normalize_total(adata, target_sum=1e4)

# Log transform (if not already)
if adata.X.max() > 50:  # Not log-transformed
    sc.pp.log1p(adata)
    print("  Applied log1p transformation")

# Find highly variable genes
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor='seurat_v3')
print(f"  Highly variable genes: {adata.var['highly_variable'].sum()}")

# ============================================
# 3. PCA FOR GENE DIMENSIONALITY REDUCTION
# ============================================
print("\n[3] Computing PCA on Genes...")

# Geneleri PC uzayına temsil et
# Normalde hücreler için PCA yapılır ama biz genler için yapacağız
# Transpose: her gen bir "sample", hücreler "features"

# Hücreleri subsample et (çok büyük olduğu için)
n_cells_sample = min(5000, adata.n_obs)
if adata.n_obs > n_cells_sample:
    sample_idx = np.random.choice(adata.n_obs, n_cells_sample, replace=False)
    X_sample = adata.X[sample_idx, :].toarray() if hasattr(adata.X, 'toarray') else adata.X[sample_idx, :]
else:
    X_sample = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X

print(f"  Sampled cells for PCA: {X_sample.shape}")

# PCA on genes (transpose)
scaler = StandardScaler(with_mean=False)
X_scaled = scaler.fit_transform(X_sample.T)  # Genes x Cells

pca = PCA(n_components=50)
gene_pcs = pca.fit_transform(X_scaled)

print(f"  Gene PCs shape: {gene_pcs.shape}")
print(f"  Explained variance (first 10): {pca.explained_variance_ratio_[:10].sum():.3f}")

# ============================================
# 4. GENE CLUSTERING (Co-Expression Patterns)
# ============================================
print("\n[4] Clustering Genes by Co-Expression...")

# Cluster genes in PC space
n_clusters = 100
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
gene_clusters = kmeans.fit_predict(gene_pcs)

print(f"  Gene clusters: {n_clusters}")
print(f"  Cluster sizes - min: {np.bincount(gene_clusters).min()}, max: {np.bincount(gene_clusters).max()}")

# Map genes to clusters
adata.var['gene_cluster'] = 'unknown'
for i in range(adata.n_vars):
    if i < len(gene_clusters):
        adata.var['gene_cluster'] = list(gene_clusters)

# ============================================
# 5. COMPUTE DELTA VALUES
# ============================================
print("\n[5] Computing Delta Expression...")

# Get non-targeting baseline
nt_baseline = train_means[train_means.iloc[:, 0] == 'non-targeting'].iloc[0, 1:].values

# Get training perturbations
train_perts = train_means[train_means.iloc[:, 0] != 'non-targeting'].copy()
pert_names = train_perts.iloc[:, 0].values

# Delta values (80 perts x all genes)
X = train_perts.iloc[:, 1:].values - nt_baseline
X = X.astype(np.float64)
X = np.nan_to_num(X, nan=0.0)

print(f"  Training delta shape: {X.shape}")

# ============================================
# 6. CLUSTER-BASED PREDICTIONS
# ============================================
print("\n[6] Creating Cluster-Based Predictions...")

# Get common genes
train_genes = train_means.columns[1:].tolist()
submission_genes = sample_sub.columns[1:].tolist()
common_genes = [g for g in train_genes if g in submission_genes]

print(f"  Common genes: {len(common_genes)}")

# Map AnnData genes to training genes
adata_gene_names = adata.var_names.tolist()
mapped_genes = [g for g in common_genes if g in adata_gene_names]

print(f"  Genes in AnnData: {len(mapped_genes)}")

# Create cluster assignments for training genes
gene_to_cluster = {}
for gene in mapped_genes:
    if gene in adata_gene_names:
        idx = adata_gene_names.index(gene)
        if idx < len(gene_clusters):
            gene_to_cluster[gene] = gene_clusters[idx]

# For genes not in AnnData, assign random cluster
for gene in common_genes:
    if gene not in gene_to_cluster:
        gene_to_cluster[gene] = np.random.randint(0, n_clusters)

# Compute cluster-wise delta profiles
cluster_delta = np.zeros((n_clusters, X.shape[1]))
for cluster_id in range(n_clusters):
    genes_in_cluster = [g for g in common_genes if gene_to_cluster.get(g) == cluster_id]
    if genes_in_cluster:
        train_indices = [train_genes.index(g) for g in genes_in_cluster]
        cluster_delta[cluster_id, train_indices] = X[:, train_indices].mean(axis=0)

# ============================================
# 7. CREATE PREDICTIONS
# ============================================
print("\n[7] Generating Predictions...")

# Strategy 1: Cluster mean
predictions_cluster = np.zeros(len(submission_genes))
for i, gene in enumerate(submission_genes):
    if gene in gene_to_cluster:
        cluster_id = gene_to_cluster[gene]
        if gene in train_genes:
            train_idx = train_genes.index(gene)
            predictions_cluster[i] = cluster_delta[cluster_id, train_idx]

# Strategy 2: Global mean (fallback)
predictions_global = X.mean(axis=0)  # Shape: (n_train_genes,)

# Map to submission genes
predictions_global_full = np.zeros(len(submission_genes))
for i, gene in enumerate(submission_genes):
    if gene in train_genes:
        train_idx = train_genes.index(gene)
        predictions_global_full[i] = predictions_global[train_idx]

# Strategy 3: Ensemble (70% cluster, 30% global)
predictions_ensemble = 0.7 * predictions_cluster + 0.3 * predictions_global_full

# ============================================
# 8. VALIDATE ON GROUND TRUTH
# ============================================
print("\n[8] Validating on Ground Truth...")

# Gene columns in GT
gene_cols = [c for c in gt.columns if not c.startswith('w_') and c != 'pert_id' and c != 'baseline_wmae']
weight_cols = [f'w_{g}' for g in gene_cols]

y_true = gt[gene_cols].values
weights = gt[weight_cols].values
baseline_wmae = gt['baseline_wmae'].values

# Map predictions to GT gene order
pred_gt_order = np.zeros_like(y_true)
for i, gene in enumerate(gene_cols):
    if gene in submission_genes:
        sub_idx = submission_genes.index(gene)
        pred_gt_order[:, i] = predictions_ensemble[sub_idx]

# Calculate WMAE
wmae_scores = []
for i in range(len(y_true)):
    abs_diff = np.abs(y_true[i] - pred_gt_order[i])
    wmae = np.sum(weights[i] * abs_diff) / np.sum(weights[i])
    wmae_scores.append(wmae)
wmae_scores = np.array(wmae_scores)

wmae_ratio = wmae_scores.mean() / baseline_wmae.mean()

print(f"  Our WMAE: {wmae_scores.mean():.5f}")
print(f"  Baseline WMAE: {baseline_wmae.mean():.5f}")
print(f"  WMAE Ratio: {wmae_ratio:.5f}")

# Weighted Cosine
def smoothstep(x):
    return 3 * x**2 - 2 * x**3

abs_true = np.abs(y_true.flatten())
max_val = np.max(abs_true)
if max_val > 0:
    normalized = abs_true / max_val
    gate_weights = smoothstep(np.clip((normalized - 0.2) / (2.0 - 0.2), 0, 1))
    weights_sq = gate_weights ** 2

    numerator = np.sum(weights_sq * y_true.flatten() * pred_gt_order.flatten())
    denom1 = np.sqrt(np.sum(weights_sq * y_true.flatten()**2))
    denom2 = np.sqrt(np.sum(weights_sq * pred_gt_order.flatten()**2))
    wcos = numerator / (denom1 * denom2) if (denom1 * denom2) > 0 else 0
else:
    wcos = 0

print(f"  Weighted Cosine: {wcos:.5f}")

# Estimated score
estimated_score = wmae_ratio * wcos
print(f"\n  Estimated Score: {estimated_score:.5f}")

# ============================================
# 9. SAVE SUBMISSIONS
# ============================================
print("\n[9] Saving Submissions...")

submission_cluster = sample_sub.copy()
submission_cluster[submission_genes] = predictions_cluster
submission_cluster.to_csv('submission_cluster.csv', index=False)
print("  Saved: submission_cluster.csv")

submission_global = sample_sub.copy()
submission_global[submission_genes] = predictions_global_full
submission_global.to_csv('submission_global.csv', index=False)
print("  Saved: submission_global.csv")

submission_final = sample_sub.copy()
submission_final[submission_genes] = predictions_ensemble
submission_final.to_csv('submission_singlecell_ensemble.csv', index=False)
print("  Saved: submission_singlecell_ensemble.csv")

print("\n" + "=" * 70)
print("DONE!")
print("=" * 70)
print(f"\nRecommendation: Upload 'submission_singlecell_ensemble.csv' to Kaggle")
print(f"Expected Score: ~{estimated_score:.3f}")
print("=" * 70)
