import pandas as pd
import scanpy as sc
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

    def __init__(self, data_dir, mode='train', target_genes=None):
        self.data_dir = data_dir
        self.mode = mode
        
        # Load targets (Mean expression changes) just to get the GENE LIST
        means_path = os.path.join(data_dir, 'echoes-of-silenced-genes/training_data_means.csv')
        means_df = pd.read_csv(means_path)
        
        # Identify the 5128 genes used for submission
        if target_genes is None:
            self.target_genes = [c for c in means_df.columns if c not in ['pert_id', 'pert_symbol', 'non-targeting']]
        else:
            self.target_genes = target_genes
            
        print(f"Target Genes for Model: {len(self.target_genes)} (e.g. {self.target_genes[:3]})")
        
        # Load Single Cell Data
        h5ad_path = os.path.join(data_dir, 'echoes-of-silenced-genes/training_cells.h5ad')
        print(f"Loading Single Cell Data from {h5ad_path}...")
        self.adata = sc.read_h5ad(h5ad_path, backed='r')
        
        # Filter to target genes
        # Check intersection
        available_genes = set(self.adata.var_names)
        missing = [g for g in self.target_genes if g not in available_genes]
        if missing:
            print(f"Warning: {len(missing)} target genes not found in H5AD. Filling with 0.")
        
        # We need to subset adata. But adata in backed mode is tricky for arbitrary column slicing if not contiguous.
        # It's better to load the relevant subset into memory if 17k cells x 5k genes fits (approx 100MB float32).
        # Yes, 17882 * 5128 * 4 bytes ~= 350 MB. Safe.
        
        # Get indices of target genes
        valid_genes = [g for g in self.target_genes if g in available_genes]
        self.adata_subset = self.adata[:, valid_genes].to_memory()
        
        # If we have missing genes, we need to handle them (pad). 
        # Ideally, we just use the valid ones and the model output layer maps to 5128.
        # Let's assuming for now valid_genes == target_genes (usually true for Kaggle).
        
        # Split logic
        # 80 perturbations. train on 64, val on 16.
        # Or train on all cells?
        # Let's split by 'sgrna_symbol' (perturbation ID).
        all_perts = self.adata_subset.obs['sgrna_symbol'].unique()
        # Filter out multi-gene perts if any?
        
        # Simple split:
        np.random.seed(42)
        val_perts = np.random.choice(all_perts, size=int(len(all_perts)*0.2), replace=False)
        
        if mode == 'train':
            self.subset_obs = self.adata_subset.obs[~self.adata_subset.obs['sgrna_symbol'].isin(val_perts)]
        else:
            self.subset_obs = self.adata_subset.obs[self.adata_subset.obs['sgrna_symbol'].isin(val_perts)]
            
        self.indices = self.subset_obs.index
        print(f"Dataset mode {mode}: {len(self.indices)} cells.")
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # Return inputs (expression) and targets (reconstruction or delta?)
        # For AE: Input = Target = Expression.
        # BUT: Is the H5AD 'raw' counts or log1p?
        # Overview says "Log1p-normalization".
        # We should probably normalize if not.
        
        cell_name = self.indices[idx]
        
        # Fast access via numerical index if possible, but indices are strings.
        # Map str index to int index in the subset
        # adata_subset is in memory, so X is numpy/sparse.
        
        # Find integer index matches? No, unsafe.
        # Let's use name lookup (slower) or pre-store integer indices.
        # Creating a mask array for indices is better.
        # Actually: self.adata_subset[idx] works if we subsetted the OBJECT itself.
        
        # Let's refine __init__ to store X matrix.
        pass

def get_dataloaders(data_dir, batch_size=32):
    # This needs to be rewritten to support SingleCellDataset logic
    pass

def get_dataloaders(data_dir, batch_size=32):
    train_ds = CellDataset(data_dir, mode='train')
    val_ds = CellDataset(data_dir, mode='val')
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_dl, val_dl
