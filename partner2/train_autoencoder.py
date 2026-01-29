import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import scanpy as sc
import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # partner2
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, '../Datasets'))
sys.path.append(os.path.join(BASE_DIR, 'src')) # This adds partner2/src to path? No.
# If src is in partner2, then sys.path.append(BASE_DIR) is enough if we import src.models...
# But structure is partner2/src/models.
# If I append BASE_DIR (partner2), I can do `from src.models import ...`
sys.path.append(BASE_DIR)

from src.models.autoencoder import Autoencoder

class SingleCellDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        self.data_dir = data_dir
        
        # 1. Get Target Genes from Means file
        means_path = os.path.join(data_dir, 'echoes-of-silenced-genes/training_data_means.csv')
        means_df = pd.read_csv(means_path)
        self.target_genes = [c for c in means_df.columns if c not in ['pert_id', 'pert_symbol', 'non-targeting']]
        
        # 2. Load Single Cell Grid
        h5ad_path = os.path.join(data_dir, 'echoes-of-silenced-genes/training_cells.h5ad')
        print(f"Loading {h5ad_path}...")
        # Load fully into memory (it's ~350MB filtered)
        adata_full = sc.read_h5ad(h5ad_path)
        
        # 3. Filter Genes
        valid_genes = [g for g in self.target_genes if g in adata_full.var_names]
        self.adata = adata_full[:, valid_genes].copy()
        
        # 4. Extract Matrix
        if isinstance(self.adata.X, np.ndarray):
            self.X = self.adata.X
        else:
            self.X = self.adata.X.toarray()
            
        print(f"Dataset Loaded. Matrix Shape: {self.X.shape}")
        
    def __len__(self):
        return self.X.shape[0]
        
    def __getitem__(self, idx):
        # Input: Gene Expression
        # Target: Gene Expression (Reconstruction)
        vals = self.X[idx].astype(np.float32)
        return torch.tensor(vals), torch.tensor(vals)

def train_ae():
    batch_size = 256
    epochs = 5
    lr = 1e-3
    
    # Init Data
    ds = SingleCellDataset(DATA_DIR)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    
    # Init Model
    input_dim = ds.X.shape[1]
    model = Autoencoder(input_dim=input_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    print(f"Starting Training for {epochs} epochs...")
    model.train()
    
    for epoch in range(epochs):
        pool_loss = 0
        count = 0
        for x, y in dl:
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, y)
            loss.backward()
            optimizer.step()
            pool_loss += loss.item()
            count += 1
            
        avg_loss = pool_loss / count
        print(f"Epoch {epoch+1}/{epochs} - MSELOSS: {avg_loss:.6f}")
        
    # Save Model
    save_path = os.path.join(BASE_DIR, 'models/autoencoder.pth')
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_ae()
