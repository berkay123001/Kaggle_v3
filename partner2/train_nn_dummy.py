import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, '../Datasets'))
sys.path.append(os.path.join(BASE_DIR, 'src'))

from models.autoencoder import Autoencoder

def train():
    # 1. Load Data (Means)
    means_path = os.path.join(DATA_DIR, 'echoes-of-silenced-genes/training_data_means.csv')
    means_df = pd.read_csv(means_path)
    
    # Extract deltas (Target)
    # Assume we want to predict these deltas from Perturbation IDs
    # Inputs: One-Hot (or just ID indices)
    # Targets: Gene Expressions (Deltas)
    
    # Filter non-targeting
    non_targeting = means_df[means_df['pert_symbol'] == 'non-targeting']
    if not non_targeting.empty:
        baseline = non_targeting.iloc[0, 2:].values.astype(float) # Skip pert_id, pert_symbol
    else:
        baseline = 0
        
    train_df = means_df[means_df['pert_symbol'] != 'non-targeting']
    targets = train_df.iloc[:, 2:].values.astype(float) 
    # Subtract baseline if means_df is raw expression
    targets = targets - baseline
    
    # Inputs: Indices 0..79
    inputs = np.arange(len(train_df))
    
    # Tensor conversion
    X = torch.tensor(inputs, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.float32)
    
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # 2. Model
    # Embedding (80 -> 128) -> Decoder (128 -> 5128)
    class PerturbationNN(nn.Module):
        def __init__(self, num_perts, output_dim):
            super().__init__()
            self.embedding = nn.Embedding(num_perts, 128)
            self.net = nn.Sequential(
                nn.Linear(128, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 1024),
                nn.ReLU(),
                nn.Linear(1024, output_dim)
            )
            
        def forward(self, x):
            emb = self.embedding(x)
            return self.net(emb)
            
    model = PerturbationNN(len(train_df), targets.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss() # Simple MSE for now
    
    # 3. Train
    print("Training NN...")
    for epoch in range(100):
        total_loss = 0
        for bx, by in dataloader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
            
    print("Training complete.")
    # In a real scenario, we can't use this model to predict UNSEEN perturbations
    # because it learns a fixed embedding for known IDs.
    # To generalize, we need Perturbation Features (e.g. text embedding of gene symbol?)
    # or Transfer Learning from H5AD.
    # For now, this just overfits the training set (Self-Consistency).
    
if __name__ == "__main__":
    train()
