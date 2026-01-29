import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, '../Datasets'))
sys.path.append(BASE_DIR)

from src.models.autoencoder import Autoencoder

class LatentRegressor(nn.Module):
    def __init__(self, num_perts, latent_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(num_perts, 128)
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, latent_dim)
        )
        
    def forward(self, x):
        emb = self.embedding(x)
        return self.net(emb)

def train_and_predict():
    # 1. Load Data
    means_path = os.path.join(DATA_DIR, 'echoes-of-silenced-genes/training_data_means.csv')
    means_df = pd.read_csv(means_path)
    
    # Exclude non-targeting from training target? 
    # Or keep it to learn "zero effect"?
    # Let's train on ALL training means to map ID -> Expression state.
    
    # Input Genes need to match AE training (5128)
    gene_cols = [c for c in means_df.columns if c not in ['pert_id', 'pert_symbol', 'non-targeting']]
    X_means = means_df[gene_cols].values.astype(np.float32)
    pert_ids = means_df['pert_symbol'].tolist()
    
    # 2. Load AE and Encode Targets
    input_dim = X_means.shape[1]
    ae = Autoencoder(input_dim=input_dim)
    ae_path = os.path.join(BASE_DIR, 'partner2/models/autoencoder.pth')
    
    if not os.path.exists(ae_path):
        print(f"AE model not found at {ae_path}. Please run train_autoencoder.py first.")
        return
        
    ae.load_state_dict(torch.load(ae_path))
    ae.eval()
    
    # Get Latent Representations of the Means
    with torch.no_grad():
        X_tensor = torch.tensor(X_means)
        latents = ae.get_latent(X_tensor).numpy()
        
    print(f"Latents Shape: {latents.shape}")
    
    # 3. Train Regressor (Pert ID -> Latent)
    # Map pert_ids to integer indices
    # We need to include Test IDs in the map!
    sub_path = os.path.join(DATA_DIR, 'echoes-of-silenced-genes/sample_submission.csv')
    sample_sub = pd.read_csv(sub_path)
    test_pert_ids = sample_sub['pert_id'].tolist()
    
    all_perts = list(set(pert_ids + test_pert_ids))
    pert_to_idx = {p: i for i, p in enumerate(all_perts)}
    
    train_indices = [pert_to_idx[p] for p in pert_ids]
    X_train = torch.tensor(train_indices, dtype=torch.long)
    y_train = torch.tensor(latents, dtype=torch.float32)
    
    model = LatentRegressor(len(all_perts), latent_dim=128)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    print("Training Latent Regressor...")
    for epoch in range(500):
        optimizer.zero_grad()
        pred_latents = model(X_train)
        loss = criterion(pred_latents, y_train)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.5f}")
            
    # 4. Predict for Test
    test_indices = [pert_to_idx[p] for p in test_pert_ids]
    X_test = torch.tensor(test_indices, dtype=torch.long)
    
    model.eval()
    with torch.no_grad():
        pred_test_latents = model(X_test)
        # Decode
        pred_test_expression = ae.decoder(pred_test_latents).numpy()
        
    # We need to submit DELTAS relative to non-targeting.
    # We predicted raw expression (reconstructed mean).
    # Need to subtract baseline.
    # Does AE reconstruction of 'non-targeting' match real non-targeting?
    # Let's find non-targeting in training predictions OR use the real mean row if available.
    
    # Find baseline (non-targeting) in means_df
    nt_row = means_df[means_df['pert_symbol'] == 'non-targeting']
    if not nt_row.empty:
        # Use AE reconstruction of the NT row as baseline? 
        # Yes, to be consistent with AE artifacts.
        nt_vals = nt_row[gene_cols].values.astype(np.float32)
        with torch.no_grad():
            nt_latent = ae.get_latent(torch.tensor(nt_vals))
            nt_recon = ae.decoder(nt_latent).numpy().flatten()
    else:
        # Fallback to mean of all preds? No.
        print("Warning: Non-targeting not found. Using mean of training predictions as baseline.")
        nt_recon = np.mean(ae.decoder(y_train).detach().numpy(), axis=0)
        
    # Deltas
    deltas = pred_test_expression - nt_recon
    
    # 5. Save Submission
    submission_df = pd.DataFrame(deltas, columns=gene_cols)
    submission_df.insert(0, 'pert_id', test_pert_ids)
    
    out_path = os.path.join(BASE_DIR, 'submission_ae.csv')
    submission_df.to_csv(out_path, index=False)
    print(f"Submission saved to {out_path}")

if __name__ == "__main__":
    train_and_predict()
