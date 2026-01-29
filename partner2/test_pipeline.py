import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

try:
    import torch
    print("Torch imported successfully.")
except ImportError:
    print("Torch import failed.")
    sys.exit(1)

from data_loader import CellDataset, get_dataloaders
from metric import KaggleMetric

DATA_DIR = os.getcwd() + '/Datasets'

def test_pipeline():
    print("Initializing Metric...")
    metric = KaggleMetric(DATA_DIR)
    print("Metric initialized.")
    
    print("Initializing DataLoader...")
    try:
        train_dl, val_dl = get_dataloaders(DATA_DIR, batch_size=4)
        print("DataLoader initialized.")
    except Exception as e:
        print(f"DataLoader failed: {e}")
        return

    print("Fetching one batch...")
    try:
        batch = next(iter(train_dl))
        pert_ids = batch['pert_id']
        print(f"Batch Pert IDs: {pert_ids}")
    except Exception as e:
        print(f"Fetching batch failed: {e}")
        return

    print("Generating dummy predictions...")
    # Create a dummy prediction DF aligned with metric requirements
    # Metric aligns by 'pert_id'
    gene_cols = metric.gene_cols
    
    # Random predictions
    preds = np.random.randn(len(pert_ids), len(gene_cols))
    pred_df = pd.DataFrame(preds, columns=[f'{g}_pred' for g in gene_cols])
    pred_df['pert_id'] = pert_ids
    
    print("Calculating Score...")
    try:
        score_dict = metric.calculate_score(pred_df)
        print("Score calculated successfully:")
        print(score_dict)
    except Exception as e:
        print(f"Score calculation failed: {e}")
        # Print stack trace in real scenario
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
