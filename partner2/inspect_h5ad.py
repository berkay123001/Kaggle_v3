import scanpy as sc
import os

DATA_DIR = os.path.abspath(os.path.join(os.getcwd(), '../Datasets'))
h5ad_path = os.path.join(DATA_DIR, 'echoes-of-silenced-genes/training_cells.h5ad')

print(f"Loading {h5ad_path}...")
try:
    adata = sc.read_h5ad(h5ad_path, backed='r')
    print(f"Shape: {adata.shape}")
    print("\nObs (First 5 rows):")
    print(adata.obs.head())
    print("\nVar (First 5 rows):")
    print(adata.var.head())
    print("\nX (First row, first 10 cols):")
    # Need to load a slice to memory
    print(adata.X[0, :10])
except Exception as e:
    print(f"Error: {e}")
