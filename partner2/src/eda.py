"""
EDA Module for Echoes of Silenced Genes Competition
Exploring single-cell RNA-seq data and perturbation responses
"""

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

class CompetitionEDA:
    """Exploratory Data Analysis for the competition"""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.adata = None
        self.train_df = None
        self.train_means = None
        self.val_perts = None
        self.sample_sub = None

    def load_data(self):
        """Load all data files"""
        print("Loading data files...")

        # Load single-cell data
        h5ad_path = self.data_dir / "echoes-of-silenced-genes" / "training_cells.h5ad"
        print(f"  Loading h5ad: {h5ad_path}")
        self.adata = sc.read_h5ad(h5ad_path)
        print(f"  AnnData shape: {self.adata.shape}")

        # Load ground truth table
        gt_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_ground_truth_table.csv"
        self.train_df = pd.read_csv(gt_path)
        print(f"  Ground truth shape: {self.train_df.shape}")

        # Load training means
        means_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_means.csv"
        self.train_means = pd.read_csv(means_path)
        print(f"  Train means shape: {self.train_means.shape}")

        # Load validation pert IDs
        val_path = self.data_dir / "echoes-of-silenced-genes" / "pert_ids_val.csv"
        self.val_perts = pd.read_csv(val_path)
        print(f"  Validation perts: {len(self.val_perts)}")

        # Load sample submission
        sub_path = self.data_dir / "echoes-of-silenced-genes" / "sample_submission.csv"
        self.sample_sub = pd.read_csv(sub_path)
        print(f"  Sample submission shape: {self.sample_sub.shape}")

        print("\n✓ All data loaded successfully!\n")
        return self

    def analyze_anndata(self):
        """Analyze the single-cell AnnData object"""
        print("=" * 60)
        print("ANNADATA STRUCTURE ANALYSIS")
        print("=" * 60)

        print(f"\nShape: {self.adata.shape} (cells x genes)")
        print(f"Layers: {list(self.adata.layers.keys()) if self.adata.layers else 'None'}")
        print(f"Obs columns: {list(self.adata.obs.columns)}")
        print(f"Var columns: {list(self.adata.var.columns)}")

        # Check obs (cell metadata)
        if 'perturbation' in self.adata.obs.columns:
            pert_counts = self.adata.obs['perturbation'].value_counts()
            print(f"\nUnique perturbations: {len(pert_counts)}")
            print(f"Cells per perturbation (min/max): {pert_counts.min()} / {pert_counts.max()}")

        # Gene names
        if 'gene_name' in self.adata.var.columns:
            print(f"\nGene names available: Yes")
            print(f"Sample gene names: {self.adata.var['gene_name'].head(10).tolist()}")

        print()

    def analyze_ground_truth(self):
        """Analyze the ground truth table"""
        print("=" * 60)
        print("GROUND TRUTH ANALYSIS")
        print("=" * 60)

        print(f"\nShape: {self.train_df.shape}")
        print(f"Columns: {list(self.train_df.columns[:5])}... ({len(self.train_df.columns)} total)")

        # Perturbation info
        pert_col = 'pert_id' if 'pert_id' in self.train_df.columns else self.train_df.columns[0]
        n_perts = self.train_df[pert_col].nunique()
        print(f"\nUnique perturbations: {n_perts}")

        # Value statistics
        data_cols = [c for c in self.train_df.columns if c != pert_col]
        values = self.train_df[data_cols].values.flatten()

        print(f"\nValue Statistics:")
        print(f"  Mean: {np.nanmean(values):.4f}")
        print(f"  Std: {np.nanstd(values):.4f}")
        print(f"  Min: {np.nanmin(values):.4f}")
        print(f"  Max: {np.nanmax(values):.4f}")
        print(f"  Zeros: {np.sum(values == 0) / len(values) * 100:.2f}%")

        print()

    def analyze_train_means(self):
        """Analyze the training means"""
        print("=" * 60)
        print("TRAINING MEANS ANALYSIS")
        print("=" * 60)

        print(f"\nShape: {self.train_means.shape}")

        # Find perturbation column
        pert_col = 'pert_id' if 'pert_id' in self.train_means.columns else self.train_means.columns[0]
        print(f"Perturbation column: {pert_col}")
        print(f"Perturbations in means: {self.train_means[pert_col].nunique()}")

        # Compare with ground truth
        gt_perts = set(self.train_df['pert_id'].unique())
        means_perts = set(self.train_means[pert_col].unique())

        print(f"\nPerturbations in GT but not in means: {len(gt_perts - means_perts)}")
        print(f"Perturbations in means but not in GT: {len(means_perts - gt_perts)}")

        print()

    def check_gene_overlap(self):
        """Check gene overlap between datasets"""
        print("=" * 60)
        print("GENE OVERLAP ANALYSIS")
        print("=" * 60)

        # Genes in each dataset
        gt_cols = set(self.train_df.columns) - {'pert_id'}
        sub_cols = set(self.sample_sub.columns) - {'pert_id'}

        print(f"\nGenes in ground truth: {len(gt_cols)}")
        print(f"Genes in sample submission: {len(sub_cols)}")
        print(f"Overlap: {len(gt_cols & sub_cols)}")

        # Check AnnData
        if self.adata is not None:
            if 'gene_name' in self.adata.var.columns:
                adata_genes = set(self.adata.var['gene_name'])
            else:
                adata_genes = set(self.adata.var_names)

            print(f"\nGenes in AnnData: {len(adata_genes)}")
            print(f"Overlap with GT: {len(adata_genes & gt_cols)}")

        print()

    def summarize(self):
        """Print a summary of the dataset"""
        print("=" * 60)
        print("DATASET SUMMARY")
        print("=" * 60)
        print(f"""
Training Data:
  - Perturbations: {self.train_df['pert_id'].nunique()}
  - Genes: {len(self.train_df.columns) - 1}
  - Shape: {self.train_df.shape}

Validation Data:
  - Perturbations to predict: {len(self.val_perts)}
  - Genes to predict: {len(self.sample_sub.columns) - 1}
  - Shape: {self.sample_sub.shape}

Single-Cell Data:
  - Cells: {self.adata.shape[0]}
  - Genes: {self.adata.shape[1]}

Task: Predict delta expression (log2 scale) for {len(self.val_perts)} perturbations
      across {len(self.sample_sub.columns) - 1} genes.
""")
        print("=" * 60)


def main():
    """Run EDA"""
    data_dir = "/home/berkayhsrt/kaggle_v3/Datasets"

    eda = CompetitionEDA(data_dir)
    eda.load_data()
    eda.analyze_anndata()
    eda.analyze_ground_truth()
    eda.analyze_train_means()
    eda.check_gene_overlap()
    eda.summarize()


if __name__ == "__main__":
    main()
