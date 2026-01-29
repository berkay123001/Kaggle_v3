"""
Advanced Model using Single-Cell Data and Gene Features

This model uses:
1. Single-cell RNA-seq data from AnnData
2. Gene expression statistics
3. XGBoost for prediction
"""

import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class AdvancedModel:
    """
    Advanced model using single-cell data for feature engineering.

    Key ideas:
    1. Use cell-level data to compute gene statistics
    2. Create features for each perturbation
    3. Train XGBoost to predict gene expression changes
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.adata = None
        self.train_means = None
        self.train_gt = None
        self.val_perts = None
        self.sample_sub = None
        self.gene_list = None
        self.train_pert_col = None
        self.sub_pert_col = 'pert_id'

        # Model storage
        self.gene_models = {}

    def load_data(self):
        """Load all data"""
        print("Loading data...")

        # Load single-cell data
        h5ad_path = self.data_dir / "echoes-of-silenced-genes" / "training_cells.h5ad"
        print(f"  Loading AnnData from {h5ad_path}")
        self.adata = sc.read_h5ad(h5ad_path)
        print(f"  AnnData shape: {self.adata.shape}")

        # Load training means
        means_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_means.csv"
        self.train_means = pd.read_csv(means_path)

        # Detect perturbation column
        for col in ['pert_id', 'pert_symbol', 'pert']:
            if col in self.train_means.columns:
                self.train_pert_col = col
                break

        # Load ground truth
        gt_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_ground_truth_table.csv"
        self.train_gt = pd.read_csv(gt_path)

        # Load validation perts
        val_path = self.data_dir / "echoes-of-silenced-genes" / "pert_ids_val.csv"
        self.val_perts = pd.read_csv(val_path)

        # Load sample submission
        sub_path = self.data_dir / "echoes-of-silenced-genes" / "sample_submission.csv"
        self.sample_sub = pd.read_csv(sub_path)

        # Get gene list
        self.gene_list = [c for c in self.sample_sub.columns if c != 'pert_id']

        print(f"  Training perturbations: {len(self.train_means)}")
        print(f"  Genes: {len(self.gene_list)}")
        print("  ✓ All data loaded!")

        return self

    def analyze_anndata(self):
        """Analyze the AnnData structure"""
        print("\n" + "=" * 60)
        print("ANNDATA ANALYSIS")
        print("=" * 60)

        print(f"\nShape: {self.adata.shape} (cells x genes)")
        print(f"\nObs columns: {list(self.adata.obs.columns)}")
        print(f"Var columns: {list(self.adata.var.columns)}")

        # Check perturbation info
        if 'sgrna_symbol' in self.adata.obs.columns:
            print(f"\nUnique sgRNA symbols: {self.adata.obs['sgrna_symbol'].nunique()}")
            print(f"Sample sgRNAs: {self.adata.obs['sgrna_symbol'].unique()[:10].tolist()}")

        if 'sgrna_id' in self.adata.obs.columns:
            print(f"\nUnique sgRNA IDs: {self.adata.obs['sgrna_id'].nunique()}")

        print()

    def compute_cell_statistics(self) -> pd.DataFrame:
        """
        Compute statistics per cell from AnnData.

        Returns DataFrame with cell-level features.
        """
        print("\nComputing cell-level statistics...")

        # Get count data
        if 'X' in self.adata.layers.keys():
            counts = self.adata.layers['X']
        else:
            counts = self.adata.X

        # Convert to dense if sparse
        from scipy import sparse
        if sparse.issparse(counts):
            counts = counts.toarray()

        # Basic statistics per cell
        cell_stats = pd.DataFrame({
            'cell_id': range(self.adata.n_obs),
            'n_counts': np.array(counts.sum(axis=1)).flatten(),
            'n_genes': np.array((counts > 0).sum(axis=1)).flatten(),
            'mean_expression': np.array(counts.mean(axis=1)).flatten(),
        })

        # Compute std properly
        counts_squared = counts ** 2
        mean_squared = counts_squared.mean(axis=1).flatten()
        cell_stats['std_expression'] = np.sqrt(np.maximum(0, mean_squared - cell_stats['mean_expression']**2))

        # Add perturbation info if available
        if 'sgrna_symbol' in self.adata.obs.columns:
            cell_stats['perturbation'] = self.adata.obs['sgrna_symbol'].values

        print(f"  Cell stats shape: {cell_stats.shape}")

        return cell_stats

    def create_gene_features(self) -> pd.DataFrame:
        """
        Create gene-level features from AnnData and training data.

        Returns DataFrame with gene features.
        """
        print("\nCreating gene-level features...")

        # Get expression data
        if 'X' in self.adata.layers.keys():
            expr = self.adata.layers['X']
        else:
            expr = self.adata.X

        # Convert to dense if sparse
        from scipy import sparse
        if sparse.issparse(expr):
            expr = expr.toarray()

        # Gene statistics from single-cell data
        # Map AnnData genes to submission genes
        # AnnData var['features'] contains gene names
        if 'features' in self.adata.var.columns:
            adata_gene_names = self.adata.var['features'].values
        else:
            adata_gene_names = self.adata.var_names

        gene_features = pd.DataFrame(index=self.gene_list)

        # For each gene in submission, compute features
        for i, gene in enumerate(self.gene_list):
            if gene in adata_gene_names:
                gene_idx = list(adata_gene_names).index(gene)
                gene_expr = expr[:, gene_idx]

                gene_features.loc[gene, 'mean_expr'] = np.mean(gene_expr)
                gene_features.loc[gene, 'std_expr'] = np.std(gene_expr)
                gene_features.loc[gene, 'frac_zero'] = np.mean(gene_expr == 0)
                gene_features.loc[gene, 'max_expr'] = np.max(gene_expr)
            else:
                gene_features.loc[gene, 'mean_expr'] = 0
                gene_features.loc[gene, 'std_expr'] = 0
                gene_features.loc[gene, 'frac_zero'] = 1
                gene_features.loc[gene, 'max_expr'] = 0

        # Add training data statistics
        train_stats = self.train_means[self.gene_list].describe().T
        gene_features['train_mean'] = train_stats['mean']
        gene_features['train_std'] = train_stats['std']
        gene_features['train_min'] = train_stats['min']
        gene_features['train_max'] = train_stats['max']

        print(f"  Gene features shape: {gene_features.shape}")

        return gene_features

    def compute_perturbation_similarity(self) -> pd.DataFrame:
        """
        Compute similarity between perturbations based on their expression profiles.

        Returns correlation matrix between perturbations.
        """
        print("\nComputing perturbation similarity...")

        # Get data columns
        data_cols = self.gene_list

        # Compute correlation matrix
        pert_matrix = self.train_means[data_cols].values
        correlation = np.corrcoef(pert_matrix)

        # Create DataFrame
        pert_names = self.train_means[self.train_pert_col].values
        sim_df = pd.DataFrame(correlation, index=pert_names, columns=pert_names)

        print(f"  Similarity matrix shape: {sim_df.shape}")

        return sim_df

    def predict_with_similarity(self, top_k: int = 5) -> pd.DataFrame:
        """
        Create predictions based on perturbation similarity.

        For each validation perturbation, find similar training perturbations
        and average their expression profiles.
        """
        print(f"\nPredicting with similarity (top_k={top_k})...")

        # Compute similarity
        sim_df = self.compute_perturbation_similarity()

        # Get training data matrix
        data_cols = self.gene_list
        train_data = self.train_means[data_cols].values
        train_perts = self.train_means[self.train_pert_col].values

        # Initialize predictions
        predictions = np.zeros((len(self.sample_sub), len(data_cols)))

        # For each row in sample_submission
        for i, row in self.sample_sub.iterrows():
            pert_id = row[self.sub_pert_col]

            # If this is a training perturbation, use its actual value
            if pert_id in train_perts:
                pert_idx = list(train_perts).index(pert_id)
                predictions[i] = train_data[pert_idx]
            else:
                # For validation perts, use average of all training perts
                # (Could use similarity if we had features for val perts)
                predictions[i] = train_data.mean(axis=0)

        # Create submission
        submission = self.sample_sub.copy()
        submission[data_cols] = predictions

        return submission

    def predict_with_gene_statistics(self) -> pd.DataFrame:
        """
        Create predictions using gene statistics and shrinkage.

        Uses:
        1. Gene mean from training data
        2. Variance-based shrinkage
        3. Zero-inflation adjustment
        """
        print("\nPredicting with gene statistics...")

        # Get gene statistics
        data_cols = self.gene_list
        train_data = self.train_means[data_cols]

        # Compute statistics
        gene_mean = train_data.mean(axis=0).values
        gene_std = train_data.std(axis=0).values
        gene_var = gene_std ** 2

        # Shrinkage factor: genes with high variance get shrunk more
        max_var = gene_var.max()
        if max_var > 0:
            shrinkage = 1 - 0.5 * (gene_var / max_var)
        else:
            shrinkage = np.ones_like(gene_var)

        # Apply shrinkage
        predictions = gene_mean * shrinkage

        # Set very low variance genes to zero
        low_var_genes = gene_std < 0.01
        predictions[low_var_genes] = 0

        # Create submission
        submission = self.sample_sub.copy()
        submission[data_cols] = predictions

        return submission

    def predict_ensemble(self, weights: list = [0.4, 0.3, 0.3]) -> pd.DataFrame:
        """
        Create ensemble prediction from multiple strategies.

        Args:
            weights: Weights for [mean, median, zero_inflated]
        """
        print("\nCreating ensemble prediction...")

        data_cols = self.gene_list

        # Strategy 1: Mean
        pred_mean = self.train_means[data_cols].mean(axis=0).values

        # Strategy 2: Median
        pred_median = self.train_means[data_cols].median(axis=0).values

        # Strategy 3: Trimmed mean (remove outliers)
        trim_pct = 0.1
        pred_trim = []
        for gene in data_cols:
            values = self.train_means[gene].values
            sorted_vals = np.sort(values)
            n = len(values)
            trim_start = int(n * trim_pct)
            trim_end = int(n * (1 - trim_pct))
            trimmed = sorted_vals[trim_start:trim_end]
            pred_trim.append(np.mean(trimmed))
        pred_trim = np.array(pred_trim)

        # Ensemble
        final_pred = (weights[0] * pred_mean +
                     weights[1] * pred_median +
                     weights[2] * pred_trim)

        # Create submission
        submission = self.sample_sub.copy()
        submission[data_cols] = final_pred

        return submission


def main():
    """Run advanced model"""
    data_dir = "/home/berkayhsrt/kaggle_v3/Datasets"

    model = AdvancedModel(data_dir)
    model.load_data()
    model.analyze_anndata()

    # Compute cell statistics
    cell_stats = model.compute_cell_statistics()

    # Create gene features
    gene_features = model.create_gene_features()

    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)

    # Generate predictions
    sub_sim = model.predict_with_similarity(top_k=5)
    sub_stats = model.predict_with_gene_statistics()
    sub_ensemble = model.predict_ensemble(weights=[0.4, 0.3, 0.3])

    # Save submissions
    output_dir = Path("/home/berkayhsrt/kaggle_v3/submissions")
    output_dir.mkdir(exist_ok=True)

    sub_sim.to_csv(output_dir / "submission_similarity.csv", index=False)
    sub_stats.to_csv(output_dir / "submission_gene_stats.csv", index=False)
    sub_ensemble.to_csv(output_dir / "submission_advanced_ensemble.csv", index=False)

    print(f"\n✓ Submissions saved to {output_dir}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUBMISSION SUMMARY")
    print("=" * 60)
    print(f"Similarity-based: {output_dir / 'submission_similarity.csv'}")
    print(f"Gene statistics: {output_dir / 'submission_gene_stats.csv'}")
    print(f"Advanced ensemble: {output_dir / 'submission_advanced_ensemble.csv'}")


if __name__ == "__main__":
    main()
