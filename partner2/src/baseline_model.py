"""
Baseline Model using XGBoost/LightGBM for Echoes of Silenced Genes

Strategy:
1. Use training means as features for each perturbation
2. Train XGBoost to predict gene expression changes
3. For validation perts, use similar features if available
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class BaselineModel:
    """
    Baseline model using simple averaging and similarity-based approaches.

    Since we don't have features for validation perturbations,
    we use several strategies:
    1. Global baseline (mean of all training perts)
    2. Gene-wise mean (use training gene means)
    3. Similarity-based (find similar training perts)
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.train_means = None
        self.train_gt = None
        self.val_perts = None
        self.gene_list = None
        self.global_baseline = None
        self.train_pert_col = None  # Will be detected (likely 'pert_symbol')
        self.sub_pert_col = 'pert_id'  # sample_submission uses 'pert_id'

    def load_data(self):
        """Load training data"""
        print("Loading data...")

        # Load training means
        means_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_means.csv"
        self.train_means = pd.read_csv(means_path)

        # Detect perturbation column name in train_means
        for col in ['pert_id', 'pert_symbol', 'pert']:
            if col in self.train_means.columns:
                self.train_pert_col = col
                break
        print(f"  Detected perturbation column in train_means: '{self.train_pert_col}'")

        # Load ground truth (for validation)
        gt_path = self.data_dir / "echoes-of-silenced-genes" / "training_data_ground_truth_table.csv"
        self.train_gt = pd.read_csv(gt_path)

        # Load validation pert IDs
        val_path = self.data_dir / "echoes-of-silenced-genes" / "pert_ids_val.csv"
        self.val_perts = pd.read_csv(val_path)

        # Load sample submission for format
        sub_path = self.data_dir / "echoes-of-silenced-genes" / "sample_submission.csv"
        self.sample_sub = pd.read_csv(sub_path)

        # Get gene list (from sample_submission)
        self.gene_list = [c for c in self.sample_sub.columns if c != 'pert_id']

        # Compute global baseline (using train_means, exclude pert column)
        self.global_baseline = self.train_means[self.gene_list].mean(axis=0).values

        print(f"  Training perturbations: {len(self.train_means)}")
        print(f"  Validation perturbations: {len(self.val_perts)}")
        print(f"  Genes: {len(self.gene_list)}")
        print(f"  Global baseline shape: {self.global_baseline.shape}")

        return self

    def compute_gene_statistics(self) -> dict:
        """Compute gene-wise statistics from training data"""
        stats = {
            'mean': self.train_means[self.gene_list].mean(axis=0).values,
            'median': self.train_means[self.gene_list].median(axis=0).values,
            'std': self.train_means[self.gene_list].std(axis=0).values,
            'q25': self.train_means[self.gene_list].quantile(0.25).values,
            'q75': self.train_means[self.gene_list].quantile(0.75).values,
        }
        return stats

    def find_similar_perts(
        self,
        pert_name: str,
        top_k: int = 5,
        use_gene_level: bool = True
    ) -> np.ndarray:
        """
        Find similar perturbations from training data.

        Since we don't have features for val perts, we use
        gene name similarity if the perturbation targets a specific gene.

        Args:
            pert_name: Name of the perturbation (e.g., "TP53")
            top_k: Number of similar perts to return
            use_gene_level: Whether to use gene-level matching

        Returns:
            Similar perturbation indices
        """
        # If pert_name is a gene symbol, look for it in training data
        # Check if any training perturbation matches or is similar

        # Simple approach: check if pert_name appears in training perts
        matching = []
        for i, train_pert in enumerate(self.train_means[self.train_pert_col].values):
            if pert_name.lower() in str(train_pert).lower():
                matching.append(i)

        if len(matching) > 0:
            return matching[:top_k]

        # If no match, return random training perts
        # (In real scenario, you'd use more sophisticated similarity)
        return np.random.choice(len(self.train_means), size=min(top_k, len(self.train_means)), replace=False)

    def predict_global_baseline(self) -> pd.DataFrame:
        """
        Predict using global baseline (mean of all training perts).

        This is the simplest baseline - same prediction for all val perts.
        """
        submission = self.sample_sub.copy()
        submission[self.gene_list] = self.global_baseline
        return submission

    def predict_gene_statistics(self, stat: str = 'median') -> pd.DataFrame:
        """
        Predict using gene-wise statistics.

        Args:
            stat: 'mean', 'median', 'std', 'q25', 'q75'
        """
        stats = self.compute_gene_statistics()
        submission = self.sample_sub.copy()
        submission[self.gene_list] = stats[stat]
        return submission

    def predict_ensemble(self) -> pd.DataFrame:
        """
        Create an ensemble prediction using multiple strategies.

        Combines:
        1. Global baseline
        2. Gene-wise median
        3. Weighted average based on gene variance
        """
        submission = self.sample_sub.copy()

        # Get different predictions
        global_pred = self.global_baseline
        median_pred = self.compute_gene_statistics()['median']

        # Weight genes by inverse variance (stable genes get more weight)
        gene_std = self.compute_gene_statistics()['std']
        weights = 1 / (gene_std + 0.01)
        weights = weights / weights.sum()

        # Ensemble prediction
        # For each gene, blend global baseline and median
        final_pred = 0.6 * global_pred + 0.4 * median_pred

        # Apply variance-based adjustment
        # Low variance genes -> trust the mean more
        # High variance genes -> more conservative prediction
        adjustment_factor = 1 - 0.1 * (gene_std / (gene_std.max() + 0.01))
        final_pred = final_pred * adjustment_factor

        submission[self.gene_list] = final_pred

        return submission

    def predict_zero_inflated(self) -> pd.DataFrame:
        """
        Create a prediction that accounts for sparsity.

        Many genes have zero or near-zero delta expression.
        """
        submission = self.sample_sub.copy()

        # Start with global baseline
        pred = self.global_baseline.copy()

        # Get gene statistics
        stats = self.compute_gene_statistics()

        # Zero threshold: genes with low mean and high variance
        zero_candidates = (np.abs(stats['mean']) < 0.05) & (stats['std'] < 0.1)

        # Set these to zero
        pred[zero_candidates] = 0

        # For other genes, shrink towards zero slightly
        pred[~zero_candidates] *= 0.95

        submission[self.gene_list] = pred

        return submission

    def cross_validate_simulation(self) -> dict:
        """
        Simulate cross-validation using training data.

        Split training perts into train/val and evaluate.
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from metrics import CompetitionMetrics

        print("\nRunning cross-validation simulation...")

        n_train_perts = len(self.train_means)
        n_val_perts = min(20, n_train_perts // 4)  # Use 20 perts for validation

        # Random split
        np.random.seed(42)
        val_indices = np.random.choice(n_train_perts, size=n_val_perts, replace=False)
        train_indices = np.setdiff1d(np.arange(n_train_perts), val_indices)

        # Split data
        train_data = self.train_means.iloc[train_indices].reset_index(drop=True)
        val_data = self.train_means.iloc[val_indices].reset_index(drop=True)

        # Create predictions for val data using global baseline from train
        baseline_pred = train_data[self.gene_list].mean(axis=0).values

        # Create prediction dataframe - each row gets the same baseline prediction
        pred_data = {self.train_pert_col: val_data[self.train_pert_col].values}
        for i, g in enumerate(self.gene_list):
            pred_data[g] = [baseline_pred[i]] * len(val_data)

        val_pred = pd.DataFrame(pred_data)

        # Compute metrics
        metrics = CompetitionMetrics()
        wmae, wcos, score = metrics.compute_score(
            val_data, val_pred, train_data, pert_id_col=self.train_pert_col
        )

        results = {
            'wmae_ratio': wmae,
            'wcos': wcos,
            'score': score,
            'n_train': len(train_indices),
            'n_val': len(val_indices)
        }

        print(f"  CV Results:")
        print(f"    WMAE Ratio: {wmae:.4f}")
        print(f"    Wcos: {wcos:.4f}")
        print(f"    Score: {score:.4f}")

        return results


def main():
    """Run baseline model"""
    data_dir = "/home/berkayhsrt/kaggle_v3/Datasets"

    model = BaselineModel(data_dir)
    model.load_data()

    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)

    # Generate different predictions
    print("\n1. Global Baseline...")
    sub_global = model.predict_global_baseline()

    print("2. Gene Median...")
    sub_median = model.predict_gene_statistics('median')

    print("3. Ensemble...")
    sub_ensemble = model.predict_ensemble()

    print("4. Zero-Inflated...")
    sub_zero = model.predict_zero_inflated()

    # Run CV simulation
    cv_results = model.cross_validate_simulation()

    # Save submissions
    output_dir = Path("/home/berkayhsrt/kaggle_v3/submissions")
    output_dir.mkdir(exist_ok=True)

    sub_global.to_csv(output_dir / "submission_global_baseline.csv", index=False)
    sub_median.to_csv(output_dir / "submission_gene_median.csv", index=False)
    sub_ensemble.to_csv(output_dir / "submission_ensemble.csv", index=False)
    sub_zero.to_csv(output_dir / "submission_zero_inflated.csv", index=False)

    print(f"\n✓ Submissions saved to {output_dir}")


if __name__ == "__main__":
    main()
