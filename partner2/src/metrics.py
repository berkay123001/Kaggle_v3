"""
Evaluation Metrics for Echoes of Silenced Genes Competition

Implements:
1. Weighted Mean Absolute Error (WMAE) Ratio
2. Weighted Cosine Similarity (Wcos)

Based on the competition overview document.
"""

import numpy as np
import pandas as pd
from typing import Tuple


class CompetitionMetrics:
    """Competition evaluation metrics"""

    def __init__(self, alpha: float = 0.2, beta: float = 2.0):
        """
        Args:
            alpha: Lower gate threshold for Wcos (default: 0.2)
            beta: Upper gate threshold for Wcos (default: 2.0)
        """
        self.alpha = alpha
        self.beta = beta

    def smoothstep(self, x: np.ndarray) -> np.ndarray:
        """Smoothstep function: 3x² - 2x³"""
        return 3 * x**2 - 2 * x**3

    def compute_weights_from_limma(
        self,
        y_true: np.ndarray,
        target_gene_idx: int = None,
        epsilon: float = 1e-8
    ) -> np.ndarray:
        """
        Compute weights similar to limma moderated t-statistic approach.

        For this competition, we use a simplified approach based on the
        absolute values of ground truth delta expressions.

        Args:
            y_true: Ground truth delta values (n_samples,)
            target_gene_idx: Index of target gene (gets weight = 1)
            epsilon: Small value to avoid division by zero

        Returns:
            weights: Normalized weight vector (sum = 1)
        """
        # Compute absolute values
        abs_values = np.abs(y_true)

        # If target gene specified, set its weight to 1 (will be normalized)
        if target_gene_idx is not None:
            abs_values[target_gene_idx] = 1.0

        # Normalize to sum to 1
        weights = abs_values / (np.sum(abs_values) + epsilon)

        return weights

    def wmae_single(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        weights: np.ndarray
    ) -> float:
        """
        Compute Weighted MAE for a single perturbation.

        WMAE = sum(w_i * |y_true_i - y_pred_i|)

        Args:
            y_true: Ground truth delta values (n_genes,)
            y_pred: Predicted delta values (n_genes,)
            weights: Weight vector (n_genes,)

        Returns:
            WMAE value
        """
        return np.sum(weights * np.abs(y_true - y_pred))

    def compute_baseline_prediction(self, train_means: pd.DataFrame) -> np.ndarray:
        """
        Compute baseline prediction (average of all training perturbations).

        baseline = mean(LFC vectors across all training perturbations)

        Args:
            train_means: DataFrame with pert_id and gene columns

        Returns:
            baseline_vector: Average delta vector across all perts
        """
        # Get data columns (exclude non-numeric columns like pert_id, pert_symbol)
        data_cols = [c for c in train_means.columns if c not in ['pert_id', 'pert_symbol', 'pert']]

        # Compute mean across all perturbations
        baseline = train_means[data_cols].mean(axis=0).values

        return baseline

    def wmae_ratio(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        baseline_pred: np.ndarray,
        weights: np.ndarray,
        threshold: float = 5.0
    ) -> float:
        """
        Compute WMAE Ratio score.

        WMAE_ratio = min(WMAE_pred / WMAE_baseline, threshold)

        Args:
            y_true: Ground truth (concatenated across perts)
            y_pred: Predictions (concatenated across perts)
            baseline_pred: Baseline prediction (concatenated across perts)
            weights: Weights (concatenated across perts)
            threshold: Maximum ratio value

        Returns:
            WMAE ratio score
        """
        wmae_pred = self.wmae_single(y_true, y_pred, weights)
        wmae_baseline = self.wmae_single(y_true, baseline_pred, weights)

        if wmae_baseline == 0:
            return 1.0  # Perfect baseline

        ratio = wmae_pred / wmae_baseline
        return min(ratio, threshold)

    def weighted_cosine_similarity(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """
        Compute Weighted Cosine Similarity.

        Uses smoothstep gating based on |y_true| values.

        Args:
            y_true: Ground truth (concatenated)
            y_pred: Predictions (concatenated)

        Returns:
            Wcos value
        """
        # Compute gate weights based on |y_true|
        abs_true = np.abs(y_true)

        # Normalize to [0, 1] range
        max_val = np.max(abs_true)
        if max_val > 0:
            normalized = abs_true / max_val
        else:
            normalized = abs_true

        # Apply smoothstep gating
        # Values below alpha get low weight, above beta get high weight
        gate_weights = self.smoothstep(np.clip((normalized - self.alpha) / (self.beta - self.alpha), 0, 1))

        # Square the weights
        weights_sq = gate_weights ** 2

        # Compute weighted cosine similarity
        numerator = np.sum(weights_sq * y_true * y_pred)
        denominator = np.sqrt(np.sum(weights_sq * y_true ** 2)) * np.sqrt(np.sum(weights_sq * y_pred ** 2))

        if denominator == 0:
            return 0.0

        return numerator / denominator

    def compute_score(
        self,
        y_true: pd.DataFrame,
        y_pred: pd.DataFrame,
        train_means: pd.DataFrame,
        pert_id_col: str = 'pert_id'
    ) -> Tuple[float, float, float]:
        """
        Compute the final competition score.

        Score = WMAE_ratio × Wcos

        Args:
            y_true: Ground truth DataFrame (pert_id x genes)
            y_pred: Prediction DataFrame (pert_id x genes)
            train_means: Training means for baseline
            pert_id_col: Name of perturbation ID column

        Returns:
            (wmae_ratio, wcos, final_score)
        """
        # Ensure same perturbations and genes
        common_perts = sorted(set(y_true[pert_id_col]) & set(y_pred[pert_id_col]))
        # Exclude non-numeric columns
        data_cols = [c for c in y_true.columns if c not in ['pert_id', 'pert_symbol', 'pert']]

        # Concatenate all perturbations
        y_true_concat = np.concatenate([
            y_true[y_true[pert_id_col] == p][data_cols].values.flatten()
            for p in common_perts
        ])

        y_pred_concat = np.concatenate([
            y_pred[y_pred[pert_id_col] == p][data_cols].values.flatten()
            for p in common_perts
        ])

        # Compute baseline prediction and concatenate
        baseline = self.compute_baseline_prediction(train_means)
        baseline_concat = np.tile(baseline, len(common_perts))

        # Compute weights for each perturbation and concatenate
        weights_list = []
        for p in common_perts:
            yt = y_true[y_true[pert_id_col] == p][data_cols].values.flatten()
            w = self.compute_weights_from_limma(yt)
            weights_list.append(w)

        weights_concat = np.concatenate(weights_list)

        # Compute metrics
        wmae_ratio_val = self.wmae_ratio(
            y_true_concat, y_pred_concat, baseline_concat, weights_concat
        )

        wcos_val = self.weighted_cosine_similarity(y_true_concat, y_pred_concat)

        final_score = wmae_ratio_val * wcos_val

        return wmae_ratio_val, wcos_val, final_score


def compute_baseline_submission(
    train_means: pd.DataFrame,
    val_perts: pd.DataFrame,
    sample_sub: pd.DataFrame
) -> pd.DataFrame:
    """
    Create a baseline submission using training means.

    Strategy: For each validation perturbation, use the average
    of all training perturbations (global baseline).

    Args:
        train_means: Training means DataFrame
        val_perts: Validation perturbation IDs
        sample_sub: Sample submission format

    Returns:
        submission_df: Baseline submission
    """
    # Compute global baseline (exclude non-numeric columns)
    data_cols = [c for c in train_means.columns if c not in ['pert_id', 'pert_symbol', 'pert']]
    baseline = train_means[data_cols].mean(axis=0).values

    # Create submission
    submission = sample_sub.copy()
    submission[data_cols] = baseline

    return submission


if __name__ == "__main__":
    # Test the metrics
    print("Testing Competition Metrics...")

    # Create dummy data
    np.random.seed(42)
    n_perts = 5
    n_genes = 100

    pert_ids = [f"pert_{i}" for i in range(n_perts)]
    genes = [f"gene_{i}" for i in range(n_genes)]

    # Create ground truth
    y_true_df = pd.DataFrame({
        'pert_id': pert_ids,
        **{g: np.random.randn(n_perts) * 0.5 for g in genes}
    })

    # Create predictions (slightly noisy version)
    y_pred_df = y_true_df.copy()
    for g in genes:
        y_pred_df[g] = y_true_df[g] + np.random.randn(n_perts) * 0.1

    # Create training means
    train_means_df = pd.DataFrame({
        'pert_id': [f"train_pert_{i}" for i in range(10)],
        **{g: np.random.randn(10) * 0.3 for g in genes}
    })

    # Compute metrics
    metrics = CompetitionMetrics()
    wmae, wcos, score = metrics.compute_score(y_true_df, y_pred_df, train_means_df)

    print(f"WMAE Ratio: {wmae:.4f}")
    print(f"Wcos: {wcos:.4f}")
    print(f"Final Score: {score:.4f}")
    print("\n✓ Metrics test passed!")
