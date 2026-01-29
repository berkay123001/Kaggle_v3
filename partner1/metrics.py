"""
Evaluation Metrics for Partner1
Competition metrics implementation
"""

import numpy as np
import pandas as pd
from typing import Tuple


def smoothstep(x: np.ndarray) -> np.ndarray:
    """Smoothstep function: 3x² - 2x³"""
    return 3 * x**2 - 2 * x**3


def compute_weights(y_true: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Compute weights from ground truth (limma-style)"""
    abs_values = np.abs(y_true)
    return abs_values / (np.sum(abs_values) + epsilon)


def wmae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Weighted Mean Absolute Error"""
    return np.sum(weights * np.abs(y_true - y_pred))


def wmae_ratio(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline: np.ndarray,
    weights: np.ndarray,
    threshold: float = 5.0
) -> float:
    """WMAE Ratio score"""
    wmae_pred = wmae(y_true, y_pred, weights)
    wmae_base = wmae(y_true, baseline, weights)

    if wmae_base == 0:
        return 1.0

    return min(wmae_pred / wmae_base, threshold)


def weighted_cosine(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.2,
    beta: float = 2.0
) -> float:
    """Weighted Cosine Similarity with smoothstep gating"""
    abs_true = np.abs(y_true)
    max_val = np.max(abs_true)

    if max_val == 0:
        return 0.0

    # Normalize and apply smoothstep
    normalized = abs_true / max_val
    gate_weights = smoothstep(np.clip((normalized - alpha) / (beta - alpha), 0, 1))
    weights_sq = gate_weights ** 2

    # Weighted cosine
    numerator = np.sum(weights_sq * y_true * y_pred)
    denominator = np.sqrt(np.sum(weights_sq * y_true ** 2)) * np.sqrt(np.sum(weights_sq * y_pred ** 2))

    return numerator / denominator if denominator > 0 else 0.0


def compute_score(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
    train_means: pd.DataFrame,
    pert_col: str = 'pert_id'
) -> Tuple[float, float, float]:
    """Compute full competition score"""
    # Get data columns
    data_cols = [c for c in y_true.columns if c not in ['pert_id', 'pert_symbol', 'pert']]

    # Get common perturbations
    common_perts = sorted(set(y_true[pert_col]) & set(y_pred[pert_col]))

    # Concatenate
    y_true_concat = np.concatenate([
        y_true[y_true[pert_col] == p][data_cols].values.flatten()
        for p in common_perts
    ])
    y_pred_concat = np.concatenate([
        y_pred[y_true[pert_col] == p][data_cols].values.flatten()
        for p in common_perts
    ])

    # Baseline
    baseline = train_means[data_cols].mean(axis=0).values
    baseline_concat = np.tile(baseline, len(common_perts))

    # Weights
    weights_list = []
    for p in common_perts:
        yt = y_true[y_true[pert_col] == p][data_cols].values.flatten()
        weights_list.append(compute_weights(yt))
    weights_concat = np.concatenate(weights_list)

    # Metrics
    wmae_val = wmae_ratio(y_true_concat, y_pred_concat, baseline_concat, weights_concat)
    wcos_val = weighted_cosine(y_true_concat, y_pred_concat)

    return wmae_val, wcos_val, wmae_val * wcos_val


class Evaluator:
    """Competition evaluator with CV simulation"""

    def __init__(self, train_means: pd.DataFrame):
        self.train_means = train_means
        self.data_cols = [c for c in train_means.columns if c not in ['pert_id', 'pert_symbol', 'pert']]
        self.pert_col = 'pert_id' if 'pert_id' in train_means.columns else 'pert_symbol'

    def simulate_cv(
        self,
        n_val_perts: int = 20,
        n_trials: int = 5,
        random_state: int = 42
    ) -> dict:
        """Simulate cross-validation"""
        results = []

        for trial in range(n_trials):
            np.random.seed(random_state + trial)

            # Split
            n_total = len(self.train_means)
            val_idx = np.random.choice(n_total, n_val_perts, replace=False)
            train_idx = np.setdiff1d(np.arange(n_total), val_idx)

            train_data = self.train_means.iloc[train_idx].reset_index(drop=True)
            val_data = self.train_means.iloc[val_idx].reset_index(drop=True)

            # Baseline prediction
            baseline = train_data[self.data_cols].mean(axis=0).values

            # Create prediction dataframe
            pred_data = {self.pert_col: val_data[self.pert_col].values}
            for i, g in enumerate(self.data_cols):
                pred_data[g] = [baseline[i]] * len(val_data)
            val_pred = pd.DataFrame(pred_data)

            # Evaluate
            wmae, wcos, score = compute_score(
                val_data, val_pred, train_data, pert_col=self.pert_col
            )

            results.append({'wmae': wmae, 'wcos': wcos, 'score': score})

        # Aggregate
        agg = {
            'wmae_mean': np.mean([r['wmae'] for r in results]),
            'wmae_std': np.std([r['wmae'] for r in results]),
            'wcos_mean': np.mean([r['wcos'] for r in results]),
            'wcos_std': np.std([r['wcos'] for r in results]),
            'score_mean': np.mean([r['score'] for r in results]),
            'score_std': np.std([r['score'] for r in results]),
        }

        return agg
