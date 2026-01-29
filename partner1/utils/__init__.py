"""
Utility functions for Partner1
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import json


def load_submission_template(path: str) -> pd.DataFrame:
    """Load sample submission as template"""
    return pd.read_csv(path)


def save_submission(df: pd.DataFrame, path: str, description: str = ""):
    """Save submission with metadata"""
    df.to_csv(path, index=False)

    # Save metadata
    meta_path = path.replace('.csv', '_meta.json')
    meta = {
        "description": description,
        "shape": df.shape,
        "columns": len(df.columns),
        "created_at": pd.Timestamp.now().isoformat()
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)


def compare_submissions(paths: List[str]) -> pd.DataFrame:
    """Compare multiple submissions"""
    dfs = [pd.read_csv(p) for p in paths]
    names = [Path(p).stem for p in paths]

    # Compare first row (all rows have same values)
    comparison = []
    for name, df in zip(names, dfs):
        data_cols = [c for c in df.columns if c != 'pert_id']
        values = df[data_cols].values.flatten()
        comparison.append({
            "name": name,
            "mean": np.mean(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values),
            "zeros": np.sum(values == 0)
        })

    return pd.DataFrame(comparison)


def ensemble_submissions(paths: List[str], weights: Optional[List[float]] = None) -> pd.DataFrame:
    """Ensemble multiple submissions"""
    dfs = [pd.read_csv(p) for p in paths]

    if weights is None:
        weights = [1.0] * len(dfs)
    weights = np.array(weights) / sum(weights)

    # Ensemble
    result = dfs[0].copy()
    data_cols = [c for c in result.columns if c != 'pert_id']

    for col in data_cols:
        values = np.stack([df[col].values for df in dfs])
        result[col] = (values * weights[:, None]).sum(axis=0)

    return result


def clip_predictions(df: pd.DataFrame, min_val: float = -5.0, max_val: float = 5.0) -> pd.DataFrame:
    """Clip predictions to reasonable range"""
    result = df.copy()
    data_cols = [c for c in result.columns if c != 'pert_id']
    result[data_cols] = result[data_cols].clip(min_val, max_val)
    return result


def normalize_by_row(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize each row (L2 normalization)"""
    result = df.copy()
    data_cols = [c for c in result.columns if c != 'pert_id']

    values = result[data_cols].values
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    result[data_cols] = values / (norms + 1e-8)

    return result


def gene_statistics(train_means: pd.DataFrame, gene_list: List[str]) -> pd.DataFrame:
    """Compute per-gene statistics"""
    data_cols = [c for c in gene_list if c in train_means.columns]

    stats = train_means[data_cols].describe().T
    stats['cv'] = stats['std'] / (stats['mean'].abs() + 0.01)
    stats['sparsity'] = (train_means[data_cols] == 0).sum() / len(train_means)

    return stats


def find_outlier_genes(train_means: pd.DataFrame, gene_list: List[str], threshold: float = 3.0) -> List[str]:
    """Find genes with outlier values"""
    data_cols = [c for c in gene_list if c in train_means.columns]

    outliers = []
    for gene in data_cols:
        values = train_means[gene].values
        z_scores = np.abs((values - values.mean()) / (values.std() + 1e-8))
        if np.any(z_scores > threshold):
            outliers.append(gene)

    return outliers


def correlation_heatmap_data(
    train_means: pd.DataFrame,
    gene_list: List[str],
    top_n: int = 50
) -> pd.DataFrame:
    """Prepare data for correlation heatmap"""
    data_cols = [c for c in gene_list if c in train_means.columns]

    # Sample genes if too many
    if len(data_cols) > top_n:
        data_cols = np.random.choice(data_cols, top_n, replace=False)

    corr = train_means[data_cols].corr()
    return corr


class SubmissionValidator:
    """Validate submission format"""

    def __init__(self, sample_path: str):
        self.sample = pd.read_csv(sample_path)
        self.required_cols = set(self.sample.columns)
        self.shape = self.sample.shape

    def validate(self, submission: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate submission against sample"""
        errors = []

        # Check shape
        if submission.shape != self.shape:
            errors.append(f"Shape mismatch: expected {self.shape}, got {submission.shape}")

        # Check columns
        sub_cols = set(submission.columns)
        if sub_cols != self.required_cols:
            missing = self.required_cols - sub_cols
            extra = sub_cols - self.required_cols
            if missing:
                errors.append(f"Missing columns: {missing}")
            if extra:
                errors.append(f"Extra columns: {extra}")

        # Check for NaN
        if submission.isna().any().any():
            nan_count = submission.isna().sum().sum()
            errors.append(f"Contains {nan_count} NaN values")

        # Check for inf
        data_cols = [c for c in submission.columns if c != 'pert_id']
        if np.isinf(submission[data_cols].values).any():
            errors.append("Contains infinite values")

        return len(errors) == 0, errors
