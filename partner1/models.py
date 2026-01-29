"""
Prediction Models for Partner1
Various prediction strategies
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
from scipy import sparse
from scipy.stats import trim_mean
import warnings
warnings.filterwarnings('ignore')


class BaseModel:
    """Base prediction model"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list):
        self.train_means = train_means
        self.gene_list = gene_list
        self.data_cols = [c for c in gene_list if c in train_means.columns]
        self.pert_col = 'pert_id' if 'pert_id' in train_means.columns else 'pert_symbol'

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions"""
        raise NotImplementedError


class MeanModel(BaseModel):
    """Simple mean model"""

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        pred = self.train_means[self.data_cols].mean(axis=0).values
        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class MedianModel(BaseModel):
    """Median model"""

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        pred = self.train_means[self.data_cols].median(axis=0).values
        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class TrimmedMeanModel(BaseModel):
    """Trimmed mean model (robust to outliers)"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list, trim: float = 0.1):
        super().__init__(train_means, gene_list)
        self.trim = trim

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        pred = np.array([
            trim_mean(self.train_means[g].values, self.trim)
            for g in self.data_cols
        ])
        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class VarianceWeightedModel(BaseModel):
    """Variance-weighted model (stable genes get more weight)"""

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        stats = self.train_means[self.data_cols].describe()
        mean = stats.loc['mean'].values
        std = stats.loc['std'].values

        # Inverse variance weights
        weights = 1 / (std + 0.01)
        weights = weights / weights.sum()

        pred = mean * weights
        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class EnsembleModel(BaseModel):
    """Ensemble of multiple models"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list, models: Optional[Dict] = None):
        super().__init__(train_means, gene_list)
        self.models = models or {}

    def add_model(self, name: str, model: BaseModel, weight: float = 1.0):
        """Add a model to the ensemble"""
        self.models[name] = {'model': model, 'weight': weight}

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        # Get predictions from all models
        predictions = []
        weights = []

        for name, config in self.models.items():
            pred = config['model'].predict(sample_sub)
            pred_values = pred[self.data_cols].values[0]  # All rows are same
            predictions.append(pred_values)
            weights.append(config['weight'])

        # Normalize weights
        weights = np.array(weights) / sum(weights)

        # Ensemble
        final_pred = sum(w * p for w, p in zip(weights, predictions))

        submission = sample_sub.copy()
        submission[self.data_cols] = final_pred
        return submission


class ZeroInflatedModel(BaseModel):
    """Model that accounts for sparse gene expression"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list, zero_threshold: float = 0.05):
        super().__init__(train_means, gene_list)
        self.zero_threshold = zero_threshold

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        stats = self.train_means[self.data_cols].describe()
        mean = stats.loc['mean'].values
        std = stats.loc['std'].values

        # Identify near-zero genes
        near_zero = (np.abs(mean) < self.zero_threshold) & (std < 0.1)

        pred = mean.copy()
        pred[near_zero] = 0

        # Shrink non-zero genes slightly
        pred[~near_zero] *= 0.95

        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class AdaptiveModel(BaseModel):
    """Adaptive model that uses gene statistics to adjust predictions"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list):
        super().__init__(train_means, gene_list)
        self._compute_gene_features()

    def _compute_gene_features(self):
        """Compute gene-level features"""
        stats = self.train_means[self.data_cols].describe()

        self.gene_mean = stats.loc['mean'].values
        self.gene_std = stats.loc['std'].values
        self.gene_median = stats.loc['50%'].values
        self.gene_q25 = stats.loc['25%'].values
        self.gene_q75 = stats.loc['75%'].values

        # Gene categories
        self.stable_genes = self.gene_std < 0.1
        self.variable_genes = self.gene_std >= 0.5
        self.sparse_genes = (np.abs(self.gene_mean) < 0.05) & (self.gene_std < 0.1)

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        pred = np.zeros_like(self.gene_mean)

        # For stable genes: use mean
        pred[self.stable_genes] = self.gene_mean[self.stable_genes]

        # For variable genes: use median (more robust)
        pred[self.variable_genes] = self.gene_median[self.variable_genes]

        # For sparse genes: set to zero
        pred[self.sparse_genes] = 0

        # For others: blend mean and median
        others = ~(self.stable_genes | self.variable_genes | self.sparse_genes)
        pred[others] = 0.5 * self.gene_mean[others] + 0.5 * self.gene_median[others]

        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


class CorrelationModel(BaseModel):
    """Model using gene-gene correlations (requires AnnData)"""

    def __init__(self, train_means: pd.DataFrame, gene_list: list, adata=None):
        super().__init__(train_means, gene_list)
        self.adata = adata
        self.correlation = None

    def fit_correlation(self, n_samples: int = 5000):
        """Compute gene-gene correlation from AnnData"""
        if self.adata is None:
            return

        # Get expression data
        X = self.adata.X
        if sparse.issparse(X):
            X = X.toarray()

        # Get gene names
        if 'features' in self.adata.var.columns:
            adata_genes = self.adata.var['features'].values
        else:
            adata_genes = self.adata.var_names.values

        # Find common genes
        common_genes = [g for g in self.gene_list if g in adata_genes]
        common_indices = [list(adata_genes).index(g) for g in common_genes]

        # Sample cells
        n_sample = min(n_samples, X.shape[0])
        sample_idx = np.random.choice(X.shape[0], n_sample, replace=False)
        X_sample = X[sample_idx, :][:, common_indices]

        # Normalize and compute correlation
        X_norm = (X_sample - X_sample.mean(axis=0)) / (X_sample.std(axis=0) + 1e-8)
        self.correlation = np.corrcoef(X_norm.T)
        self.common_genes = common_genes

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        if self.correlation is None:
            # Fallback to mean
            return MeanModel(self.train_means, self.gene_list).predict(sample_sub)

        # Start with baseline
        baseline = self.train_means[self.gene_list].mean(axis=0).values
        pred = baseline.copy()

        # Apply correlation-based smoothing (for genes with correlation data)
        for i, gene in enumerate(self.common_genes):
            if gene not in self.gene_list:
                continue

            gene_idx = self.gene_list.index(gene)
            common_idx = self.common_genes.index(gene)

            # Get correlated genes
            corr_values = self.correlation[common_idx, :]
            high_corr_idx = np.where(np.abs(corr_values) > 0.8)[0]

            if len(high_corr_idx) > 1:
                # Average with highly correlated genes
                corr_genes = [self.common_genes[idx] for idx in high_corr_idx if idx != common_idx]
                if corr_genes:
                    corr_baseline = self.train_means[corr_genes].mean(axis=0).mean()
                    pred[gene_idx] = 0.7 * baseline[gene_idx] + 0.3 * corr_baseline

        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission
