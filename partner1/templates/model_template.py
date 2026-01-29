"""
Model Template for Partner1
Use this template to create new models
"""

from .models import BaseModel
import numpy as np
import pandas as pd


class CustomModel(BaseModel):
    """
    Custom Model Template

    Implement your own prediction strategy here.
    """

    def __init__(self, train_means: pd.DataFrame, gene_list: list, **kwargs):
        super().__init__(train_means, gene_list)

        # Extract custom parameters
        self.param1 = kwargs.get('param1', 1.0)
        self.param2 = kwargs.get('param2', 0.5)

        # Precompute any statistics you need
        self._precompute()

    def _precompute(self):
        """Precompute statistics for efficiency"""
        # Example: compute gene statistics
        stats = self.train_means[self.data_cols].describe()

        self.gene_mean = stats.loc['mean'].values
        self.gene_std = stats.loc['std'].values
        self.gene_median = stats.loc['50%'].values

        # Add your precomputed values here
        # ...

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        """
        Generate predictions

        Args:
            sample_sub: Sample submission dataframe (template)

        Returns:
            Submission dataframe with predictions filled in
        """
        # Your prediction logic here
        pred = self.gene_mean.copy()

        # Modify pred based on your strategy
        # Example: shrink based on variance
        shrinkage = 1 / (1 + self.gene_std * self.param1)
        pred = pred * shrinkage

        # Create submission
        submission = sample_sub.copy()
        submission[self.data_cols] = pred

        return submission


# Example: PPI-based model (pseudo-code)
class PPIModel(BaseModel):
    """
    Model using Protein-Protein Interaction data

    Note: Requires external PPI data
    """

    def __init__(self, train_means: pd.DataFrame, gene_list: list, ppi_data: dict = None):
        super().__init__(train_means, gene_list)
        self.ppi = ppi_data or {}

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        # Start with baseline
        pred = self.train_means[self.data_cols].mean(axis=0).values

        # Adjust based on PPI (pseudo-code)
        # for gene in self.data_cols:
        #     neighbors = self.ppi.get(gene, [])
        #     if neighbors:
        #         neighbor_avg = pred[self.data_cols.index(neighbors)].mean()
        #         pred[gene] = 0.7 * pred[gene] + 0.3 * neighbor_avg

        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission


# Example: Pathway-based model
class PathwayModel(BaseModel):
    """
    Model using pathway information

    Note: Requires pathway data (KEGG, Reactome, etc.)
    """

    def __init__(self, train_means: pd.DataFrame, gene_list: list, pathways: dict = None):
        super().__init__(train_means, gene_list)
        self.pathways = pathways or {}

    def predict(self, sample_sub: pd.DataFrame) -> pd.DataFrame:
        pred = self.train_means[self.data_cols].mean(axis=0).values

        # Adjust based on pathway co-membership (pseudo-code)
        # for pathway, genes in self.pathways.items():
        #     common_genes = [g for g in genes if g in self.data_cols]
        #     if len(common_genes) > 1:
        #         pathway_avg = pred[self.data_cols.index(common_genes)].mean()
        #         for g in common_genes:
        #             idx = self.data_cols.index(g)
        #             pred[idx] = 0.8 * pred[idx] + 0.2 * pathway_avg

        submission = sample_sub.copy()
        submission[self.data_cols] = pred
        return submission
