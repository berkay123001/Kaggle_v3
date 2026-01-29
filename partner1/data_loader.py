"""
Data Loader Module for Partner1
Efficient data loading with caching
"""

import numpy as np
import pandas as pd
import scanpy as sc
import pickle
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Efficient data loader with caching"""

    def __init__(self, data_dir: Path, cache_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir)
        self.cache_dir = cache_dir or Path("/home/berkayhsrt/kaggle_v3/partner1/cache")
        self.cache_dir.mkdir(exist_ok=True)

        self._adata = None
        self._train_means = None
        self._train_gt = None
        self._val_perts = None
        self._sample_sub = None

    @property
    def adata(self):
        """Lazy load AnnData"""
        if self._adata is None:
            cache_file = self.cache_dir / "adata.pkl"
            if cache_file.exists():
                self._adata = pickle.load(open(cache_file, 'rb'))
            else:
                h5ad_path = self.data_dir / "echoes-of-silenced-genes" / "training_cells.h5ad"
                self._adata = sc.read_h5ad(h5ad_path)
                pickle.dump(self._adata, open(cache_file, 'wb'))
        return self._adata

    @property
    def train_means(self):
        """Lazy load training means"""
        if self._train_means is None:
            path = self.data_dir / "echoes-of-silenced-genes" / "training_data_means.csv"
            self._train_means = pd.read_csv(path)
        return self._train_means

    @property
    def train_gt(self):
        """Lazy load ground truth"""
        if self._train_gt is None:
            path = self.data_dir / "echoes-of-silenced-genes" / "training_data_ground_truth_table.csv"
            self._train_gt = pd.read_csv(path)
        return self._train_gt

    @property
    def val_perts(self):
        """Lazy load validation perturbations"""
        if self._val_perts is None:
            path = self.data_dir / "echoes-of-silenced-genes" / "pert_ids_val.csv"
            self._val_perts = pd.read_csv(path)
        return self._val_perts

    @property
    def sample_sub(self):
        """Lazy load sample submission"""
        if self._sample_sub is None:
            path = self.data_dir / "echoes-of-silenced-genes" / "sample_submission.csv"
            self._sample_sub = pd.read_csv(path)
        return self._sample_sub

    @property
    def gene_list(self):
        """Get list of genes to predict"""
        return [c for c in self.sample_sub.columns if c != 'pert_id']

    def get_summary(self) -> dict:
        """Get dataset summary"""
        return {
            "adata_shape": self.adata.shape,
            "train_perts": len(self.train_means),
            "val_perts": len(self.val_perts),
            "genes": len(self.gene_list),
            "train_gt_shape": self.train_gt.shape,
            "submission_shape": self.sample_sub.shape,
        }


# Singleton instance
_loader = None

def get_loader() -> DataLoader:
    """Get singleton data loader"""
    global _loader
    if _loader is None:
        _loader = DataLoader(Path("/home/berkayhsrt/kaggle_v3/Datasets"))
    return _loader
