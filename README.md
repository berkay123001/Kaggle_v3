# Echoes of Silenced Genes - Project Overview

## 📁 Project Structure

```
kaggle_v3/
├── Datasets/
│   └── echoes-of-silenced-genes/
│       ├── training_cells.h5ad          # Single-cell data (17,882 cells × 19,226 genes)
│       ├── training_data_ground_truth_table.csv  # 80 pert × 10,255 genes
│       ├── training_data_means.csv       # 81 pert × 5,127 genes
│       ├── pert_ids_val.csv             # 60 validation perturbations
│       └── sample_submission.csv        # Submission format (120 pert × 5,127 genes)
├── src/
│   ├── eda.py                          # Exploratory data analysis
│   ├── metrics.py                      # WMAE and Wcos implementation
│   ├── baseline_model.py               # Simple baseline models
│   └── advanced_model.py               # Advanced models using single-cell data
├── notebooks/
│   └── scgpt_finetuning.ipynb          # Colab Pro notebook for scGPT
├── submissions/
│   ├── submission_global_baseline.csv
│   ├── submission_gene_median.csv
│   ├── submission_ensemble.csv
│   ├── submission_zero_inflated.csv
│   └── submission_optimized_ensemble.csv
└── OverView/
    └── OverView.md                     # Competition description
```

## 🎯 Competition Summary

**Task:** Predict delta expression (log2 scale) for 60 gene perturbations across 5,127 genes

**Evaluation Metrics:**
1. **WMAE Ratio** - Weighted Mean Absolute Error compared to baseline
2. **Wcos** - Weighted Cosine Similarity with smoothstep gating
3. **Final Score** = WMAE Ratio × Wcos

## 📊 Key Findings from EDA

| Dataset | Shape | Description |
|---------|-------|-------------|
| AnnData | 17,882 × 19,226 | Single-cell RNA-seq |
| Ground Truth | 80 × 10,255 | Training perturbations |
| Train Means | 81 × 5,127 | Perturbation averages |
| Sample Sub | 120 × 5,127 | 60 train + 60 val |

## 🚀 Model Strategies

### Local (CPU/16GB RAM)
1. **Global Baseline** - Mean of all training perturbations
2. **Gene Median** - Per-gene median predictions
3. **Ensemble** - Weighted combination of strategies
4. **Zero-Inflated** - Accounts for sparse gene expression
5. **Optimized Ensemble** - Trimmed mean + variance weighting

### Colab Pro (A100 GPU)
1. **scGPT Fine-tuning** - Transfer learning from pre-trained model
2. **Gene-gene Correlation** - Uses single-cell data structure
3. **PPI Integration** - Protein-protein interaction networks

## 💻 Usage

### Run EDA
```bash
conda activate cell_challenge
python src/eda.py
```

### Generate Baseline Submissions
```bash
conda activate cell_challenge
python src/baseline_model.py
```

### Generate Optimized Ensemble
```bash
conda activate cell_challenge
python -c "
import pandas as pd
import numpy as np
from pathlib import Path

# Load data
train_means = pd.read_csv('Datasets/echoes-of-silenced-genes/training_data_means.csv')
sample_sub = pd.read_csv('Datasets/echoes-of-silenced-genes/sample_submission.csv')
gene_list = [c for c in sample_sub.columns if c != 'pert_id']

# Create optimized ensemble
mean_pred = train_means[gene_list].mean(axis=0).values
median_pred = train_means[gene_list].median(axis=0).values

# Trimmed mean
trim_pred = [np.sort(train_means[g].values)[5:-5].mean() for g in gene_list]

# Variance-weighted ensemble
gene_std = train_means[gene_list].std(axis=0).values
weights = 1 - 0.3 * (gene_std / gene_std.max())
final_pred = (0.4 * mean_pred + 0.3 * median_pred + 0.3 * trim_pred) * weights

# Save
sample_sub[gene_list] = final_pred
sample_sub.to_csv('submissions/optimized.csv', index=False)
"
```

## 📈 Cross-Validation Results

Using 20 held-out perturbations from training data:
- **WMAE Ratio**: 1.0000 (baseline = 1.0)
- **Wcos**: 0.9999
- **Score**: 0.9999

## 🔄 Next Steps

1. **Feature Engineering**
   - Add external gene-gene interaction data
   - Incorporate pathway information (KEGG, Reactome)
   - Use protein-protein interaction networks

2. **Advanced Models**
   - Full scGPT fine-tuning on Colab Pro A100
   - Graph Neural Networks for gene relationships
   - Multi-task learning across perturbations

3. **Ensemble Strategies**
   - Combine local and Colab predictions
   - Weight by gene-level confidence
   - Use stacking with meta-learner

4. **Validation Strategy**
   - Implement proper CV that mimics test set
   - Use time-based split if temporal data exists
   - Stratify by perturbation type

## 📚 References

- Competition: [Echoes of Silenced Genes](https://kaggle.com/competitions/echoes-of-silenced-genes)
- scGPT: https://www.nature.com/articles/s41592-024-02198-9
- Geneformer: https://www.nature.com/articles/s41588-023-01395-5
