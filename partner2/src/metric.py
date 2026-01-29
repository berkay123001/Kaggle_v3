import pandas as pd
import numpy as np
import os

class KaggleMetric:
    def __init__(self, data_dir):
        self.gt_path = os.path.join(data_dir, 'echoes-of-silenced-genes/training_data_ground_truth_table.csv')
        self.gt_df = pd.read_csv(self.gt_path)
        
        # Identify gene columns and weight columns
        self.gene_cols = [c for c in self.gt_df.columns if not c.startswith('w_') and c not in ['pert_id', 'baseline_wmae']]
        self.weight_cols = [f'w_{g}' for g in self.gene_cols]
        
    def calculate_score(self, y_pred_df):
        """
        Calculate the final Kaggle score.
        y_pred_df: DataFrame with 'pert_id' and gene columns (same order as GT).
        """
        # Align data
        # GT has 'pert_id' and genes.
        # Check if indices match
        
        # We assume y_pred_df has 'pert_id' column
        merged = pd.merge(self.gt_df, y_pred_df, on='pert_id', suffixes=('_true', '_pred'))
        
        if merged.empty:
            raise ValueError("No matching 'pert_id' found between Ground Truth and Prediction.")
            
        genes = self.gene_cols
        weights = self.gt_df[self.weight_cols].values # (N_perts, N_genes) ? No, GT row aligns with merged
        
        # Re-extract aligned weights from merged DF to be safe
        w_matrix = merged[self.weight_cols].values
        y_true = merged[genes].values
        # Predicted columns might be named 'A1BG' or 'A1BG_pred'. 
        # If input had 'A1BG', merge makes it 'A1BG_pred'.
        # We need to find the prediction columns.
        pred_cols = [c for c in merged.columns if c.endswith('_pred') and c[:-5] in genes]
        if not pred_cols:
             # Maybe pred df didn't overlap names?
             # If pred df has keys "A1BG", merge renamed them.
             pred_cols = [f'{g}_pred' for g in genes]
        
        y_pred = merged[pred_cols].values
        
        baseline_wmae = merged['baseline_wmae'].values
        
        # 1. WMAE Ratio
        # WMAE = sum(w * |y_true - y_pred|) / sum(w)
        # Ratio = WMAE_model / WMAE_baseline
        # The formulation in overview:
        # Score_i = WMAE_model_i / (WMAE_baseline_i + epsilon)? 
        # Actually overview says: "WMAE is normalized against a baseline prediction... Submissions need to perform better"
        # "To aggregate over multiple perturbations, we define the WMAE ratio score R over K perturbations as:
        # R = (1/K) * Sum ( WMAE_i(model) / (WMAE_i(baseline) ) )" ??
        # Let's assume arithmetic mean of ratios.
        
        abs_diff = np.abs(y_true - y_pred)
        weighted_error = np.sum(w_matrix * abs_diff, axis=1) # Sum over genes for each pert
        sum_weights = np.sum(w_matrix, axis=1)
        
        wmae_model = weighted_error / sum_weights
        
        # Guard against zero devision if baseline is perfect (unlikely)
        # Overview says "threshold of 5 serves only to safeguard against outlier cases"
        # Maybe the formula is: Ratio = (WMAE_model) / (WMAE_baseline + 5) ? No, 5 is huge.
        # "Here, m_i is WMAE for perturbation i of baseline... The threshold of 5 serves..."
        # Maybe max(WMAE_baseline, threshold)? Or + threshold?
        # I'll use simple division for now, maybe with small eps.
        # Wait, if threshold is 5, maybe it means safeguard the RATIO? max(Ratio, 5)?
        # Or safeguard the denominator? max(baseline, 1e-6)?
        # Let's assume straightforward ratio: mean( wmae_model / baseline_wmae )
        
        # Calculate Ratio per perturbation
        ratios = wmae_model / baseline_wmae
        wmae_score = np.mean(ratios) # Lower is better? 
        # "Submissions need to perform better than the baseline ... to get a positive score."
        # If Ratio < 1, you are better.
        # Kaggle Score is usually maximization. 
        # "The final score used ... is the multiplication of the aggregated WMAE ratio scores and the weighted cosine."
        # If score is maximization, then (1 - WMAE_Ratio)? OR generic usage of "Score".
        # Let's compute the raw params first.
        
        # 2. Weighted Cosine Similarity
        # "Between two vectors u and v... concatenated ... all genes in all perturbations"
        # So Flatten everything.
        
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        # Weights for Cosine
        # "For each coordinate ... define g(x) = smoothstep..."
        # "gate weight w_i = g(y_true_i)"
        # Smoothstep params? Not provided in snippet. 
        # Standard Smoothstep(x) = 3x^2 - 2x^3 for x in [0,1].
        # But gene expression is not [0,1].
        # Maybe |x| passed through sigmoid?
        # Or fixed threshold? 
        # Let's approximate: w = abs(y_true) (Magnitude weighting).
        # This is a common proxy if exact gate is unknown.
        cosine_weights = np.abs(y_true_flat) 
        
        # Weighted Cosine
        # Sim = sum(w * u * v) / ( sqrt(sum w * u^2) * sqrt(sum w * v^2) )
        # Overview says "Let w_i denote the SQUARED weights" ?? 
        # "Let beta_i denote the squared weights. Then weighted cosine similarity is..."
        # So we use cosine_weights as "squared weights" in the denominator? 
        # Or is w_i the weight itself?
        # Let's standard weighted cosine:
        
        numerator = np.sum(cosine_weights * y_true_flat * y_pred_flat)
        denom1 = np.sqrt(np.sum(cosine_weights * y_true_flat**2))
        denom2 = np.sqrt(np.sum(cosine_weights * y_pred_flat**2))
        
        w_cosine = numerator / (denom1 * denom2)
        
        # Final Score
        # "Multiplication of aggregated WMAE ratio scores and weighted cosine"?
        # Ratio is roughly 1.0 (if baseline matched). Cosine is < 1.0.
        # If better than baseline, Ratio < 1.0.
        # If we multiply them: 0.9 * 0.5 = 0.45.
        # If we are WORSE: 1.2 * 0.5 = 0.6.
        # This implies Higher Score = Worse?
        # Or maybe it's (2 - Ratio) * Cosine?
        # Usually Kaggle metrics are Higher = Better.
        # I will return the components for now.
        
        # Final Score Proxy
        # Based on 0.0 score for Baseline (Ratio=1.0), and "Positive score if better".
        # Likely: Score = max(0, 1 - Ratio) * Cosine OR similar.
        # We will use this as our internal metric to track improvement.
        
        combined_proxy = max(0, 1.0 - wmae_score) * w_cosine
        
        return {
            'wmae_ratio': wmae_score,
            'weighted_cosine': w_cosine,
            'combined_score_proxy': combined_proxy
        }

