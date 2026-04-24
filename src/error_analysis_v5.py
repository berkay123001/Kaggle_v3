import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# Create output directory for analysis results
os.makedirs('reports/figures/error_analysis', exist_ok=True)

def load_data():
    """Load test results and predictions."""
    # Load test results
    test_results = pd.read_csv('v5_test_results.csv')
    
    # Load original test data for features
    test_data = pd.read_csv('data/raw/test.csv')
    
    return test_results, test_data

def calculate_metrics(y_true, y_pred):
    """Calculate various error metrics."""
    # Calculate absolute percentage error
    ape = np.abs((y_true - y_pred) / (y_true + 1e-10)) * 100
    
    # Check first stage condition
    high_error_ratio = (ape > 100).mean()
    
    # Calculate second stage metrics if first stage passes
    if high_error_ratio > 0.3:
        print("Stage 1 Failed: More than 30% of samples have >100% error")
        return {
            'score': 0,
            'high_error_ratio': high_error_ratio,
            'mape': None,
            'rmse': None,
            'r2': None
        }
    
    # Calculate metrics for samples with error <= 100%
    mask = ape <= 100
    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred[mask]
    
    if len(y_true_filtered) == 0:
        print("No samples with error <= 100%")
        return {
            'score': 0,
            'high_error_ratio': high_error_ratio,
            'mape': None,
            'rmse': None,
            'r2': None
        }
    
    # Calculate MAPE
    mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / (y_true_filtered + 1e-10))) * 100
    
    # Calculate final score
    valid_ratio = mask.mean()
    scaled_mape = mape / valid_ratio
    score = 100 * max(0, 1 - scaled_mape)
    
    # Additional metrics
    rmse = np.sqrt(mean_squared_error(y_true_filtered, y_pred_filtered))
    r2 = r2_score(y_true_filtered, y_pred_filtered)
    
    return {
        'score': score,
        'high_error_ratio': high_error_ratio,
        'mape': mape,
        'scaled_mape': scaled_mape,
        'rmse': rmse,
        'r2': r2,
        'valid_ratio': valid_ratio
    }

def plot_error_distribution(y_true, y_pred, save_path=None):
    """Plot distribution of errors."""
    errors = y_pred - y_true
    ape = np.abs((y_true - y_pred) / (y_true + 1e-10)) * 100
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Distribution of absolute percentage error
    plt.subplot(2, 2, 1)
    sns.histplot(ape, bins=50, kde=True)
    plt.axvline(x=100, color='r', linestyle='--')
    plt.title('Distribution of Absolute Percentage Error')
    plt.xlabel('Absolute Percentage Error (%)')
    
    # Plot 2: Error vs Actual values
    plt.subplot(2, 2, 2)
    plt.scatter(y_true, errors, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.title('Error vs Actual Values')
    plt.xlabel('Actual Values')
    plt.ylabel('Prediction Error')
    
    # Plot 3: Log scale of actual vs predicted
    plt.subplot(2, 2, 3)
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Actual vs Predicted (Log Scale)')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    
    # Plot 4: Error distribution by month
    plt.subplot(2, 2, 4)
    if 'month' in y_true.index:
        monthly_mape = y_true.groupby('month').apply(
            lambda x: np.mean(np.abs((x - y_pred[x.index]) / (x + 1e-10)) * 100)
        )
        monthly_mape.plot(kind='bar')
        plt.title('MAPE by Month')
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

def analyze_feature_importance(model, X_test, save_path=None):
    """Analyze feature importance if model supports it."""
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(12, 8))
            plt.title("Feature Importances")
            plt.bar(range(X_test.shape[1]), importances[indices][:20])
            plt.xticks(range(X_test.shape[1]), 
                      X_test.columns[indices], 
                      rotation=90)
            plt.tight_layout()
            if save_path:
                plt.savefig(save_path)
            plt.close()
            
            # Return top 10 important features
            return X_test.columns[indices][:10].tolist()
    except Exception as e:
        print(f"Could not calculate feature importance: {e}")
    return []

def main():
    print("Starting V5 Model Error Analysis...")
    
    # Load data
    print("Loading data...")
    test_results, test_data = load_data()
    
    # Ensure we have the required columns
    if 'actual' not in test_results.columns or 'predicted' not in test_results.columns:
        print("Error: 'actual' and 'predicted' columns are required in test_results.csv")
        return
    
    y_true = test_results['actual']
    y_pred = test_results['predicted']
    
    # Calculate metrics
    print("\n=== Model Performance Metrics ===")
    metrics = calculate_metrics(y_true, y_pred)
    
    print(f"\nCompetition Score: {metrics['score']:.2f}")
    print(f"High Error Ratio (>100%): {metrics['high_error_ratio']*100:.2f}%")
    print(f"MAPE (valid samples): {metrics['mape']:.2f}%")
    print(f"Scaled MAPE: {metrics['scaled_mape']:.2f}%")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"R² Score: {metrics['r2']:.4f}")
    print(f"Valid Ratio (error <= 100%): {metrics['valid_ratio']*100:.2f}%")
    
    # Plot error distributions
    print("\nGenerating error visualizations...")
    plot_error_distribution(
        y_true, 
        y_pred, 
        save_path='reports/figures/error_analysis/error_distributions.png'
    )
    
    # Save detailed error analysis
    error_analysis = test_results.copy()
    error_analysis['error'] = error_analysis['predicted'] - error_analysis['actual']
    error_analysis['ape'] = np.abs(error_analysis['error'] / (error_analysis['actual'] + 1e-10)) * 100
    error_analysis['is_high_error'] = error_analysis['ape'] > 100
    
    # Save error analysis results
    error_analysis.to_csv('reports/v5_error_analysis.csv', index=False)
    
    # Generate summary report
    with open('reports/v5_error_analysis_summary.txt', 'w') as f:
        f.write("=== V5 Model Error Analysis Report ===\n\n")
        f.write(f"Competition Score: {metrics['score']:.2f}\n")
        f.write(f"High Error Ratio (>100%): {metrics['high_error_ratio']*100:.2f}%\n")
        f.write(f"MAPE (valid samples): {metrics['mape']:.2f}%\n")
        f.write(f"Scaled MAPE: {metrics['scaled_mape']:.2f}%\n")
        f.write(f"RMSE: {metrics['rmse']:.2f}\n")
        f.write(f"R² Score: {metrics['r2']:.4f}\n")
        f.write(f"Valid Ratio (error <= 100%): {metrics['valid_ratio']*100:.2f}%\n\n")
        
        # Top 10 worst predictions
        worst_predictions = error_analysis.nlargest(10, 'ape')[['actual', 'predicted', 'ape']]
        f.write("\n=== Top 10 Worst Predictions ===\n")
        f.write(worst_predictions.to_string())
        
    print("\nError analysis complete! Check the 'reports/' directory for results.")

if __name__ == "__main__":
    main()
