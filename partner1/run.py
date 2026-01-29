#!/usr/bin/env python
"""
Main entry point for Partner1 experiments
Usage: python -m partner1.run [experiment_name]
"""

import sys
import argparse
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from partner1.data_loader import get_loader
from partner1.metrics import Evaluator
from partner1.models import *
from partner1.experiments import ExperimentTracker
from partner1.utils import save_submission


def run_baseline():
    """Run baseline experiment"""
    print("=" * 60)
    print("Running Baseline Experiment")
    print("=" * 60)

    loader = get_loader()
    evaluator = Evaluator(loader.train_means)

    # Test all baseline models
    models = {
        "mean": MeanModel(loader.train_means, loader.gene_list),
        "median": MedianModel(loader.train_means, loader.gene_list),
        "trimmed": TrimmedMeanModel(loader.train_means, loader.gene_list, trim=0.1),
        "var_weighted": VarianceWeightedModel(loader.train_means, loader.gene_list),
        "adaptive": AdaptiveModel(loader.train_means, loader.gene_list),
        "zero_inflated": ZeroInflatedModel(loader.train_means, loader.gene_list),
    }

    results = {}
    for name, model in models.items():
        print(f"\n{name}...")
        cv = evaluator.simulate_cv(n_val_perts=20, n_trials=5)
        results[name] = cv
        print(f"  Score: {cv['score_mean']:.4f} ± {cv['score_std']:.4f}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['score_mean'])
    for name, res in sorted_results:
        print(f"{name:15s}: {res['score_mean']:.4f} ± {res['score_std']:.4f}")

    # Generate best submission
    best_name = sorted_results[-1][0]
    best_model = models[best_name]
    submission = best_model.predict(loader.sample_sub)

    output_path = Path("/home/berkayhsrt/kaggle_v3/submissions")
    output_path.mkdir(exist_ok=True)
    output_file = output_path / f"submission_partner1_{best_name}.csv"

    save_submission(submission, str(output_file), f"Partner1 {best_name} model")
    print(f"\nBest submission saved: {output_file}")

    return results


def run_ensemble():
    """Run ensemble experiment"""
    print("=" * 60)
    print("Running Ensemble Experiment")
    print("=" * 60)

    loader = get_loader()

    # Create ensemble
    ensemble = EnsembleModel(loader.train_means, loader.gene_list)

    ensemble.add_model("mean", MeanModel(loader.train_means, loader.gene_list), weight=1.0)
    ensemble.add_model("median", MedianModel(loader.train_means, loader.gene_list), weight=1.0)
    ensemble.add_model("trimmed", TrimmedMeanModel(loader.train_means, loader.gene_list, trim=0.1), weight=1.0)
    ensemble.add_model("adaptive", AdaptiveModel(loader.train_means, loader.gene_list), weight=1.5)

    # Evaluate
    evaluator = Evaluator(loader.train_means)
    cv = evaluator.simulate_cv(n_val_perts=20, n_trials=5)

    print(f"\nEnsemble Score: {cv['score_mean']:.4f} ± {cv['score_std']:.4f}")

    # Generate submission
    submission = ensemble.predict(loader.sample_sub)

    output_path = Path("/home/berkayhsrt/kaggle_v3/submissions")
    output_path.mkdir(exist_ok=True)
    output_file = output_path / "submission_partner1_ensemble.csv"

    save_submission(submission, str(output_file), "Partner1 ensemble model")
    print(f"Submission saved: {output_file}")

    return cv


def run_custom():
    """Run custom experiment with user parameters"""
    print("=" * 60)
    print("Running Custom Experiment")
    print("=" * 60)

    loader = get_loader()

    # Get parameters from user
    print("\nAvailable strategies:")
    print("  1. Adaptive model with custom zero threshold")
    print("  2. Zero-inflated with custom threshold")
    print("  3. Trimmed mean with custom trim proportion")
    print("  4. Custom ensemble with specific weights")

    choice = input("\nSelect strategy (1-4): ")

    if choice == "1":
        threshold = float(input("Zero threshold (default 0.05): ") or 0.05)
        model = AdaptiveModel(loader.train_means, loader.gene_list)
    elif choice == "2":
        threshold = float(input("Zero threshold (default 0.05): ") or 0.05)
        model = ZeroInflatedModel(loader.train_means, loader.gene_list, zero_threshold=threshold)
    elif choice == "3":
        trim = float(input("Trim proportion (default 0.1): ") or 0.1)
        model = TrimmedMeanModel(loader.train_means, loader.gene_list, trim=trim)
    elif choice == "4":
        weights = input("Weights for mean,median,trimmed,adaptive (comma-separated): ")
        weights = [float(w) for w in weights.split(",")]

        ensemble = EnsembleModel(loader.train_means, loader.gene_list)
        ensemble.add_model("mean", MeanModel(loader.train_means, loader.gene_list), weight=weights[0])
        ensemble.add_model("median", MedianModel(loader.train_means, loader.gene_list), weight=weights[1])
        ensemble.add_model("trimmed", TrimmedMeanModel(loader.train_means, loader.gene_list, trim=0.1), weight=weights[2])
        ensemble.add_model("adaptive", AdaptiveModel(loader.train_means, loader.gene_list), weight=weights[3])
        model = ensemble
    else:
        print("Invalid choice, using adaptive model")
        model = AdaptiveModel(loader.train_means, loader.gene_list)

    # Evaluate
    evaluator = Evaluator(loader.train_means)
    cv = evaluator.simulate_cv(n_val_perts=20, n_trials=5)

    print(f"\nScore: {cv['score_mean']:.4f} ± {cv['score_std']:.4f}")

    # Generate submission
    submission = model.predict(loader.sample_sub)

    output_path = Path("/home/berkayhsrt/kaggle_v3/submissions")
    output_path.mkdir(exist_ok=True)
    output_file = output_path / "submission_partner1_custom.csv"

    save_submission(submission, str(output_file), "Partner1 custom model")
    print(f"Submission saved: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Partner1 Experiment Runner")
    parser.add_argument("experiment", nargs="?",
                       choices=["baseline", "ensemble", "custom"],
                       default="baseline",
                       help="Experiment to run")

    args = parser.parse_args()

    if args.experiment == "baseline":
        run_baseline()
    elif args.experiment == "ensemble":
        run_ensemble()
    elif args.experiment == "custom":
        run_custom()


if __name__ == "__main__":
    main()
