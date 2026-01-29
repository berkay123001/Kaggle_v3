"""
Experiment Tracker for Partner1
Track experiments and results
"""

import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import uuid


class ExperimentTracker:
    """Track experiments and results"""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.experiments_file = self.log_dir / "experiments.jsonl"
        self.current_exp = None

    def start_experiment(self, name: str, config: Dict[str, Any]) -> str:
        """Start a new experiment"""
        exp_id = str(uuid.uuid4())[:8]
        self.current_exp = {
            "exp_id": exp_id,
            "name": name,
            "config": config,
            "start_time": datetime.now().isoformat(),
            "status": "running"
        }
        return exp_id

    def log_metrics(self, metrics: Dict[str, float]):
        """Log metrics for current experiment"""
        if self.current_exp is None:
            return
        self.current_exp["metrics"] = metrics

    def end_experiment(self, status: str = "completed"):
        """End current experiment and save"""
        if self.current_exp is None:
            return

        self.current_exp["status"] = status
        self.current_exp["end_time"] = datetime.now().isoformat()

        # Save to file
        with open(self.experiments_file, 'a') as f:
            f.write(json.dumps(self.current_exp) + "\n")

        print(f"Experiment {self.current_exp['exp_id']} saved: {status}")

    def get_experiments(self) -> pd.DataFrame:
        """Get all experiments as DataFrame"""
        if not self.experiments_file.exists():
            return pd.DataFrame()

        experiments = []
        with open(self.experiments_file, 'r') as f:
            for line in f:
                experiments.append(json.loads(line))

        return pd.DataFrame(experiments)

    def get_best_experiment(self, metric: str = "score") -> Optional[Dict]:
        """Get best experiment by metric"""
        df = self.get_experiments()
        if df.empty or 'metrics' not in df.columns:
            return None

        best_idx = df['metrics'].apply(lambda x: x.get(metric, -np.inf)).idxmax()
        return df.iloc[best_idx].to_dict()


def run_experiment(
    tracker: ExperimentTracker,
    name: str,
    model_class,
    model_config: Dict,
    data_loader,
    n_cv_trials: int = 5
) -> Dict:
    """Run a complete experiment with CV"""

    # Start experiment
    exp_id = tracker.start_experiment(name, model_config)

    try:
        # Create model
        model = model_class(
            data_loader.train_means,
            data_loader.gene_list,
            **model_config
        )

        # Run CV
        from .metrics import Evaluator
        evaluator = Evaluator(data_loader.train_means)
        cv_results = evaluator.simulate_cv(n_val_perts=20, n_trials=n_cv_trials)

        # Log metrics
        tracker.log_metrics(cv_results)
        tracker.end_experiment("completed")

        return {
            "exp_id": exp_id,
            "cv_results": cv_results
        }

    except Exception as e:
        tracker.end_experiment(f"failed: {str(e)}")
        return {
            "exp_id": exp_id,
            "error": str(e)
        }


# Quick experiment runner
def quick_run():
    """Quick test of all models"""
    from .data_loader import get_loader
    from .metrics import Evaluator
    from .models import (
        MeanModel, MedianModel, TrimmedMeanModel,
        VarianceWeightedModel, AdaptiveModel, ZeroInflatedModel
    )

    loader = get_loader()
    evaluator = Evaluator(loader.train_means)

    results = {}

    # Test each model
    models = {
        "Mean": MeanModel,
        "Median": MedianModel,
        "TrimmedMean": lambda *args, **kwargs: TrimmedMeanModel(*args, **{**kwargs, 'trim': 0.1}),
        "VarWeighted": VarianceWeightedModel,
        "Adaptive": AdaptiveModel,
        "ZeroInflated": ZeroInflatedModel,
    }

    for name, ModelClass in models.items():
        print(f"\nTesting {name}...")
        model = ModelClass(loader.train_means, loader.gene_list)

        # Run CV
        cv = evaluator.simulate_cv(n_val_perts=20, n_trials=3)

        results[name] = cv
        print(f"  Score: {cv['score_mean']:.4f} ± {cv['score_std']:.4f}")

    return results


if __name__ == "__main__":
    results = quick_run()

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for name, res in results.items():
        print(f"{name:15s}: {res['score_mean']:.4f} ± {res['score_std']:.4f}")
