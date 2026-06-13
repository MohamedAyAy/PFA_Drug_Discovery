#!/usr/bin/env python3
"""
MLOps script to log offline Kaggle GNN training results into local MLflow tracking.
Usage:
    python log_local_mlflow.py --results pfa_model/training_results.json --model pfa_model/best_model.pth
"""

import argparse
import json
import os
from pathlib import Path
import torch

def main():
    parser = argparse.ArgumentParser(description="Log offline Kaggle results to local MLflow.")
    parser.add_argument("--results", type=str, default="pfa_model/training_results.json",
                        help="Path to downloaded training_results.json")
    parser.add_argument("--model", type=str, default="pfa_model/best_model.pt",
                        help="Path to downloaded best_model.pth")
    parser.add_argument("--experiment", type=str, default="pfa_drug_discovery",
                        help="MLflow experiment name")
    args = parser.parse_args()

    # Import MLflow locally
    try:
        import mlflow
    except ImportError:
        print("Error: mlflow is not installed in the current environment.")
        print("Please run: uv pip install mlflow")
        return

    # Check file existence
    results_path = Path(args.results)
    model_path = Path(args.model)

    if not results_path.exists():
        # Try finding in pfa_model folder since that is where DVC keeps it
        fallback = Path("pfa_model") / results_path.name
        if fallback.exists():
            results_path = fallback
        else:
            raise FileNotFoundError(f"Could not find results file: {args.results}")

    if not model_path.exists():
        fallback = Path("pfa_model") / "best_model.pth"
        if fallback.exists():
            model_path = fallback
        else:
            # Check if there is another .pt file in pfa_model
            pt_files = list(Path("pfa_model").glob("*.pt")) + list(Path("pfa_model").glob("*.pth"))
            if pt_files:
                model_path = pt_files[0]
                print(f"Model file {args.model} not found. Using fallback: {model_path}")
            else:
                raise FileNotFoundError(f"Could not find model weights file: {args.model}")

    # Load results
    with open(results_path, "r") as f:
        results = json.load(f)

    config = results.get("config", {})
    history = results.get("history", [])
    test_metrics = results.get("test_metrics", {})
    best_epoch = results.get("best_epoch", 0)

    # Initialize local MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(args.experiment)

    run_name = f"{config.get('model_type', 'GNN').upper()}_offline_kaggle"
    print(f"\nLogging results to local MLflow...")
    print(f"Experiment: {args.experiment}")
    print(f"Run Name  : {run_name}")

    with mlflow.start_run(run_name=run_name) as run:
        # 1. Log hyperparameters
        mlflow.log_params(config)
        mlflow.log_param("best_epoch", best_epoch)
        print("Logged hyperparameters successfully.")

        # 2. Log per-epoch history
        print(f"Logging {len(history)} epochs of metrics...")
        for entry in history:
            epoch = entry.get("epoch", 1)
            metrics_to_log = {k: v for k, v in entry.items() if k != "epoch"}
            mlflow.log_metrics(metrics_to_log, step=epoch)

        # 3. Log final test evaluation metrics
        test_metrics_logged = {f"test_{k}": v for k, v in test_metrics.items()}
        mlflow.log_metrics(test_metrics_logged, step=best_epoch)
        print("Logged test evaluation metrics successfully.")

        # 4. Log local artifacts (model weights and results JSON)
        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(model_path))
        print("Logged model weights and training_results.json as artifacts.")

        print(f"\n✅ Logging complete! Local MLflow Run ID: {run.info.run_id}")
        print(f"Launch the MLflow dashboard locally with: mlflow ui")

if __name__ == "__main__":
    main()
