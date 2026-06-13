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

    # Check file existence and attempt smart prefix auto-discovery
    pfa_model_dir = Path("pfa_model")
    results_path = Path(args.results)
    model_path = Path(args.model)

    # 1. Resolve results path
    if not results_path.exists():
        # Search pfa_model for *_training_results.json or training_results.json
        candidate_results = sorted(
            list(pfa_model_dir.glob("*_training_results.json")) +
            list(pfa_model_dir.glob("training_results.json")),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        if candidate_results:
            results_path = candidate_results[0]
            print(f"Auto-discovered results file: {results_path}")
        else:
            raise FileNotFoundError(f"Could not find results file: {args.results}")

    # 2. Resolve model path
    if not model_path.exists():
        # If results file is e.g. gine_training_results.json, try finding gine_best_model.pth or gine_best_model.pt
        prefix = results_path.name.replace("_training_results.json", "")
        if prefix and prefix != "training_results":
            candidates = list(pfa_model_dir.glob(f"{prefix}_best_model.pth")) + \
                         list(pfa_model_dir.glob(f"{prefix}_best_model.pt"))
            if candidates:
                model_path = candidates[0]
                print(f"Prefix-matched model weights: {model_path}")
        
        # If still not resolved, look for generic best_model.pth/pt
        if not model_path.exists() or not model_path.is_file():
            candidates = list(pfa_model_dir.glob("best_model.pth")) + \
                         list(pfa_model_dir.glob("best_model.pt")) + \
                         list(pfa_model_dir.glob("*_best_model.pth")) + \
                         list(pfa_model_dir.glob("*_best_model.pt"))
            if candidates:
                # Pick the most recently modified one
                candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
                model_path = candidates[0]
                print(f"Auto-discovered model weights: {model_path}")
            else:
                # Check for any .pt or .pth
                all_weights = list(pfa_model_dir.glob("*.pt")) + list(pfa_model_dir.glob("*.pth"))
                if all_weights:
                    model_path = all_weights[0]
                    print(f"Model file not found. Using fallback: {model_path}")
                else:
                    raise FileNotFoundError(f"Could not find model weights file in {pfa_model_dir}")

    # Load results
    with open(results_path, "r") as f:
        results = json.load(f)

    config = results.get("config", {})
    history = results.get("history", [])
    test_metrics = results.get("test_metrics", {})
    best_epoch = results.get("best_epoch", 0)

    # Initialize local MLflow with SQLite backend store (to avoid FileStore deprecation errors)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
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
        print(f"Launch the MLflow dashboard locally with: mlflow ui --backend-store-uri sqlite:///mlflow.db")

if __name__ == "__main__":
    main()
