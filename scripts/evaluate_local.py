#!/usr/bin/env python3
"""
Local evaluation script to evaluate GNN model checkpoints on the preprocessed test dataset.
Usage:
    python scripts/evaluate_local.py --model_type gine
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.loader import DataLoader

# Add project root to python path to import train_kaggle
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

try:
    from train_kaggle import DrugGNN, evaluate, CFG, TASK_IDX, REG_IDX, CLF_IDX
except ImportError as e:
    print(f"Error: Could not import train_kaggle module. Details: {e}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Evaluate local GNN checkpoints on test data.")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to specific model checkpoint .pth file")
    parser.add_argument("--model_type", type=str, default=None, choices=["gcn", "gine", "dmpnn"],
                        help="GNN backbone type (gcn, gine, dmpnn)")
    parser.add_argument("--data", type=str, default="preprocessed/test_graphs.pt",
                        help="Path to the test graphs .pt file")
    parser.add_argument("--log_mlflow", action="store_true",
                        help="Log evaluation results to local MLflow tracking server")
    args = parser.parse_args()

    # Determine model type and checkpoint path
    pfa_model_dir = ROOT_DIR / "pfa_model"
    model_type = args.model_type

    if args.model is not None:
        model_path = Path(args.model)
        # Try to infer model_type from filename if not specified
        if model_type is None:
            name_lower = model_path.name.lower()
            if "gcn" in name_lower:
                model_type = "gcn"
            elif "gine" in name_lower:
                model_type = "gine"
            elif "dmpnn" in name_lower:
                model_type = "dmpnn"
    else:
        # Auto-discover based on model_type
        if model_type is None:
            # Look at params.yaml or fallback to GINE
            model_type = CFG.get("model_type", "gine").lower()
        model_path = pfa_model_dir / f"{model_type}_best_model.pth"

    if model_type is None:
        model_type = "gine"

    if not model_path.exists():
        # Try finding generic fallback best_model.pth
        fallback = pfa_model_dir / "best_model.pth"
        if fallback.exists():
            model_path = fallback
            print(f"Specific checkpoint for {model_type} not found. Using fallback: {model_path}")
        else:
            print(f"Error: Model checkpoint file not found at: {model_path}")
            print(f"Please place your model checkpoints inside the 'pfa_model/' directory.")
            sys.exit(1)

    print("\n" + "="*65)
    print(f" Local GNN Model Evaluation: {model_type.upper()}")
    print("="*65)
    print(f"Checkpoint : {model_path}")

    # 1. Load Model
    print("\nInitializing model architecture...")
    model = DrugGNN(
        model_type=model_type,
        atom_dim=CFG["atom_dim"],
        bond_dim=CFG["bond_dim"],
        hidden_dim=CFG["hidden_dim"],
        n_layers=CFG["n_layers"],
        n_tasks=CFG["n_tasks"],
        dropout=CFG["dropout"],
        mlp_hidden=CFG["mlp_hidden"]
    )

    print("Loading model weights...")
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    
    # Handle state dictionary (sometimes stored nested under 'model_state')
    state_dict = state.get("model_state", state) if isinstance(state, dict) else state
    
    # Strip DataParallel 'module.' prefix if present in checkpoint
    clean_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            clean_state_dict[k[7:]] = v
        else:
            clean_state_dict[k] = v

    model.load_state_dict(clean_state_dict)
    
    # Use CPU for local laptop evaluation since it is fast and compatible
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    # 2. Load test data
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT_DIR / data_path

    if not data_path.exists():
        print(f"Error: Preprocessed test graphs not found at: {data_path}")
        print("Please check your DVC setup or make sure preprocessed data is pulled.")
        sys.exit(1)

    print(f"Loading preprocessed test graphs from {data_path}...")
    t0 = time.time()
    test_graphs = torch.load(data_path, weights_only=False)
    print(f"  Loaded {len(test_graphs):,} test graphs in {time.time() - t0:.1f}s")

    # Wrap in PyG DataLoader
    test_loader = DataLoader(
        test_graphs,
        batch_size=CFG["batch_size"] * 2,
        shuffle=False
    )

    # 3. Evaluate
    print("\nRunning evaluation on test set...")
    t_eval = time.time()
    
    # Evaluate returns a dictionary of metrics
    test_metrics = evaluate(
        model, test_loader, device, REG_IDX, CLF_IDX,
        CFG["task_names"], CFG["scaler_stats"]
    )
    print(f"  Completed prediction and scoring in {time.time() - t_eval:.1f}s")

    # 4. Print results table
    print("\n" + "-"*55)
    print(f" {'Task Name':<32} | {'Metric':<8} | {'Value'}")
    print("-"*55)
    for task in CFG["clf_tasks"]:
        val = test_metrics.get(task, "N/A")
        print(f"  {task:<30} | {'ROC-AUC':<8} | {val}")
    for task in CFG["reg_tasks"]:
        val = test_metrics.get(task, "N/A")
        print(f"  {task:<30} | {'RMSE':<8} | {val}")
    print("-"*55)
    print(f"  {'Mean Classification ROC-AUC':<30} | {'Mean':<8} | {test_metrics['mean_auc']:.4f}")
    print(f"  {'Mean Regression RMSE':<30} | {'Mean':<8} | {test_metrics['mean_rmse']:.4f}")
    print("-"*55)

    # 5. Save results locally
    out_results_path = pfa_model_dir / f"{model_type}_test_metrics.json"
    with open(out_results_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\nSaved test metrics summary to: {out_results_path}")

    # 6. Log to MLflow if requested
    if args.log_mlflow:
        try:
            import mlflow
            print("\nLogging local evaluation to MLflow...")
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("pfa_drug_discovery")

            run_name = f"{model_type.upper()}_local_evaluation"
            with mlflow.start_run(run_name=run_name) as run:
                # Log model parameters extracted from the checkpoint state if available
                if isinstance(state, dict) and "cfg" in state:
                    cfg_params = state["cfg"]
                    flat_cfg = {k: v for k, v in cfg_params.items() if not isinstance(v, (dict, list))}
                    mlflow.log_params(flat_cfg)
                
                mlflow.log_param("checkpoint_path", str(model_path.resolve()))
                mlflow.log_param("evaluation_type", "local_test_set")
                
                # Log all metrics (both task-specific and mean metrics)
                mlflow.log_metrics(test_metrics)
                
                # Log the JSON results file as an artifact
                mlflow.log_artifact(str(out_results_path))
                print(f"✅ Logged evaluation to MLflow! Run ID: {run.info.run_id}")
        except Exception as e:
            print(f"Warning: Failed to log to MLflow. Details: {e}")

if __name__ == "__main__":
    main()
