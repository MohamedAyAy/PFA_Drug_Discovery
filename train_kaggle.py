# ═══════════════════════════════════════════════════════════════════════════════
#  PFA Drug Discovery · Phase 2: Model Training
#  Author : ACHAKOURI Mohamed · 2IA · ENSIAS
#  Target : Kaggle · GPU T4 x2  (16 GB VRAM × 2 = 32 GB total)
#  Backend: PyTorch + PyTorch Geometric
# ═══════════════════════════════════════════════════════════════════════════════

# ── 0. Install missing packages ───────────────────────────────────────────────
import subprocess, sys

for pkg in ["torch-geometric", "mlflow", "pyyaml"]:
    subprocess.run([sys.executable, "-m", "pip", "install", pkg, "-q"],
                   capture_output=True)

# ── 1. Imports ────────────────────────────────────────────────────────────────
import os, json, pickle, time, warnings, gc
from pathlib import Path
from collections import defaultdict
import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

import torch_geometric
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GINEConv, GCNConv, global_mean_pool, global_max_pool,
    BatchNorm
)
# Fallback for scatter in case of different PyG versions
try:
    from torch_geometric.utils import scatter
except ImportError:
    from torch_scatter import scatter

from sklearn.metrics import roc_auc_score, mean_squared_error
import mlflow

warnings.filterwarnings("ignore")
print(f"PyTorch       : {torch.__version__}")
print(f"PyG           : {torch_geometric.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count     : {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# ── 2. Kaggle Cell Hyperparameters Override ───────────────────────────────────
# If running on Kaggle, edit these values directly in your notebook cell:
KAGGLE_HYPERPARAMS = {
    "model_type"   : "gine",         # Options: "gcn", "gine", or "dmpnn"
    "hidden_dim"   : 256,
    "n_layers"     : 4,
    "dropout"      : 0.20,
    "mlp_hidden"   : 256,
    "batch_size"   : 128,
    "epochs"       : 60,
    "lr"           : 3e-4,
    "weight_decay" : 1e-5,
    "patience"     : 10,
    "grad_clip"    : 1.0,
    "reg_weight"   : 1.0,
    "clf_weight"   : 1.0,
}

# ── 3. Load DVC / local params.yaml ───────────────────────────────────────────
try:
    with open("params.yaml", "r") as f:
        local_params = yaml.safe_load(f)
    print("Successfully loaded configuration from params.yaml")
except Exception as e:
    print("params.yaml not found. Using Kaggle cell overrides (KAGGLE_HYPERPARAMS).")
    local_params = KAGGLE_HYPERPARAMS

# ── 4. Config ─────────────────────────────────────────────────────────────────
CFG = {
    # Paths (Kaggle input)
    "data_dir"     : "/kaggle/input/datasets/mohamedachakouri/preprocessed-pfa-data",
    "output_dir"   : "/kaggle/working",

    # Architecture selection
    "model_type"   : local_params.get("model_type", "gine"),  # "gcn", "gine", or "dmpnn"
    "atom_dim"     : 50,
    "bond_dim"     : 12,
    "n_tasks"      : 11,
    "hidden_dim"   : local_params.get("hidden_dim", 256),
    "n_layers"     : local_params.get("n_layers", 4),
    "dropout"      : local_params.get("dropout", 0.20),
    "mlp_hidden"   : local_params.get("mlp_hidden", 256),

    # Training
    "batch_size"   : local_params.get("batch_size", 128),
    "epochs"       : local_params.get("epochs", 60),
    "lr"           : float(local_params.get("lr", 3e-4)),
    "weight_decay" : float(local_params.get("weight_decay", 1e-5)),
    "patience"     : local_params.get("patience", 10),
    "grad_clip"    : local_params.get("grad_clip", 1.0),
    "num_workers"  : 2,
    "reg_weight"   : float(local_params.get("reg_weight", 1.0)),
    "clf_weight"   : float(local_params.get("clf_weight", 1.0)),

    # Tasks
    "task_names"   : [
        "solubility", "lipophilicity", "bioavailability",
        "bbb", "cyp1a2", "cyp2c9", "cyp2c19",
        "cyp2d6", "cyp3a4", "herg", "ld50"
    ],
    "reg_tasks"    : ["solubility", "lipophilicity", "ld50"],
    "clf_tasks"    : [
        "bioavailability", "bbb", "cyp1a2", "cyp2c9",
        "cyp2c19", "cyp2d6", "cyp3a4", "herg"
    ],
    # Scaler stats (from preprocessing metadata.json)
    "scaler_stats" : {
        "solubility"   : {"mean": -2.636, "std": 2.211},
        "lipophilicity": {"mean":  2.148, "std": 1.208},
        "ld50"         : {"mean":  2.470, "std": 0.927},
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Task indices in y-vector
TASK_IDX = {name: i for i, name in enumerate(CFG["task_names"])}
REG_IDX  = [TASK_IDX[t] for t in CFG["reg_tasks"]]
CLF_IDX  = [TASK_IDX[t] for t in CFG["clf_tasks"]]

# ── 4. Data Loading ───────────────────────────────────────────────────────────
OUT_DIR  = Path(CFG["output_dir"])

def get_dataloaders(cfg):
    data_dir = Path(cfg["data_dir"])
    if not data_dir.exists():
        alternative_paths = [
            Path("/kaggle/input/preprocessed_pfa-data"),
            Path("/kaggle/input/preprocessed-pfa-data"),
            Path("preprocessed"),
        ]
        for alt in alternative_paths:
            if alt.exists():
                print(f"data_dir '{data_dir}' not found. Using alternative: '{alt}'")
                data_dir = alt
                break
    
    print(f"\nLoading preprocessed graphs from {data_dir} …")
    t0 = time.time()
    train_graphs = torch.load(data_dir / "train_graphs.pt", weights_only=False)
    valid_graphs = torch.load(data_dir / "valid_graphs.pt", weights_only=False)
    test_graphs  = torch.load(data_dir / "test_graphs.pt",  weights_only=False)
    print(f"  Train: {len(train_graphs):,}  |  Val: {len(valid_graphs):,}  |  Test: {len(test_graphs):,}")
    print(f"  Loaded in {time.time()-t0:.1f}s")

    # Free RAM immediately – we only need the list objects, not raw tensors on CPU
    gc.collect()

    train_loader = DataLoader(
        train_graphs, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(
        valid_graphs, batch_size=cfg["batch_size"] * 2, shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_graphs, batch_size=cfg["batch_size"] * 2, shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True
    )
    print(f"  Batches → Train: {len(train_loader)}  Val: {len(val_loader)}  Test: {len(test_loader)}")
    return train_loader, val_loader, test_loader


# ── 5. Model Architecture Backbones ───────────────────────────────────────────

class GCNBackbone(nn.Module):
    """
    Standard Node-based GCN baseline. Ignores edge features.
    """
    def __init__(self, atom_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        h = self.input_proj(x)
        for conv, bn in zip(self.convs, self.bns):
            h_new = conv(h, edge_index)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new  # Residual connection
        return h


class NodeMLP(nn.Sequential):
    """Node-update MLP inside each GINEConv."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )


class GINEBackbone(nn.Module):
    """
    GINE message-passing layers (incorporating edge features).
    """
    def __init__(self, atom_dim: int, bond_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        for _ in range(n_layers):
            node_mlp = NodeMLP(hidden_dim, hidden_dim)
            conv = GINEConv(nn=node_mlp, edge_dim=bond_dim, train_eps=True)
            self.convs.append(conv)
            self.bns.append(BatchNorm(hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch):
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr
        h = self.input_proj(x)
        for conv, bn in zip(self.convs, self.bns):
            h_new = conv(h, edge_index, edge_attr)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new  # Residual connection
        return h


class DMPNNBackbone(nn.Module):
    """
    Custom Directed Message Passing (D-MPNN) backbone modeled after Chemprop.
    Passes messages along directed edges to prevent feedback loops.
    """
    def __init__(self, atom_dim: int, bond_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers    = n_layers

        # Project concatenated (source atom + bond) features
        self.edge_init = nn.Sequential(
            nn.Linear(atom_dim + bond_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Message updates layer
        self.msg_update = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Final node representation initializer
        self.node_init = nn.Sequential(
            nn.Linear(atom_dim + hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, batch):
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)

        if num_edges == 0:
            return torch.zeros((num_nodes, self.hidden_dim), device=x.device)

        row, col = edge_index  # row: source, col: target

        # Initial edge states: h_e^0 = init([x_row || e_attr])
        x_row = x[row]
        edge_input = torch.cat([x_row, edge_attr], dim=-1)
        h_edge_0 = self.edge_init(edge_input)
        h_edge = h_edge_0

        # Precompute reverse edge index: e ^ 1
        reverse_idx = torch.arange(num_edges, device=x.device) ^ 1

        # Message passing layers
        for _ in range(self.n_layers):
            # node_sum[u] is the sum of edge messages ending at node u
            node_sum = scatter(h_edge, col, dim=0, dim_size=num_nodes, reduce="sum")
            # For edge e = row -> col, incoming message is sum at row minus reverse edge state (feedback loop avoidance)
            m_edge = node_sum[row] - h_edge[reverse_idx]
            # Update edge state
            h_edge = torch.relu(h_edge_0 + self.msg_update(m_edge))

        # Aggregate final edge states ending at each node u
        m_node = scatter(h_edge, col, dim=0, dim_size=num_nodes, reduce="sum")

        # Combine original node features with aggregated edge states
        node_features = torch.cat([x, m_node], dim=-1)
        h_node = self.node_init(node_features)
        return h_node


class TaskHead(nn.Module):
    """Single MLP head for one ADMET task."""
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 1, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DrugGNN(nn.Module):
    """
    Multi-task Graph Neural Network supporting GCN, GINE, and D-MPNN backbones.
    """
    def __init__(
        self,
        model_type: str   = "gine",
        atom_dim:   int   = 50,
        bond_dim:   int   = 12,
        hidden_dim: int   = 256,
        n_layers:   int   = 4,
        n_tasks:    int   = 11,
        dropout:    float = 0.20,
        mlp_hidden: int   = 256,
    ):
        super().__init__()
        self.model_type = model_type.lower()

        if self.model_type == "gcn":
            self.backbone = GCNBackbone(atom_dim, hidden_dim, n_layers, dropout)
        elif self.model_type == "gine":
            self.backbone = GINEBackbone(atom_dim, bond_dim, hidden_dim, n_layers, dropout)
        elif self.model_type == "dmpnn":
            self.backbone = DMPNNBackbone(atom_dim, bond_dim, hidden_dim, n_layers, dropout)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        readout_dim = hidden_dim * 2  # concat(mean, max)

        self.heads = nn.ModuleList([
            TaskHead(readout_dim, mlp_hidden, out_dim=1, dropout=dropout)
            for _ in range(n_tasks)
        ])

    def forward(self, batch):
        # Pass through backbone
        h = self.backbone(batch)

        # Readout: mean + max concatenated
        h_mean = global_mean_pool(h, batch.batch)
        h_max  = global_max_pool(h,  batch.batch)
        z = torch.cat([h_mean, h_max], dim=-1)

        # Task predictions
        preds = torch.stack([head(z) for head in self.heads], dim=1)  # [B, n_tasks]
        return preds


# ── 5. Masked Multi-Task Loss ─────────────────────────────────────────────────
def masked_multitask_loss(
    preds:  torch.Tensor,   # [B, n_tasks]
    targets: torch.Tensor,  # [B, n_tasks]
    masks:  torch.Tensor,   # [B, n_tasks]  bool
    reg_idx: list[int],
    clf_idx: list[int],
    reg_weight: float = 1.0,
    clf_weight: float = 1.0,
) -> torch.Tensor:
    """
    Computes the masked multi-task loss:
      - BCE for classification tasks
      - MSE for regression tasks
    Only entries where mask == True are penalized.
    """
    total_loss = torch.tensor(0.0, device=preds.device, requires_grad=True)
    n_active   = 0

    # Classification (BCE)
    for t in clf_idx:
        m = masks[:, t]
        if m.sum() == 0:
            continue
        p = preds[m, t]
        y = targets[m, t]
        loss = F.binary_cross_entropy_with_logits(p, y)
        total_loss = total_loss + clf_weight * loss
        n_active += 1

    # Regression (MSE on standardized labels)
    for t in reg_idx:
        m = masks[:, t]
        if m.sum() == 0:
            continue
        p = preds[m, t]
        y = targets[m, t]
        loss = F.mse_loss(p, y)
        total_loss = total_loss + reg_weight * loss
        n_active += 1

    return total_loss / max(n_active, 1)


# ── 6. Evaluation ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device, reg_idx, clf_idx, task_names, scaler_stats):
    """
    Returns a dict with per-task ROC-AUC (clf) or RMSE (reg),
    plus aggregate mean_auc and mean_rmse.
    """
    model.eval()

    all_preds  = []
    all_targets = []
    all_masks  = []

    for batch in loader:
        batch = batch.to(device)
        preds = model(batch)
        if hasattr(preds, "module"):          # DataParallel unwrap
            preds = preds
        # Reshape y and mask from [B*n_tasks] → [B, n_tasks]
        B = batch.num_graphs
        y    = batch.y.view(B, -1)
        mask = batch.mask.view(B, -1)

        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())
        all_masks.append(mask.cpu())

    all_preds   = torch.cat(all_preds,   dim=0).numpy()   # [N, 11]
    all_targets = torch.cat(all_targets, dim=0).numpy()
    all_masks   = torch.cat(all_masks,   dim=0).numpy()

    metrics = {}
    aucs, rmses = [], []

    # Classification tasks → ROC-AUC
    for t in clf_idx:
        m = all_masks[:, t].astype(bool)
        if m.sum() < 10:
            continue
        probs = torch.sigmoid(torch.tensor(all_preds[m, t])).numpy()
        y_true = all_targets[m, t]
        if len(np.unique(y_true)) < 2:
            continue
        auc = roc_auc_score(y_true, probs)
        metrics[task_names[t]] = round(auc, 4)
        aucs.append(auc)

    # Regression tasks → RMSE in original units
    for t in reg_idx:
        m = all_masks[:, t].astype(bool)
        if m.sum() < 10:
            continue
        name  = task_names[t]
        mean_ = scaler_stats[name]["mean"]
        std_  = scaler_stats[name]["std"]
        y_hat = all_preds[m, t] * std_ + mean_   # inverse-transform
        y_true = all_targets[m, t] * std_ + mean_
        rmse  = np.sqrt(mean_squared_error(y_true, y_hat))
        metrics[name] = round(rmse, 4)
        rmses.append(rmse)

    metrics["mean_auc"]  = round(float(np.mean(aucs)),  4) if aucs  else 0.0
    metrics["mean_rmse"] = round(float(np.mean(rmses)), 4) if rmses else 0.0
    return metrics


# ── 7. Training Loop ──────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, device, reg_idx, clf_idx, grad_clip):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        B = batch.num_graphs
        y    = batch.y.view(B, -1)
        mask = batch.mask.view(B, -1)

        optimizer.zero_grad()
        preds = model(batch)                  # [B, 11]

        loss = masked_multitask_loss(
            preds, y, mask,
            reg_idx=reg_idx,
            clf_idx=clf_idx,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ── 8. Main ───────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print(" PFA Drug Discovery – Multi-Task GNN Training")
    print("="*65)

    # ── Load Dataloaders ──────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(CFG)

    # ── Build model ───────────────────────────────────────────────────────────
    model = DrugGNN(
        model_type = CFG["model_type"],
        atom_dim   = CFG["atom_dim"],
        bond_dim   = CFG["bond_dim"],
        hidden_dim = CFG["hidden_dim"],
        n_layers   = CFG["n_layers"],
        n_tasks    = CFG["n_tasks"],
        dropout    = CFG["dropout"],
        mlp_hidden = CFG["mlp_hidden"],
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters : {n_params:,}")

    # ── Multi-GPU: DataParallel for T4 x2 ────────────────────────────────────
    model = model.to(DEVICE)
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # ── Optimizer & Scheduler ─────────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr           = CFG["lr"],
        weight_decay = CFG["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6, verbose=True
    )

    # ── MLflow experiment tracking ────────────────────────────────────────────
    mlflow.set_tracking_uri(str(OUT_DIR / "mlruns"))
    mlflow.set_experiment("pfa_drug_discovery")

    with mlflow.start_run(run_name=f"{CFG['model_type'].upper()}_multitask") as run:
        # Log hyperparameters
        mlflow.log_params({
            "model_type" : CFG["model_type"],
            "hidden_dim" : CFG["hidden_dim"],
            "n_layers"   : CFG["n_layers"],
            "dropout"    : CFG["dropout"],
            "batch_size" : CFG["batch_size"],
            "lr"         : CFG["lr"],
            "weight_decay": CFG["weight_decay"],
            "epochs"     : CFG["epochs"],
        })

        print(f"\nMLflow run id: {run.info.run_id}")
        print("-"*65)

        best_val_loss = float("inf")
        patience_ctr  = 0
        history       = []

        for epoch in range(1, CFG["epochs"] + 1):
            t_start = time.time()

            # Train
            train_loss = train_one_epoch(
                model, train_loader, optimizer, DEVICE, REG_IDX, CLF_IDX, CFG["grad_clip"]
            )

            # Validate
            val_metrics = evaluate(
                model, val_loader, DEVICE, REG_IDX, CLF_IDX,
                CFG["task_names"], CFG["scaler_stats"]
            )
            # Use a composite val loss for scheduler / early stop
            # lower RMSE + higher AUC → better → encode as single minimisation target
            composite_val = val_metrics["mean_rmse"] - val_metrics["mean_auc"]

            scheduler.step(composite_val)

            elapsed = time.time() - t_start

            # Logging
            log = {
                "epoch"      : epoch,
                "train_loss" : round(train_loss, 5),
                "val_auc"    : val_metrics["mean_auc"],
                "val_rmse"   : val_metrics["mean_rmse"],
                "lr"         : optimizer.param_groups[0]["lr"],
            }
            log.update({f"val_{k}": v for k, v in val_metrics.items()
                        if k not in ("mean_auc", "mean_rmse")})
            history.append(log)

            mlflow.log_metrics(
                {k: v for k, v in log.items() if isinstance(v, (int, float))},
                step=epoch
            )

            print(f"Ep {epoch:03d}/{CFG['epochs']:03d} | "
                  f"Loss {train_loss:.4f} | "
                  f"AUC {val_metrics['mean_auc']:.4f} | "
                  f"RMSE {val_metrics['mean_rmse']:.4f} | "
                  f"{elapsed:.1f}s")

            # ── Checkpoint ────────────────────────────────────────────────────
            if composite_val < best_val_loss:
                best_val_loss = composite_val
                patience_ctr  = 0
                ckpt_path = OUT_DIR / "best_model.pth"
                torch.save({
                    "epoch"     : epoch,
                    "model_state": (model.module.state_dict()
                                    if isinstance(model, nn.DataParallel)
                                    else model.state_dict()),
                    "optimizer" : optimizer.state_dict(),
                    "metrics"   : val_metrics,
                    "cfg"       : CFG,
                }, ckpt_path)
                print(f"         ✅ Saved best checkpoint  (val_composite={best_val_loss:.4f})")
            else:
                patience_ctr += 1
                if patience_ctr >= CFG["patience"]:
                    print(f"\nEarly stopping triggered after {epoch} epochs.")
                    break

        # ── Final test evaluation ─────────────────────────────────────────────
        print("\n" + "="*65)
        print(" Final Test Evaluation")
        print("="*65)

        # Load best weights
        best_state = torch.load(OUT_DIR / "best_model.pth", weights_only=False)
        core_model = model.module if isinstance(model, nn.DataParallel) else model
        core_model.load_state_dict(best_state["model_state"])

        test_metrics = evaluate(
            model, test_loader, DEVICE, REG_IDX, CLF_IDX,
            CFG["task_names"], CFG["scaler_stats"]
        )

        print(f"\n{'Task':<30} {'Metric':<10} {'Value'}")
        print("-"*50)
        for task in CFG["clf_tasks"]:
            val_ = test_metrics.get(task, "N/A")
            print(f"  {task:<28} {'ROC-AUC':<10} {val_}")
        for task in CFG["reg_tasks"]:
            val_ = test_metrics.get(task, "N/A")
            print(f"  {task:<28} {'RMSE':<10} {val_}")
        print("-"*50)
        print(f"  {'Mean AUC':<28} {'':10} {test_metrics['mean_auc']}")
        print(f"  {'Mean RMSE':<28} {'':10} {test_metrics['mean_rmse']}")

        mlflow.log_metrics(
            {f"test_{k}": v for k, v in test_metrics.items()},
            step=best_state["epoch"]
        )

        # ── Save training history ─────────────────────────────────────────────
        history_path = OUT_DIR / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)
        mlflow.log_artifact(str(history_path))
        mlflow.log_artifact(str(OUT_DIR / "best_model.pth"))

        print(f"\n📁 Artifacts saved to: {OUT_DIR}")
        print(f"   best_model.pth       → download and place in preprocessed/")
        print(f"   training_history.json → metrics per epoch")
        print(f"   mlruns/              → MLflow experiment data")


if __name__ == "__main__":
    main()
