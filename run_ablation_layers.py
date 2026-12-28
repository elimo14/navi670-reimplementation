"""
run_ablation_layers.py
----------------------
Ablation study: effect of number of GNN layers on positioning accuracy.

The paper uses 8 layers. Anara flagged that 8 SAGEConv layers
on a ~20-node graph may cause over-smoothing (all node embeddings
converge to the same value, losing discriminative power).

We test 4, 6, 8 layers with fixed seed=42.

Run from project root:
    python run_ablation_layers.py
Output:
    ablation_layers_results.json
"""
import sys, json, os
sys.path.insert(0, ".")

import random
import numpy as np
import torch

from configs.train_config import get_phone_dirs, TRAIN_DRIVES, TEST_DRIVES
from src.train import train

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

train_dirs = get_phone_dirs(TRAIN_DRIVES)
test_dirs  = get_phone_dirs(TEST_DRIVES)

print(f"Train phones : {len(train_dirs)}")
print(f"Test  phones : {len(test_dirs)}")
print(f"Fixed seed   : 42")

layer_configs = [4, 6, 8]   # 8 = paper default
results = []

for n_layers in layer_configs:
    set_seed(42)
    print(f"\n{'='*60}")
    print(f"n_layers = {n_layers}  ({layer_configs.index(n_layers)+1}/{len(layer_configs)})")
    print(f"{'='*60}")

    save_dir = f"checkpoints_layers{n_layers}"
    os.makedirs(save_dir, exist_ok=True)

    _, history = train({
        "train_dirs":   train_dirs,
        "test_dirs":    test_dirs,
        "n_epochs":     11,
        "lr":           0.001,
        "weight_decay": 5e-4,
        "hidden_dim":   128,
        "n_layers":     n_layers,      # ← the variable
        "threshold":    0.5,
        "device":       "cpu",
        "save_dir":     save_dir,
        "log_every":    1,
        "seed":         42,
    })

    final = history[-1]
    row = {
        "n_layers":      n_layers,
        "north_mean":    final.get("north_mean",   float("nan")),
        "east_mean":     final.get("east_mean",    float("nan")),
        "north_median":  final.get("north_median", float("nan")),
        "east_median":   final.get("east_median",  float("nan")),
        "loss":          final.get("loss",          float("nan")),
        "err3d":         final.get("mean_err_3d",   float("nan")),
    }
    results.append(row)
    print(f"\nn_layers={n_layers}: "
          f"N={row['north_mean']:.2f} m  "
          f"E={row['east_mean']:.2f} m  "
          f"N_med={row['north_median']:.2f} m")

    # save after each run
    with open("ablation_layers_results.json", "w") as f:
        json.dump(results, f, indent=2)

# ── summary table ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("ABLATION: Number of GNN Layers (seed=42)")
print(f"{'='*60}")
print(f"{'Layers':>7} {'N mean':>9} {'E mean':>9} "
      f"{'N median':>10} {'E median':>10} {'Train 3D':>10}")
print("-"*60)
for r in results:
    marker = " <- paper" if r["n_layers"] == 8 else ""
    print(f"{r['n_layers']:>7} "
          f"{r['north_mean']:>9.2f} "
          f"{r['east_mean']:>9.2f} "
          f"{r['north_median']:>10.2f} "
          f"{r['east_median']:>10.2f} "
          f"{r['err3d']:>10.2f}"
          f"{marker}")

print(f"\nSaved: ablation_layers_results.json")