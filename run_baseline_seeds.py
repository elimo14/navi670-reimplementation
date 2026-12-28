"""
run_baseline_seeds.py
---------------------
Runs the baseline GNN+BKF model with 3 different random seeds
to produce mean ± std results for the thesis.

Run from project root:
    python run_baseline_seeds.py
Output:
    baseline_seed_results.json
    baseline_seeds_log.txt  (via Tee-Object)
"""
import sys, json, os
sys.path.insert(0, ".")

import random
import numpy as np
import torch

from configs.train_config import get_phone_dirs, TRAIN_DRIVES, TEST_DRIVES
from src.train import train

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

train_dirs = get_phone_dirs(TRAIN_DRIVES)
test_dirs  = get_phone_dirs(TEST_DRIVES)

print(f"Train phones : {len(train_dirs)}")
print(f"Test  phones : {len(test_dirs)}")

seeds   = [42, 123, 7]
results = []

for seed in seeds:
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"SEED {seed}  ({seeds.index(seed)+1}/{len(seeds)})")
    print(f"{'='*60}")

    save_dir = f"checkpoints_seed{seed}"
    os.makedirs(save_dir, exist_ok=True)

    _, history = train({
        "train_dirs":   train_dirs,
        "test_dirs":    test_dirs,
        "n_epochs":     11,
        "lr":           0.001,
        "weight_decay": 5e-4,
        "hidden_dim":   128,
        "n_layers":     8,
        "threshold":    0.5,
        "device":       "cpu",
        "save_dir":     save_dir,
        "log_every":    1,
        "seed":         seed,
    })

    final = history[-1]
    results.append({
        "seed":          seed,
        "north_mean":    final.get("north_mean",   float("nan")),
        "east_mean":     final.get("east_mean",    float("nan")),
        "north_median":  final.get("north_median", float("nan")),
        "east_median":   final.get("east_median",  float("nan")),
        "loss":          final.get("loss",          float("nan")),
        "err3d":         final.get("mean_err_3d",   float("nan")),
    })

    # save after each seed in case of interruption
    with open("baseline_seed_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSeed {seed} done. Results saved.")

# ── final summary table ───────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("BASELINE RESULTS ACROSS SEEDS")
print(f"{'='*60}")
print(f"{'Seed':>6} {'N mean':>9} {'E mean':>9} "
      f"{'N median':>10} {'E median':>10}")
print("-"*60)
for r in results:
    print(f"{r['seed']:>6} "
          f"{r['north_mean']:>9.2f} "
          f"{r['east_mean']:>9.2f} "
          f"{r['north_median']:>10.2f} "
          f"{r['east_median']:>10.2f}")

# ── mean ± std ────────────────────────────────────────────────────────────────
print(f"\n{'Metric':<20} {'Mean':>8} {'Std':>8}  {'Paper':>8}")
print("-"*48)
paper = {"north_mean":1.9,"east_mean":1.1,
         "north_median":1.8,"east_median":1.1}
for metric in ["north_mean","east_mean","north_median","east_median"]:
    vals = [r[metric] for r in results if not np.isnan(r[metric])]
    if vals:
        print(f"{metric:<20} {np.mean(vals):>8.2f} "
              f"{np.std(vals):>8.2f}   "
              f"{paper[metric]:>8.1f}")

print(f"\nSaved: baseline_seed_results.json")