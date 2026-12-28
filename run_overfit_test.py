"""
run_overfit_test.py
-------------------
Single-drive overfit test.
Trains AND tests on the same one drive.
If model works: test error should reach < 2 m by epoch 15-20.
If test error stays >> 2 m: bug in features or preprocessing.
"""
import sys, os, random
sys.path.insert(0, ".")

import numpy as np
import torch

from src.train import train

# ── single drive: train and test on the SAME phone ───────────────────────────
single_dir = [r"data\raw\train\2021-04-22-US-SJC-1\Pixel4"]

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

print("=" * 60)
print("OVERFIT TEST: Train = Test = single drive")
print("Expected: test N/E < 2 m by epoch 15-20 if model works")
print("=" * 60)

_, history = train({
    "train_dirs":   single_dir,
    "test_dirs":    single_dir,   # same drive
    "n_epochs":     20,
    "lr":           0.001,
    "weight_decay": 0.0,          # no regularization
    "hidden_dim":   128,
    "n_layers":     8,
    "threshold":    0.5,
    "device":       "cpu",
    "save_dir":     "checkpoints_overfit",
    "log_every":    1,
    "seed":         42,
})

print("\n" + "=" * 60)
print("OVERFIT TEST SUMMARY")
print("=" * 60)
print(f"{'Epoch':>6} {'Loss':>12} {'Train3D':>10} "
      f"{'TestN':>8} {'TestE':>8}")
print("-" * 50)
for h in history:
    print(f"{h['epoch']:>6} "
          f"{h['loss']:>12.4f} "
          f"{h['mean_err_3d']:>10.2f} "
          f"{h.get('north_mean', float('nan')):>8.2f} "
          f"{h.get('east_mean',  float('nan')):>8.2f}")

final = history[-1]
n = final.get("north_mean", float("nan"))
e = final.get("east_mean",  float("nan"))

print(f"\nFinal test error: North={n:.2f} m  East={e:.2f} m")
print()
if n < 2.0 and e < 2.0:
    print("RESULT: PASS - Model CAN memorize one drive")
    print("  -> Problem is generalization (need more/better training data)")
    print("  -> Position augmentation likely to help")
elif n < 5.0 and e < 5.0:
    print("RESULT: PARTIAL - Model partially memorizes")
    print("  -> Possible: loss function issue or BKF suppressing corrections")
    print("  -> Check Kalman gain evolution during training")
else:
    print("RESULT: FAIL - Model CANNOT memorize one drive")
    print("  -> Bug in features, preprocessing, or loss function")
    print("  -> No amount of training data will fix this")
    print("  -> Must fix before any other experiment")