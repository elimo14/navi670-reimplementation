"""
run_threshold_sweep.py
Threshold sweep with multiple seeds. Graphs are built once and cached;
only edge_index is recomputed per threshold.
Edit THRESHOLDS after looking at the graph-statistics table.
"""
import sys, os, json, random
sys.path.insert(0, ".")
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from configs.train_config import get_phone_dirs, TRAIN_DRIVES, TEST_DRIVES
from src.graph.dataset import GNSSGraphDataset
from src.graph.edge_builder import build_edge_index_fast
from src.models.coupled_model import TightlyCoupledGNNBKF
from src.train import train_one_epoch, evaluate

# ── settings ──────────────────────────────────────────────────────────────────
THRESHOLDS = [-1.01, 0.5, 0.9, 0.95, 0.99, 1.01]
SEEDS      = [42]
N_LAYERS   = 4
N_EPOCHS   = 8
OUT_JSON   = "threshold_sweep_results.json"

def get_data(name, dirs):
    path = f"cache_{name}.pt"
    if os.path.exists(path):
        print(f"Loading cache {path}")
        return torch.load(path)
    lst = GNSSGraphDataset(dirs, threshold=0.5)._data_list
    torch.save(lst, path)
    return lst

def set_threshold(data_list, thr):
    for d in data_list:
        d.edge_index = build_edge_index_fast(
            d.x.numpy(), d.const_id.numpy(), thr)

def to_drives(data_list):
    drives = {}
    for d in data_list:
        drives.setdefault(d.phone_id.item(), []).append(d)
    return [drives[k] for k in sorted(drives)]

train_data = get_data("train", get_phone_dirs(TRAIN_DRIVES))
test_data  = get_data("test",  get_phone_dirs(TEST_DRIVES))
device = torch.device("cpu")
results = []

for thr in THRESHOLDS:
    set_threshold(train_data, thr)
    set_threshold(test_data,  thr)
    train_drives, test_drives = to_drives(train_data), to_drives(test_data)
    n_edges = np.mean([d.edge_index.shape[1] for d in test_data[::50]])

    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        print(f"\n=== thr={thr}  seed={seed}  mean edges={n_edges:.0f} ===")
        model = TightlyCoupledGNNBKF(n_layers=N_LAYERS).to(device)
        opt   = Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
        sched = StepLR(opt, step_size=4, gamma=0.5)
        for ep in range(1, N_EPOCHS + 1):
            tr = train_one_epoch(model, train_drives, opt, device)
            te = evaluate(model, test_drives, device)
            sched.step()
            print(f"  ep{ep:>2} loss={tr['loss']:.2f} "
                  f"N={te['north_mean']:.2f} E={te['east_mean']:.2f}")
        results.append({"thr": thr, "seed": seed, "mean_edges": float(n_edges),
                        **{k: te[k] for k in ["north_mean", "east_mean",
                                              "north_median", "east_median"]}})
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)

print(f"\n{'thr':>6} {'edges':>7} {'N mean':>14} {'E mean':>14} {'N med':>8}")
for thr in THRESHOLDS:
    r = [x for x in results if x["thr"] == thr]
    if r:
        print(f"{thr:>6.2f} {r[0]['mean_edges']:>7.0f} "
              f"{np.mean([x['north_mean'] for x in r]):>8.2f}±{np.std([x['north_mean'] for x in r]):.2f} "
              f"{np.mean([x['east_mean'] for x in r]):>8.2f}±{np.std([x['east_mean'] for x in r]):.2f} "
              f"{np.mean([x['north_median'] for x in r]):>8.2f}")