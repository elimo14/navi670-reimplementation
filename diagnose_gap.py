"""
diagnose_gap.py
---------------
Diagnoses the gap between our results and the paper.

Three analyses:
  A. Per-epoch error distribution — count diverged sequences,
     compute trimmed mean with and without outliers
  B. KF-only baseline — paper reports ~4.6 m N / 5.9 m E
     If ours is much worse, problem is upstream of GNN
  C. Per-device breakdown matching paper's Table 8 exactly

Run from project root:
    python diagnose_gap.py
"""
import sys, json, os
sys.path.insert(0, ".")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.train_config import get_phone_dirs, TEST_DRIVES
from src.graph.dataset import GNSSGraphDataset
from src.train import dataset_to_drives, ecef_error_to_horizontal
from src.models.coupled_model import TightlyCoupledGNNBKF

REF_LAT, REF_LON = 37.35, -121.90
CKPT = "checkpoints_seed42/best_model.pt"
os.makedirs("results/diagnosis", exist_ok=True)


# ═══════════════════════════════════════════════════════════════
#  Load model
# ═══════════════════════════════════════════════════════════════
def load_model(ckpt_path):
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    cfg   = ckpt.get("config", {})
    model = TightlyCoupledGNNBKF(
        in_dim          = 6,
        hidden_dim      = cfg.get("hidden_dim", 128),
        n_layers        = cfg.get("n_layers", 8),
        use_dynamic_cov = cfg.get("use_dynamic_cov", False),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded: {ckpt_path}  (epoch {ckpt.get('epoch','?')})")
    return model


# ═══════════════════════════════════════════════════════════════
#  Collect per-epoch errors for ALL test phones
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_all_errors(model, test_drives, test_dirs):
    """
    Returns list of dicts, one per epoch with ground truth.
    Each dict: phone_name, drive_name, epoch_ms, north_m, east_m, horiz_m
    """
    all_errors = []

    for drive, phone_dir in zip(test_drives, test_dirs):
        phone_name = os.path.basename(phone_dir)
        drive_name = os.path.basename(os.path.dirname(phone_dir))

        model.reset_filter()
        positions, _ = model(drive, reset_filter=False)

        for i, d in enumerate(drive):
            if not d.has_gt.item():
                continue
            gt  = d.gt_pos.float()
            n, e, h = ecef_error_to_horizontal(
                positions[i], gt, REF_LAT, REF_LON
            )
            all_errors.append({
                "phone":    phone_name,
                "drive":    drive_name,
                "epoch_ms": d.epoch_ms.item(),
                "north_m":  n,
                "east_m":   e,
                "horiz_m":  h,
            })

    return all_errors


# ═══════════════════════════════════════════════════════════════
#  Analysis A: Divergence diagnosis
# ═══════════════════════════════════════════════════════════════
def analyse_divergence(all_errors):
    north = np.array([e["north_m"] for e in all_errors])
    east  = np.array([e["east_m"]  for e in all_errors])
    horiz = np.array([e["horiz_m"] for e in all_errors])
    n_total = len(north)

    print(f"\n{'='*60}")
    print("ANALYSIS A: Error distribution and divergence")
    print(f"{'='*60}")
    print(f"Total epochs with GT: {n_total}")
    print(f"\nFull distribution:")
    print(f"  {'Metric':<15} {'Mean':>8} {'Median':>8} "
          f"{'P75':>8} {'P90':>8} {'P95':>8} {'Max':>10}")
    print(f"  {'-'*65}")
    for name, arr in [("North (m)", north), ("East (m)", east),
                       ("Horiz (m)", horiz)]:
        print(f"  {name:<15} "
              f"{np.mean(arr):>8.2f} {np.median(arr):>8.2f} "
              f"{np.percentile(arr,75):>8.2f} "
              f"{np.percentile(arr,90):>8.2f} "
              f"{np.percentile(arr,95):>8.2f} "
              f"{np.max(arr):>10.2f}")

    # ── count diverged epochs ─────────────────────────────────────────────────
    print(f"\nDivergence analysis (North error thresholds):")
    for thresh in [50, 100, 500, 1000, 5000]:
        n_div = (north > thresh).sum()
        pct   = 100 * n_div / n_total
        print(f"  > {thresh:>5} m : {n_div:4d} epochs ({pct:.2f}%)")

    # ── trimmed means ─────────────────────────────────────────────────────────
    print(f"\nTrimmed mean (excluding top X% outliers):")
    print(f"  {'Trim':>8} {'N mean':>9} {'E mean':>9} "
          f"{'N median':>10} {'E median':>10}")
    print(f"  {'-'*50}")
    for trim_pct in [0, 1, 2, 5, 10]:
        thresh_n = np.percentile(north, 100 - trim_pct)
        thresh_e = np.percentile(east,  100 - trim_pct)
        mask = (north <= thresh_n) & (east <= thresh_e)
        n_t  = north[mask]; e_t = east[mask]
        label = f"top {trim_pct}%" if trim_pct > 0 else "no trim"
        print(f"  {label:>8} "
              f"{np.mean(n_t):>9.2f} {np.mean(e_t):>9.2f} "
              f"{np.median(n_t):>10.2f} {np.median(e_t):>10.2f}")

    print(f"\n  Paper: North mean=1.9 m, East mean=1.1 m")
    print(f"  If trimmed mean after removing top 1% ≈ paper → divergence story is real")
    print(f"  If trimmed mean stays >> paper → systematic preprocessing issue")

    # ── CDF plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, arr, label, paper_val in [
        (axes[0], north, "North Error (m)", 1.9),
        (axes[1], east,  "East Error (m)",  1.1),
    ]:
        sorted_arr = np.sort(arr)
        cdf = np.arange(1, len(sorted_arr)+1) / len(sorted_arr)
        ax.plot(sorted_arr, cdf, "b-", lw=1.5, label="Our model")
        ax.axvline(paper_val, color="r", ls="--", lw=1.5,
                   label=f"Paper mean ({paper_val} m)")
        ax.axvline(np.mean(arr), color="b", ls=":", lw=1,
                   label=f"Our mean ({np.mean(arr):.1f} m)")
        ax.set_xlabel(label); ax.set_ylabel("CDF")
        ax.set_xlim(0, min(np.percentile(arr, 95) * 1.5, 200))
        ax.set_title(f"CDF of {label}")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        # mark percentiles
        for p, ls in [(50, "--"), (75, ":"), (90, "-.")]:
            v = np.percentile(arr, p)
            ax.axvline(v, color="gray", ls=ls, lw=0.8, alpha=0.7)
            ax.text(v+1, 0.05+p/300, f"P{p}={v:.1f}m",
                    fontsize=7, color="gray")

    fig.suptitle("Error CDF — Our Reimplementation vs Paper Reference", fontsize=11)
    fig.tight_layout()
    path = "results/diagnosis/error_cdf_diagnosis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Saved: {path}")

    return north, east


# ═══════════════════════════════════════════════════════════════
#  Analysis B: KF-only baseline
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def analyse_kf_only(test_drives, test_dirs):
    """
    KF-only baseline: use WLS position directly (no GNN correction).
    This is the model before any learning — pure Kalman tracking of WLS.
    Paper reports KF-only: ~4.6 m N, ~5.9 m E (Table 6-7).
    """
    print(f"\n{'='*60}")
    print("ANALYSIS B: KF-only baseline (WLS position, no GNN)")
    print(f"{'='*60}")

    from src.models.bkf import LearnedBKF

    all_north, all_east = [], []

    for drive, phone_dir in zip(test_drives, test_dirs):
        phone_name = os.path.basename(phone_dir)
        bkf = LearnedBKF(state_dim=3)
        bkf.reset()

        for d in drive:
            if not d.has_gt.item():
                continue

            # KF-only: use WLS position as the "measurement"
            # No GNN — z_t = [0, 0, 0] (no correction)
            z_t    = torch.zeros(3)
            kf_out = bkf.step(z_t)

            # final position = WLS only (KF adds zero correction)
            wls_pos = d.rx_pos_wls.float()
            gt_pos  = d.gt_pos.float()

            n, e, _ = ecef_error_to_horizontal(
                wls_pos, gt_pos, REF_LAT, REF_LON
            )
            all_north.append(n)
            all_east.append(e)

    n_arr = np.array(all_north)
    e_arr = np.array(all_east)

    print(f"  WLS-only (no KF, no GNN):")
    print(f"    North mean: {n_arr.mean():.2f} m  "
          f"median: {np.median(n_arr):.2f} m")
    print(f"    East  mean: {e_arr.mean():.2f} m  "
          f"median: {np.median(e_arr):.2f} m")
    print(f"\n  Paper KF-only baseline: N=4.6 m, E=5.9 m (Tables 6-7)")
    print(f"\n  Interpretation:")
    if n_arr.mean() < 10:
        print(f"    WLS mean < 10 m -> WLS quality OK, issue is GNN/BKF")
    elif n_arr.mean() < 20:
        print(f"    WLS mean 10-20 m -> WLS slightly weak but GNN can compensate")
    else:
        print(f"    WLS mean > 20 m -> WLS is the bottleneck, "
              f"preprocessing needs fixing")

    return n_arr, e_arr


# ═══════════════════════════════════════════════════════════════
#  Analysis C: Per-device breakdown
# ═══════════════════════════════════════════════════════════════
def analyse_per_device(all_errors):
    print(f"\n{'='*60}")
    print("ANALYSIS C: Per-device error breakdown")
    print(f"{'='*60}")

    # group by phone+drive
    from collections import defaultdict
    groups = defaultdict(lambda: {"north":[], "east":[]})
    for e in all_errors:
        key = f"{e['drive'][-14:]}/{e['phone']}"
        groups[key]["north"].append(e["north_m"])
        groups[key]["east"].append(e["east_m"])

    print(f"\n  {'Device':<42} {'N mean':>8} {'E mean':>8} "
          f"{'N med':>8} {'E med':>8} {'N>100m':>8}")
    print(f"  {'-'*82}")
    for key in sorted(groups.keys()):
        n = np.array(groups[key]["north"])
        e = np.array(groups[key]["east"])
        n_div = (n > 100).sum()
        print(f"  {key:<42} {n.mean():>8.2f} {e.mean():>8.2f} "
              f"{np.median(n):>8.2f} {np.median(e):>8.2f} "
              f"{n_div:>8d}")

    print(f"\n  Paper test devices (Table 8):")
    print(f"  2021-04-02-SJC-1/Pixel4, Pixel5, SamsungS20Ultra, Mi8")
    print(f"  2021-04-26-SVL-2/SamsungS20Ultra, Mi8")
    print(f"  2021-08-04-SJC-1/Pixel4, Pixel5, SamsungS20Ultra")
    print(f"  2021-08-24-SVL-1/Pixel4, Pixel5, SamsungS20Ultra, Mi8")
    print(f"\n  Our test devices:")
    for key in sorted(groups.keys()):
        print(f"    {key}")
    print(f"\n  NOTE: If test devices differ, direct comparison is invalid.")


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # load data
    print("Loading test data...")
    test_dirs    = get_phone_dirs(TEST_DRIVES)
    test_dataset = GNSSGraphDataset(test_dirs, threshold=0.5)
    test_drives  = dataset_to_drives(test_dataset)
    print(f"  {len(test_drives)} phone-drives, {len(test_dataset)} graphs")

    # load model
    model = load_model(CKPT)

    # collect errors
    print("\nCollecting per-epoch errors...")
    all_errors = collect_all_errors(model, test_drives, test_dirs)
    print(f"  {len(all_errors)} epochs with ground truth")

    # run analyses
    north, east = analyse_divergence(all_errors)
    wls_n, wls_e = analyse_kf_only(test_drives, test_dirs)
    analyse_per_device(all_errors)

    # save raw errors for further analysis
    out = {"all_errors": all_errors,
           "summary": {
               "n_epochs": len(all_errors),
               "north_mean": float(north.mean()),
               "east_mean":  float(east.mean()),
               "north_median": float(np.median(north)),
               "east_median":  float(np.median(east)),
               "wls_north_mean": float(wls_n.mean()),
               "wls_east_mean":  float(wls_e.mean()),
           }}
    with open("results/diagnosis/gap_diagnosis.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: results/diagnosis/gap_diagnosis.json")
    print(f"Saved: results/diagnosis/error_cdf_diagnosis.png")