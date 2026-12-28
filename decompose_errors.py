# decompose_errors.py
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from src.models.coupled_model import TightlyCoupledGNNBKF

data = torch.load("cache_test.pt")
drives = {}
for d in data:
    drives.setdefault(d.phone_id.item(), []).append(d)

ckpt  = torch.load("checkpoints_seed42/best_model.pt", map_location="cpu")
cfg   = ckpt.get("config", {})
model = TightlyCoupledGNNBKF(hidden_dim=cfg.get("hidden_dim", 128),
                             n_layers=cfg.get("n_layers", 8))
model.load_state_dict(ckpt["model_state"]); model.eval()

lat, lon = np.radians(37.35), np.radians(-121.90)
N = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
E = np.array([-np.sin(lon), np.cos(lon), 0.0])
U = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])

res = {"wls": [], "model": []}
with torch.no_grad():
    for k in sorted(drives):
        dr = [d for d in drives[k] if d.has_gt.item()]
        model.reset_filter()
        pos32, _ = model(dr, reset_filter=False)
        wls64 = np.stack([d.rx_pos_wls.numpy() for d in dr])      # float64
        gt64  = np.stack([d.gt_pos.numpy() for d in dr])          # float64
        corr  = pos32.numpy().astype(np.float64) \
                - np.stack([d.rx_pos_wls.float().numpy() for d in dr]).astype(np.float64)
        for name, p in [("wls", wls64), ("model", wls64 + corr)]:
            diff = p - gt64
            res[name].append(np.abs(np.stack([diff @ N, diff @ E, diff @ U], 1)))

print(f"{'':8}{'N mean':>9}{'E mean':>9}{'Up mean':>9}{'N med':>9}{'E med':>9}{'Up med':>9}")
for name in ["wls", "model"]:
    a = np.concatenate(res[name])
    print(f"{name:8}" + "".join(f"{v:>9.2f}" for v in
          list(a.mean(0)) + list(np.median(a, 0))))