import torch, numpy as np
data = [x for x in torch.load("cache_test.pt") if x.has_gt.item()]
lat, lon = np.radians(37.35), np.radians(-121.90)
N = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
E = np.array([-np.sin(lon), np.cos(lon), 0.0])
U = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
print("phone  n    horiz med  mean   Up signed med")
for k in sorted({d.phone_id.item() for d in data}):
    dd = [d for d in data if d.phone_id.item() == k]
    e = np.stack([d.rx_pos_wls.numpy() for d in dd]) - np.stack([d.gt_pos.numpy() for d in dd])
    h = np.hypot(e @ N, e @ E)
    print(f"{k:<6}{len(dd):<6}{np.median(h):8.1f}{h.mean():8.1f}{np.median(e @ U):10.1f}")