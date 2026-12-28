# wls_enu.py
import torch, numpy as np
d = [x for x in torch.load("cache_test.pt") if x.has_gt.item()]
w = np.stack([x.rx_pos_wls.numpy() for x in d]); g = np.stack([x.gt_pos.numpy() for x in d])
lat, lon = np.radians(37.35), np.radians(-121.90)
N = [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)]
E = [-np.sin(lon), np.cos(lon), 0]
U = [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
e = np.abs((w-g) @ np.array([N, E, U]).T)
print("mean", e.mean(0).round(2), "median", np.median(e, 0).round(2))