import sys, os; sys.path.insert(0, ".")
import numpy as np
from src.preprocessing.wls import compute_position_from_path, position_error

base = r"data\raw\train"
drives = ["2021-04-22-US-SJC-1", "2021-04-28-US-MTV-1",
          "2021-01-04-US-RWC-1", "2020-09-04-US-SF-1"]
for dr in drives:
    p = os.path.join(base, dr)
    phone = sorted(x for x in os.listdir(p) if os.path.isdir(os.path.join(p, x)))[0]
    pos_df, gt_df = compute_position_from_path(
        os.path.join(p, phone, f"{phone}_derived.csv"),
        os.path.join(p, phone, "ground_truth.csv"))
    err = position_error(pos_df, gt_df).dropna(subset=["xWlsM", "xEcefM"])
    lat, lon = np.radians(err["latDeg"].values), np.radians(err["lngDeg"].values)
    d = err[["xWlsM", "yWlsM", "zWlsM"]].values - err[["xEcefM", "yEcefM", "zEcefM"]].values
    up = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], 1)
    su = (d * up).sum(1)
    h = gt_df["heightAboveWgs84EllipsoidM"].mean()
    print(f"{dr:<22}{phone:<14} gt_h={h:7.1f}  signed Up med={np.median(su):7.1f}  "
          f"wls_h={h + np.median(su):7.1f}  horiz med={np.median(err['posErrorHorizM']):5.1f}")