import sys, os; sys.path.insert(0, ".")
import numpy as np
from gnss_lib_py.navdata.operations import loop_time
from gnss_lib_py.parsers.google_decimeter import AndroidDerived2021, AndroidGroundTruth2021
from src.preprocessing.wls import apply_sagnac_correction, _gt_to_df

d = r"data\raw\train\2021-04-22-US-SJC-1\Pixel4"
der = AndroidDerived2021(os.path.join(d, "Pixel4_derived.csv"))
gt = _gt_to_df(AndroidGroundTruth2021(os.path.join(d, "ground_truth.csv")))
gt_t = gt["millisSinceGpsEpoch"].values
G = gt[["xEcefM", "yEcefM", "zEcefM"]].values
lat, lon = np.radians(gt["latDeg"].values), np.radians(gt["lngDeg"].values)

elev, res, con = [], [], []
for k, (ts, _, s) in enumerate(loop_time(der, "gps_millis", delta_t_decimals=-2)):
    if k % 5: continue
    i = int(np.argmin(np.abs(gt_t - ts)))
    if abs(gt_t[i] - ts) > 1000: continue
    g = lambda c: np.atleast_1d(s[c]).astype(float)
    x, y, z, pr, unc = g("x_sv_m"), g("y_sv_m"), g("z_sv_m"), g("corr_pr_m"), g("raw_pr_sigma_m")
    gid = np.atleast_1d(s["gnss_id"]).astype(str)
    m = np.isfinite(x) & np.isfinite(pr) & (unc > 0) & (unc < 50)
    if m.sum() < 4: continue
    a, b, c = apply_sagnac_correction(x[m], y[m], z[m], pr[m])
    sat = np.stack([a, b, c], 1)
    rng = np.linalg.norm(sat - G[i], axis=1)
    r = pr[m] - rng
    r = r - np.median(r)                      # remove common clock
    up = np.array([np.cos(lat[i])*np.cos(lon[i]), np.cos(lat[i])*np.sin(lon[i]), np.sin(lat[i])])
    el = np.degrees(np.arcsin(((sat - G[i]) / rng[:, None]) @ up))
    elev += list(el); res += list(r); con += list(gid[m])

elev, res, con = np.array(elev), np.array(res), np.array(con)
print("by elevation:   n   median   P10   P90")
for lo, hi in [(-90, 10), (10, 20), (20, 30), (30, 50), (50, 90)]:
    q = res[(elev >= lo) & (elev < hi)]
    if len(q): print(f"{lo:>4}-{hi:<3} {len(q):7d} {np.median(q):8.1f} {np.percentile(q,10):7.1f} {np.percentile(q,90):7.1f}")
print("\nby constellation:")
for c in np.unique(con):
    q = res[con == c]; print(f"{c:<10} {len(q):7d} {np.median(q):8.1f}")