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

names = ["as-is", "undo iono+tropo", "undo iono", "undo tropo", "double iono+tropo"]
R = {n: [] for n in names}; EL = []; chk = []
for k, (ts, _, s) in enumerate(loop_time(der, "gps_millis", delta_t_decimals=-2)):
    if k % 5: continue
    i = int(np.argmin(np.abs(gt_t - ts)))
    if abs(gt_t[i] - ts) > 1000: continue
    g = lambda c: np.atleast_1d(s[c]).astype(float)
    x, y, z, pr, unc = g("x_sv_m"), g("y_sv_m"), g("z_sv_m"), g("corr_pr_m"), g("raw_pr_sigma_m")
    iono, tropo = g("iono_delay_m"), g("tropo_delay_m")
    chk.append(np.nanmax(np.abs(pr - (g("raw_pr_m") + g("b_sv_m")
                                      - g("intersignal_bias_m") - iono - tropo))))
    m = np.isfinite(x) & np.isfinite(pr) & np.isfinite(iono) & np.isfinite(tropo) & (unc > 0) & (unc < 50)
    if m.sum() < 4: continue
    a, b, c = apply_sagnac_correction(x[m], y[m], z[m], pr[m])
    sat = np.stack([a, b, c], 1); rng = np.linalg.norm(sat - G[i], axis=1)
    up = np.array([np.cos(lat[i])*np.cos(lon[i]), np.cos(lat[i])*np.sin(lon[i]), np.sin(lat[i])])
    EL += list(np.degrees(np.arcsin(((sat - G[i]) / rng[:, None]) @ up)))
    v = {"as-is": pr[m], "undo iono+tropo": pr[m] + iono[m] + tropo[m],
         "undo iono": pr[m] + iono[m], "undo tropo": pr[m] + tropo[m],
         "double iono+tropo": pr[m] - iono[m] - tropo[m]}
    for n in names:
        r = v[n] - rng; R[n] += list(r - np.median(r))

print("check |corr_pr - (raw + b_sv - isb - iono - tropo)| max over epochs:", np.nanmax(chk))
EL = np.array(EL); bins = [(-90, 10), (10, 20), (20, 30), (30, 50), (50, 90)]
print(f"{'variant':<20}" + "".join(f"{lo}-{hi}".rjust(9) for lo, hi in bins) + "   spread")
for n in names:
    r = np.array(R[n]); med = [np.median(r[(EL >= lo) & (EL < hi)]) for lo, hi in bins]
    print(f"{n:<20}" + "".join(f"{m:9.1f}" for m in med) + f"{max(med)-min(med):9.1f}")