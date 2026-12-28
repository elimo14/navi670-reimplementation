"""
wls.py
------
Weighted Least Squares (WLS) GNSS positioning with two key improvements
over the previous gnss_lib_py version:

  1. Sagnac / Earth-rotation correction (Kaggle baseline notebook)
     The satellite positions in the derived CSV are in ECEF at the
     signal EMISSION time. While the signal travels ~67 ms, the Earth
     rotates by omega_e * 0.067 ≈ 0.00048 rad. At satellite altitude
     (~26 000 km), ignoring this rotation causes ~12 m of error per
     satellite, and can push WLS positions 50-200 m from the truth.

     Fix: rotate each satellite's x/y position by the angle the Earth
     turns during the signal flight time before calling the WLS solver.

  2. Warm-start across epochs (Kaggle simple_pipeline)
     Restarting the iterative WLS from [0,0,0,0] each epoch is slow
     and can converge to a wrong local minimum. Using the previous
     epoch's solution as the initial guess dramatically improves
     convergence speed and accuracy.

Reference:
  kaggle.com/c/google-smartphone-decimeter-challenge
  notebooks: gsdc-reproducing-baseline-wls-on-one-measurement
             least-squares-solution-from-gnss-derived-data
"""
"""wls.py - Sagnac-corrected, warm-start WLS with correct per-satellite dedup."""
import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple

from gnss_lib_py.navdata.operations import loop_time
from gnss_lib_py.parsers.google_decimeter import (
    AndroidDerived2021, AndroidGroundTruth2021)

OMEGA_E     = 7.2921151467e-5
LIGHT_SPEED = 299_792_458
MIN_SATS    = 4
ELEV_MASK_DEG = 15.0

def apply_sagnac_correction(sat_x, sat_y, sat_z, corr_pr):
    angle = OMEGA_E * corr_pr / LIGHT_SPEED
    c, s = np.cos(angle), np.sin(angle)
    return c * sat_x + s * sat_y, -s * sat_x + c * sat_y, sat_z

def iterative_wls(sat_pos, pseudoranges, weights, x0=None, groups=None,
                  max_iter=15, tol=1e-3):
    n = len(pseudoranges)
    if groups is None or len(np.unique(groups)) + 3 > n:
        groups = np.zeros(n, dtype=int)
    _, gi = np.unique(groups, return_inverse=True)
    K, dim = gi.max() + 1, 3 + gi.max() + 1
    if n < max(MIN_SATS, dim):
        return np.full(4, np.nan), np.nan
    x = np.zeros(dim)
    if x0 is not None:
        x[:3] = x0[:3]; x[3:] = x0[3]
    W = np.diag(weights.astype(float))
    for _ in range(max_iter):
        diff = sat_pos - x[:3]
        ranges = np.maximum(np.linalg.norm(diff, axis=1), 1.0)
        dp = pseudoranges - ranges - x[3 + gi]
        G = np.zeros((n, dim))
        G[:, :3] = -diff / ranges[:, None]
        G[np.arange(n), 3 + gi] = 1.0
        try:
            GtW = G.T @ W
            dx = np.linalg.solve(GtW @ G, GtW @ dp)
        except np.linalg.LinAlgError:
            break
        x += dx
        if np.linalg.norm(dx[:3]) < tol:
            break
    ranges = np.linalg.norm(sat_pos - x[:3], axis=1)
    return x, float(np.mean(np.abs(pseudoranges - ranges - x[3 + gi])))


def _nan_row(timestamp):
    return {"millisSinceGpsEpoch": timestamp, "xWlsM": np.nan, "yWlsM": np.nan,
            "zWlsM": np.nan, "cdtM": np.nan, "n_sats_used": 0}


def compute_position_from_path(derived_csv_path, ground_truth_path):
    derived = AndroidDerived2021(derived_csv_path)
    gt      = AndroidGroundTruth2021(ground_truth_path)
    records, x_prev, epoch_count = [], None, 0

    for timestamp, _, subset in loop_time(derived, "gps_millis",
                                          delta_t_decimals=-2):
        ts = int(timestamp)
        try:
            sat_x   = np.atleast_1d(subset["x_sv_m"]).astype(float)
            sat_y   = np.atleast_1d(subset["y_sv_m"]).astype(float)
            sat_z   = np.atleast_1d(subset["z_sv_m"]).astype(float)
            corr_pr = np.atleast_1d(subset["corr_pr_m"]).astype(float)
            pr_unc  = np.atleast_1d(subset["raw_pr_sigma_m"]).astype(float)
            try:
                sv_ids   = np.atleast_1d(subset["sv_id"]).astype(str)
                gnss_ids = np.atleast_1d(subset["gnss_id"]).astype(str)
            except Exception:
                sv_ids = gnss_ids = None
        except Exception:
            records.append(_nan_row(ts)); epoch_count += 1; continue

        # 1) validity + quality mask (one combined boolean)
        keep = (np.isfinite(corr_pr) & np.isfinite(sat_x) & np.isfinite(sat_y)
                & np.isfinite(sat_z) & (pr_unc > 0))
        if (keep & (pr_unc < 50.0)).sum() >= MIN_SATS:
            keep &= pr_unc < 50.0
        if keep.sum() < MIN_SATS:
            records.append(_nan_row(ts)); x_prev = None
            epoch_count += 1; continue
        sat_x, sat_y, sat_z = sat_x[keep], sat_y[keep], sat_z[keep]
        corr_pr, pr_unc = corr_pr[keep], pr_unc[keep]


        grp = gnss_ids[keep] if sv_ids is not None else None


        # 2) one signal per physical satellite: keep lowest-uncertainty one
        if sv_ids is not None:
            keys  = np.char.add(np.char.add(gnss_ids[keep], "_"), sv_ids[keep])
            order = np.argsort(pr_unc)
            _, first = np.unique(keys[order], return_index=True)
            sel = order[first]
            grp = grp[sel]
            sat_x, sat_y, sat_z = sat_x[sel], sat_y[sel], sat_z[sel]
            corr_pr, pr_unc = corr_pr[sel], pr_unc[sel]




        if len(corr_pr) < MIN_SATS:
            records.append(_nan_row(ts)); x_prev = None
            epoch_count += 1; continue

        # 3) Sagnac + WLS (warm start)
        sx, sy, sz = apply_sagnac_correction(sat_x, sat_y, sat_z, corr_pr)
        sat_pos = np.stack([sx, sy, sz], axis=1)
        weights = 1.0 / np.clip(pr_unc, 1e-3, None)

        try:
            x_hat, _ = iterative_wls(sat_pos, corr_pr, weights, x0=x_prev, groups=None)
            # pass 2: elevation mask + elevation weights, using the pass-1 position
            if np.isfinite(x_hat).all() and np.linalg.norm(x_hat[:3]) > 1e3:
                los = sat_pos - x_hat[:3]
                rng = np.linalg.norm(los, axis=1)
                up  = x_hat[:3] / np.linalg.norm(x_hat[:3])
                el  = np.arcsin(np.clip((los / rng[:, None]) @ up, -1, 1))
                m2  = el >= np.radians(ELEV_MASK_DEG)
                if m2.sum() >= 6:
                    w2 = np.sin(el[m2]) ** 2 / np.clip(pr_unc[m2], 1e-3, None)
                    x_hat, _ = iterative_wls(sat_pos[m2], corr_pr[m2], w2,
                                             x0=x_hat, groups=None)
        except Exception:
            x_hat = np.full(4, np.nan)

        if np.isnan(x_hat).any() or np.linalg.norm(x_hat[:3]) < 1e3:
            records.append(_nan_row(ts)); x_prev = None
            epoch_count += 1; continue


        x_prev = np.r_[x_hat[:3], x_hat[3:].mean()]
        records.append({"millisSinceGpsEpoch": ts,
                        "xWlsM": float(x_hat[0]), "yWlsM": float(x_hat[1]),
                        "zWlsM": float(x_hat[2]), "cdtM": float(x_hat[3]),
                        "n_sats_used": int(len(corr_pr))})
        epoch_count += 1
        if epoch_count % 500 == 0:
            print(f"  Processed {epoch_count} epochs...")

    return pd.DataFrame(records), _gt_to_df(gt)


def _gt_to_df(gt):
    df = gt.pandas_df()
    rename = {"gps_millis": "millisSinceGpsEpoch", "lat_rx_gt_deg": "latDeg",
              "lon_rx_gt_deg": "lngDeg", "alt_rx_gt_m": "heightAboveWgs84EllipsoidM",
              "x_rx_gt_m": "xEcefM", "y_rx_gt_m": "yEcefM", "z_rx_gt_m": "zEcefM"}
    return df.rename(columns={k: v for k, v in rename.items() if k in df.columns})


def position_error(pos_df, gt_df):
    m = pd.merge_asof(
        pos_df.sort_values("millisSinceGpsEpoch"),
        gt_df[["millisSinceGpsEpoch", "xEcefM", "yEcefM", "zEcefM",
               "latDeg", "lngDeg"]].sort_values("millisSinceGpsEpoch"),
        on="millisSinceGpsEpoch", tolerance=2000, direction="nearest")
    dx = (m["xWlsM"] - m["xEcefM"]).values
    dy = (m["yWlsM"] - m["yEcefM"]).values
    dz = (m["zWlsM"] - m["zEcefM"]).values
    m["posError3dM"] = np.sqrt(dx**2 + dy**2 + dz**2)
    lat, lon = np.radians(m["latDeg"].values), np.radians(m["lngDeg"].values)
    n = dx*(-np.sin(lat)*np.cos(lon)) + dy*(-np.sin(lat)*np.sin(lon)) + dz*np.cos(lat)
    e = dx*(-np.sin(lon)) + dy*np.cos(lon)
    m["posErrorNorthM"], m["posErrorEastM"] = np.abs(n), np.abs(e)
    m["posErrorHorizM"] = np.sqrt(n**2 + e**2)

    u = dx*(np.cos(lat)*np.cos(lon)) + dy*(np.cos(lat)*np.sin(lon)) + dz*np.sin(lat)
    m["posErrorUpM"] = np.abs(u)

    return m


def compute_wls_all_epochs(smoothed_df):
    """Compatibility wrapper (unchanged logic)."""
    epochs, records, x_prev = np.sort(smoothed_df["millisSinceGpsEpoch"].unique()), [], None
    for i, epoch_ms in enumerate(epochs):
        ep = smoothed_df[smoothed_df["millisSinceGpsEpoch"] == epoch_ms].copy()
        if "Cn0DbHz" in ep.columns and ep["Cn0DbHz"].notna().any():
            ep = ep.sort_values("Cn0DbHz", ascending=False)
        else:
            ep = ep.sort_values("rawPrUncM")
        ep = ep.drop_duplicates(subset=["svid", "constellationType"]).head(20)
        pr_col = "smoothedPrM" if "smoothedPrM" in ep.columns else "correctedPrM"
        sx_, sy_, sz_ = (ep[c].values.astype(float) for c in ["xSatPosM", "ySatPosM", "zSatPosM"])
        pr, unc = ep[pr_col].values.astype(float), ep["rawPrUncM"].values.astype(float)
        v = np.isfinite(pr) & np.isfinite(sx_) & (unc > 0)
        x = y = z = cdt = res = np.nan
        if v.sum() >= MIN_SATS:
            a, b, c = apply_sagnac_correction(sx_[v], sy_[v], sz_[v], pr[v])
            try:
                xh, r = iterative_wls(np.stack([a, b, c], 1), pr[v],
                                      1.0 / np.clip(unc[v], 1e-3, None), x0=x_prev)
                if np.isfinite(xh).all() and np.linalg.norm(xh[:3]) > 1e3:
                    x, y, z, cdt = xh; res = r; x_prev = xh.copy()
            except Exception:
                pass
        records.append({"millisSinceGpsEpoch": epoch_ms, "xWlsM": x, "yWlsM": y,
                        "zWlsM": z, "cdtM": cdt, "wlsResidualM": res,
                        "n_sats_used": int(v.sum())})
    return pd.DataFrame(records)


if __name__ == "__main__":
    d = r"data\raw\train\2021-04-22-US-SJC-1\Pixel4"
    pos_df, gt_df = compute_position_from_path(
        os.path.join(d, "Pixel4_derived.csv"), os.path.join(d, "ground_truth.csv"))
    err = position_error(pos_df, gt_df).dropna(subset=["posError3dM"])
    print(f"NaN pos: {pos_df['xWlsM'].isna().sum()}  mean sats: {pos_df['n_sats_used'].mean():.1f}")
        
    cols = ["posError3dM", "posErrorHorizM", "posErrorNorthM", "posErrorEastM", "posErrorUpM"]
    print("          3D   Horiz   North    East      Up")
    for nm, f in [("Mean", np.mean), ("Median", np.median)]:
        print(f"{nm:<7}", *(f"{f(err[c]):7.2f}" for c in cols))
