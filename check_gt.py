import sys, os; sys.path.insert(0, ".")
import numpy as np
from gnss_lib_py.parsers.google_decimeter import AndroidGroundTruth2021
from src.preprocessing.wls import _gt_to_df

d = r"data\raw\train\2021-04-22-US-SJC-1\Pixel4"
g = _gt_to_df(AndroidGroundTruth2021(os.path.join(d, "ground_truth.csv")))
lat, lon = np.radians(g["latDeg"].values), np.radians(g["lngDeg"].values)
h = g["heightAboveWgs84EllipsoidM"].values
a, f = 6378137.0, 1 / 298.257223563
e2 = f * (2 - f)
N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
calc = np.stack([(N + h) * np.cos(lat) * np.cos(lon),
                 (N + h) * np.cos(lat) * np.sin(lon),
                 (N * (1 - e2) + h) * np.sin(lat)], 1)
lib = g[["xEcefM", "yEcefM", "zEcefM"]].values
diff = lib - calc
up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
print("height column: mean %.1f  min %.1f  max %.1f" % (h.mean(), h.min(), h.max()))
print("|lib ECEF - recomputed ECEF|: mean %.2f m" % np.linalg.norm(diff, axis=1).mean())
print("Up component of difference:  mean %.2f m" % (diff * up).sum(1).mean())