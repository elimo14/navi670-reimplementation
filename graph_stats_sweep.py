"""Graph statistics vs similarity threshold. No training."""
import sys; sys.path.insert(0, ".")
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from configs.train_config import get_phone_dirs, TEST_DRIVES
from src.graph.dataset import GNSSGraphDataset
from src.graph.edge_builder import build_edge_index_fast, compute_cosine_similarity

dirs = get_phone_dirs(TEST_DRIVES)[:2]            # 2 phones is enough
data = GNSSGraphDataset(dirs)._data_list[::10]     # every 10th epoch

# thresholds: -1.01 = complete graph, 1.01 = constellation edges only
thresholds = [-1.01, 0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.01]

# similarity structure: is it dominated by C/N0?
sims = []
for d in data[:300]:
    S = compute_cosine_similarity(d.x.numpy())
    n = S.shape[0]
    sims.append(S[~np.eye(n, dtype=bool)])
sims = np.concatenate(sims)
print(f"pairwise cosine sim: mean={sims.mean():.3f}  "
      f"P10={np.percentile(sims,10):.3f}  frac>0.99={(sims>0.99).mean():.3f}\n")

print(f"{'thr':>6} {'density':>8} {'extra/const':>12} {'diameter':>9} {'connected':>10}")
for thr in thresholds:
    dens, extra, diam, conn = [], [], [], []
    for d in data:
        X, c = d.x.numpy(), d.const_id.numpy()
        n = len(c)
        ei = build_edge_index_fast(X, c, thr).numpy()
        e_const = ((c[:, None] == c[None, :]) & ~np.eye(n, dtype=bool)).sum()
        A = np.zeros((n, n)); A[ei[0], ei[1]] = 1
        D = shortest_path(csr_matrix(A), unweighted=True, directed=False)
        dens.append(ei.shape[1] / (n * (n - 1)))
        extra.append(ei.shape[1] / max(e_const, 1))
        conn.append(np.isfinite(D).all())
        diam.append(D[np.isfinite(D)].max())
    print(f"{thr:>6.2f} {np.mean(dens):>8.2f} {np.mean(extra):>12.2f} "
          f"{np.mean(diam):>9.2f} {np.mean(conn):>10.2f}")