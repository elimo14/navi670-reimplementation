import torch, numpy as np
data = torch.load("cache_test.pt")[::20]
r = []
for d in data:
    L, res = d.x[:, :3].numpy(), d.x[:, 3].numpy()
    if len(res) < 5:
        continue
    r.append(np.linalg.norm(L.T @ res) /
             (np.sqrt(len(res)) * np.sqrt((res**2).mean()) + 1e-9))
print("mean", np.mean(r), "median", np.median(r))