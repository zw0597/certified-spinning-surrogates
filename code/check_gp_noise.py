"""Fitted noise level of the global scalar GPs (N=128, seeds 0-2) in physical units; explains why the
variance-based stopping rule U >= 2 cannot be met near the limit state (Section 5.8)."""
import numpy as np, common, json, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
s = common.load(); out = {"D3": [], "F3": []}
for seed in [0, 1, 2]:
    perm = np.random.default_rng(100 + seed).permutation(len(s["pool"]["x"])); tr = common.subset(s["pool"], perm[:128])
    for name, y in [("D3", tr["D"][:, 2]), ("F3", tr["F"][:, 2])]:
        mu, sd = y.mean(), y.std()
        k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(9), length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
        g = GaussianProcessRegressor(k, n_restarts_optimizer=0, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); g.fit(tr["x"], (y - mu) / sd)
        out[name].append(float(np.sqrt(g.kernel_.k2.noise_level) * sd))
json.dump(out, open("../results/gp_noise.json", "w")); print(out)
