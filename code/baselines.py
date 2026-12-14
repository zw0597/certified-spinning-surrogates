"""Non-neural baselines: POD-GPR and POD-GBDT (field via POD/PCA, scalars directly)."""
import numpy as np
import warnings
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import HistGradientBoostingRegressor

KEYS = ["eta", "D", "E", "F"]


def _targets(Y, n_pod):
    pca = PCA(n_components=n_pod).fit(Y["t"])
    Z = pca.transform(Y["t"])
    cols = [Z] + [Y[k] for k in KEYS]
    T = np.concatenate(cols, axis=1)
    mu, sd = T.mean(0), T.std(0) + 1e-8
    return pca, (T - mu) / sd, mu, sd


def _unpack(P, pca, n_pod):
    out = {"t": pca.inverse_transform(P[:, :n_pod])}
    o = n_pod
    for k in KEYS:
        out[k] = P[:, o:o + 3]; o += 3
    return out


def fit_gpr(x, Y, n_pod=8, seed=0):
    pca, T, mu, sd = _targets(Y, n_pod)
    models = []
    for j in range(T.shape[1]):
        kern = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(x.shape[1]),
                                                       length_scale_bounds=(1e-2, 1e2), nu=2.5) \
            + WhiteKernel(1e-4, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(x, T[:, j])
        models.append(gp)

    def predict(xq, return_std=False):
        M, S = [], []
        for gp in models:
            m, s = gp.predict(xq, return_std=True)
            M.append(m); S.append(s)
        M = np.array(M).T * sd + mu
        S = np.array(S).T * sd
        out = _unpack(M, pca, n_pod)
        if not return_std:
            return out
        std = {"eta": S[:, n_pod:n_pod + 3], "D": S[:, n_pod + 3:n_pod + 6],
               "E": S[:, n_pod + 6:n_pod + 9], "F": S[:, n_pod + 9:n_pod + 12]}
        return out, std
    return predict


def fit_gbdt(x, Y, n_pod=8, seed=0):
    pca, T, mu, sd = _targets(Y, n_pod)
    models = [HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=max(3, len(x) // 40), random_state=seed).fit(x, T[:, j])
              for j in range(T.shape[1])]

    def predict(xq):
        M = np.array([m.predict(xq) for m in models]).T * sd + mu
        return _unpack(M, pca, n_pod)
    return predict
