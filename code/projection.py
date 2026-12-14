"""Physics-consistent projection layer (model-agnostic, post hoc).

Feasible set for one process state theta:
  K_theta = { (t, E):  E_1 <= E_2 <= E_3, E_1 >= 0,
                       eta_1 <= eta_2 <= eta_3 <= 1,  D_1 <= D_2 <= D_3, D_1 >= 0,
                       g := t0 + S_bar(rR) - t >= 0,               (unilateral contact)
                       sum_i g_i ds = sum_i S_bar_i ds + E_3 }       (volume conservation)
The projection is computed block-wise: isotonic regression (PAV) on the per-pass scalars,
then the Euclidean projection of the gap onto the scaled simplex (Duchi et al. 2008)."""
import numpy as np
import common


def isotonic3(y, lower=None, upper=None):
    """Row-wise L2 projection onto {y1<=y2<=y3} (pool-adjacent-violators), then clip."""
    y = np.array(y, dtype=float)
    out = y.copy()
    for r in range(len(y)):
        v = list(y[r]); w = [1.0] * 3; blocks = [[i] for i in range(3)]
        vals = v[:]
        i = 0
        bv, bw, bi = [], [], []
        for k in range(3):
            bv.append(vals[k]); bw.append(1.0); bi.append([k])
            while len(bv) > 1 and bv[-2] > bv[-1]:
                nv = (bv[-2] * bw[-2] + bv[-1] * bw[-1]) / (bw[-2] + bw[-1])
                nw = bw[-2] + bw[-1]; ni = bi[-2] + bi[-1]
                bv = bv[:-2] + [nv]; bw = bw[:-2] + [nw]; bi = bi[:-2] + [ni]
        for val, idx in zip(bv, bi):
            for j in idx:
                out[r, j] = val
    if lower is not None or upper is not None:
        out = np.clip(out, lower if lower is not None else -np.inf, upper if upper is not None else np.inf)
    return out


def simplex_proj(u, c):
    """Euclidean projection of rows of u onto {g >= 0, sum g = c} (c > 0 per row)."""
    u = np.atleast_2d(u); c = np.atleast_1d(c)
    s = -np.sort(-u, axis=1)
    css = np.cumsum(s, axis=1) - c[:, None]
    j = np.arange(1, u.shape[1] + 1)[None, :]
    cond = s - css / j > 0
    rho = cond.shape[1] - 1 - np.argmax(cond[:, ::-1], axis=1)
    tau = css[np.arange(len(u)), rho] / (rho + 1)
    return np.maximum(u - tau[:, None], 0.0)


def project(pred, theta):
    """Return a physics-consistent copy of `pred` (dict with t, eta, D, E, F)."""
    t0, rR = theta[:, 5], theta[:, 2]
    out = {k: np.array(v, dtype=float).copy() for k, v in pred.items()}
    out["eta"] = isotonic3(out["eta"], upper=1.0)
    out["D"] = isotonic3(out["D"], lower=0.0)
    out["E"] = isotonic3(out["E"], lower=0.0)
    Sb = common.envelope_np(rR)
    G = Sb.sum(1) * common.DSC + out["E"][:, 2]
    g_hat = t0[:, None] + Sb - out["t"]
    g = simplex_proj(g_hat, G / common.DSC)
    out["t"] = t0[:, None] + Sb - g
    return out
