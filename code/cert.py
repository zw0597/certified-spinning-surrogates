"""Lipschitz-conformal certificate (LCC) and baseline interval methods."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


def conformal_quantile(scores, alpha):
    """Split-conformal (1-alpha) quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(scores))
    n = s.size
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def sensitivity_weights(pred_fn, x_tr, h=1e-3):
    """w_j = mean_i |d q_hat / d x_j| at the training inputs (central differences),
    normalised to unit mean.  Uses training inputs only (keeps calibration valid)."""
    d = x_tr.shape[1]
    g = np.zeros(d)
    for j in range(d):
        e = np.zeros(d); e[j] = h
        g[j] = np.mean(np.abs(pred_fn(x_tr + e) - pred_fn(x_tr - e)) / (2 * h))
    w = g / g.mean()
    return np.maximum(w, 1e-3)


def nn_scale(x_tr, w=None):
    """Median nearest-neighbour distance of the training inputs in the W-metric."""
    w = np.ones(x_tr.shape[1]) if w is None else w
    D = cdist(x_tr * w, x_tr * w)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


class LCC:
    """Bound B(x) = min_i ( r_i + Lambda * omega(||W (x - x_i)||) ) with Lambda calibrated so that
    P(|e(x)| <= B(x)) >= 1 - alpha for x exchangeable with the calibration points.
    omega(d) = d (Lipschitz modulus, ell=None) or omega(d) = d + d^2/ell (C^{1,1} modulus)."""

    def __init__(self, x_tr, r_tr, w=None, ell=None):
        self.x_tr = np.asarray(x_tr)
        self.r_tr = np.asarray(r_tr)
        self.w = np.ones(self.x_tr.shape[1]) if w is None else np.asarray(w)
        self.ell = ell

    def raw_dist(self, x):
        return cdist(np.asarray(x) * self.w, self.x_tr * self.w)

    def dist(self, x):
        d = self.raw_dist(x)
        return d if self.ell is None else d + d * d / self.ell

    def scores(self, x, e):
        d = np.maximum(self.dist(x), 1e-12)
        s = np.max((np.abs(e)[:, None] - self.r_tr[None, :]) / d, axis=1)
        return np.maximum(s, 0.0)

    def calibrate(self, x_cal, e_cal, alpha):
        self.lam = conformal_quantile(self.scores(x_cal, e_cal), alpha)
        return self.lam

    def bound(self, x, lam=None):
        lam = self.lam if lam is None else lam
        return np.min(self.r_tr[None, :] + lam * self.dist(x), axis=1)


def split_conformal(e_cal, alpha):
    return conformal_quantile(np.abs(e_cal), alpha)


def normalized_conformal(e_cal, s_cal, alpha):
    return conformal_quantile(np.abs(e_cal) / np.maximum(s_cal, 1e-12), alpha)


def gaussian_halfwidth(sigma, alpha):
    return norm.ppf(1 - alpha / 2) * sigma


def nn_distance(x, x_tr):
    return cdist(x, x_tr).min(1)
