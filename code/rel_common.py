"""Reliability problem for the AK-MCS comparison: random process/material scatter around a nominal design."""
import numpy as np
import rm

D_LIM, F_LIM = 0.30, 130.0
# random variables: f, rR, t0, mu, K, m  (indices in theta)
RV_IDX = [0, 2, 5, 6, 7, 8]
RV_SD = np.array([0.004, 0.02, 0.05, 0.015, 25.0, 0.01])
RV_NAMES = ["f", "rR", "t0", "mu", "K", "m"]
FIX = dict(t0=2.9, mu=0.12, K=620.0, m=0.19)


def nominal(z):
    """z = (f, n, rR, phi1, phi2) -> 9-D nominal theta."""
    f, n, rR, a1, a2 = z
    return np.array([f, n, rR, a1, a2, FIX["t0"], FIX["mu"], FIX["K"], FIX["m"]])


def sample(theta0, N, seed):
    rng = np.random.default_rng(seed)
    TH = np.tile(theta0, (N, 1))
    TH[:, RV_IDX] = theta0[RV_IDX] + rng.standard_normal((N, len(RV_IDX))) * RV_SD
    TH = np.clip(TH, rm.LO, rm.HI)          # stay inside the ID box of the global surrogate
    return TH


def rm_eval(th):
    r = rm.simulate(th)
    return [r["D"][2], r["F"].max()]


def margins(D3, Fmax):
    """normalised limit-state functions g_k >= 0 means safe."""
    return np.c_[(D_LIM - D3) / D_LIM, (F_LIM - Fmax) / F_LIM]
