"""Shared data utilities: dataset loading, normalisation, analytic roller envelope."""
import os
import numpy as np
import rm

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "datasets.npz")
IDX = dict(t=slice(0, 64), tf=slice(64, 320), eta=slice(320, 323), D=slice(323, 326),
           E=slice(326, 329), F=slice(329, 332), Tmax=slice(332, 335), nrev=slice(335, 338),
           t_form=338, V_esc=339, H_star=340, d_fin=341, vol_err=342, rib=slice(343, 349))
DSC = rm.L_WALL / rm.M_COARSE          # coarse cell width [mm]

# ---- analytic envelope table over rR (depends on roller geometry only)
RR_GRID = np.linspace(0.10, 0.95, 341)
_env = [rm.envelope(r) for r in RR_GRID]
ENV_TABLE = np.array([e[1] for e in _env])        # (341, 64) coarse envelope S_bar
HSTAR_TABLE = np.array([e[2] for e in _env])
DFIN_TABLE = np.array([e[3] for e in _env])


def envelope_np(rR):
    rR = np.atleast_1d(rR)
    out = np.empty((rR.size, rm.M_COARSE))
    for j in range(rm.M_COARSE):
        out[:, j] = np.interp(rR, RR_GRID, ENV_TABLE[:, j])
    return out


def to_x(theta):
    return 2.0 * (theta - rm.LO) / (rm.HI - rm.LO) - 1.0


def from_x(x):
    return rm.LO + (x + 1.0) * 0.5 * (rm.HI - rm.LO)


def load():
    d = np.load(DATA)
    sets = {}
    for k in ["pool", "cal", "test", "ood"]:
        X, Y = d[k + "_X"], d[k + "_Y"]
        sets[k] = dict(theta=X, x=to_x(X), t=Y[:, IDX["t"]], eta=Y[:, IDX["eta"]],
                       D=Y[:, IDX["D"]], E=Y[:, IDX["E"]], F=Y[:, IDX["F"]],
                       t_form=Y[:, IDX["t_form"]], H_star=Y[:, IDX["H_star"]],
                       tf=Y[:, IDX["tf"]], rib=Y[:, IDX["rib"]], Tmax=Y[:, IDX["Tmax"]],
                       vol_err=Y[:, IDX["vol_err"]])
    return sets


def subset(s, idx):
    return {k: v[idx] for k, v in s.items()}


def qoi(s):
    """Quantities of interest used for certification."""
    return dict(eta3=s["eta"][:, 2], D3=s["D"][:, 2], Fmax=s["F"].max(1), E3=s["E"][:, 2])


def ood_distance(theta):
    """Normalised Chebyshev distance of theta to the ID box (0 inside)."""
    x = to_x(theta)
    return np.clip(np.abs(x) - 1.0, 0, None).max(1)
