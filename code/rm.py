"""
Reference model (RM) for multi-pass radial-infeed spinning of a poly-V pulley wall.

The RM is an incremental, path-dependent, thermo-mechanical strip model.  The wall
(thickness t0, supported by a rigid mandrel) is discretised along the axial
coordinate s.  A profiled roller with N_T V-teeth advances radially by a feed f per
spindle revolution.  Material displaced by the teeth is partitioned between the
neighbouring rib cavities and an axial escape path towards the free end according
to the principle of least resistance, with slab-type flow pressures.  Flow stress
follows a Swift law with strain-rate sensitivity and linear thermal softening;
temperature is driven by plastic and frictional work with convective cooling;
ductile damage follows a triaxiality-weighted strain integral.

Volume (per unit circumferential length) is conserved exactly:
    sum_i u_i * ds + V_esc = 0,   u = t - t0.

Inputs (theta, 9-D): f [mm/rev], n [rpm], rR [mm], a1, a2 [-], t0 [mm],
                     mu [-], K [MPa], m [-]
Outputs: dict with fine and coarse thickness fields and per-pass scalars.
"""
import numpy as np

# ------------------------------------------------------------------ constants
P_PITCH = 3.56          # rib pitch [mm] (PK section)
N_T = 7                 # roller teeth -> 6 interior rib cavities
H_G = 2.0               # roller tooth height [mm]
BETA = np.deg2rad(20.0) # flank half-angle (40 deg groove)
MARGIN = 2.0            # plain wall beyond the outer teeth [mm]
L_WALL = 2 * MARGIN + (N_T - 1) * P_PITCH   # 25.36 mm
M_FINE = 256
M_COARSE = 64
DS = L_WALL / M_FINE
S = (np.arange(M_FINE) + 0.5) * DS
TEETH = MARGIN + np.arange(N_T) * P_PITCH
R_W = 50.0              # mean workpiece radius [mm]
R_ROLL = 75.0           # roller radius [mm]
R_EFF = R_ROLL * R_W / (R_ROLL + R_W)
OVERFEED = 1.00         # final infeed relative to volume-balanced depth
GAMMA = 6.0             # least-resistance sharpness
KAPPA_FILL = 0.20       # corner-filling resistance coefficient
C_SH = 0.25             # tip-shear strain coefficient
EPS0 = 0.01             # Swift pre-strain
M_SR = 0.02             # strain-rate sensitivity
EPSR0 = 1.0             # reference strain rate [1/s]
OMEGA = 0.9             # thermal softening coefficient
T_AMB, T_MELT = 20.0, 1500.0
RHO_CP = 3.69           # volumetric heat capacity [N/(mm^2 K)]
CHI = 0.9               # Taylor-Quinney coefficient
C_FRIC = 0.012          # frictional heating coefficient [K/MPa]
DUCT_T = 0.003          # thermal ductility gain [1/K]
TAU_C = 1.5             # convective cooling time constant [s]
DWELL = 3.0             # inter-pass dwell [s]
DIFF = 0.15             # axial heat-diffusion smoothing per revolution
EPS_REF = 0.6           # damage normalising strain

# ID parameter box (theta order)
NAMES = ["f", "n", "rR", "a1", "a2", "t0", "mu", "K", "m"]
UNITS = ["mm/rev", "rpm", "mm", "-", "-", "mm", "-", "MPa", "-"]
LO = np.array([0.05, 400.0, 0.25, 0.30, 0.20, 2.40, 0.05, 500.0, 0.12])
HI = np.array([0.25, 1200.0, 0.75, 0.55, 0.40, 3.40, 0.20, 750.0, 0.26])


def roller_height(rR):
    """Height of roller surface above the tooth-tip line, rho(s) in [0, H_G]."""
    a = np.abs(S[:, None] - TEETH[None, :])            # distance to each tooth
    a_t = rR * np.cos(BETA)
    rho_t = rR * (1.0 - np.sin(BETA))
    tip = rR - np.sqrt(np.clip(rR ** 2 - np.minimum(a, rR) ** 2, 0, None))
    flank = rho_t + (a - a_t) / np.tan(BETA)
    rho = np.where(a < a_t, tip, flank)
    return np.minimum(rho.min(axis=1), H_G)


def balanced_depth(rho):
    """Infeed delta at which, over the interior pitches, the area pushed below the
    original surface equals the free area above it under the roller."""
    interior = (S > TEETH[0]) & (S < TEETH[-1])
    lo, hi = 0.0, H_G
    for _ in range(60):
        d = 0.5 * (lo + hi)
        Sr = -d + rho[interior]
        below = np.clip(-Sr, 0, None).sum()
        above = np.clip(Sr, 0, None).sum()
        if below < above:
            lo = d
        else:
            hi = d
    return 0.5 * (lo + hi)


def cavity_index():
    """Label fine cells by interior cavity (0..5) or -1."""
    lab = -np.ones(M_FINE, dtype=int)
    for j in range(N_T - 1):
        lab[(S > TEETH[j]) & (S < TEETH[j + 1])] = j
    return lab


CAV = cavity_index()
NEAREST_TOOTH = np.argmin(np.abs(S[:, None] - TEETH[None, :]), axis=1)


def flow_stress(K, m, eps, rate, T):
    return K * (EPS0 + eps) ** m * (np.maximum(rate, 1e-6) / EPSR0) ** M_SR * \
        np.clip(1.0 - OMEGA * (T - T_AMB) / (T_MELT - T_AMB), 0.2, 1.0)


def _segments(mask):
    """Contiguous True segments -> list of (start, stop) index pairs."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(idx[0::2], idx[1::2]))


def _water_fill(u, ceil, cells, V):
    """Raise u on `cells` (water-filling, capped by ceil) by area V; return leftover."""
    if V <= 0 or cells.size == 0:
        return V
    uc, cc = u[cells], ceil[cells]
    free = np.clip(cc - uc, 0, None).sum() * DS
    if free <= 1e-12:
        return V
    if V >= free:
        u[cells] = np.maximum(uc, cc)
        return V - free
    lo, hi = uc.min(), cc.max()
    for _ in range(30):
        lev = 0.5 * (lo + hi)
        add = (np.clip(np.minimum(cc, lev) - uc, 0, None)).sum() * DS
        if add < V:
            lo = lev
        else:
            hi = lev
    u[cells] = np.maximum(uc, np.minimum(cc, hi))
    return 0.0


def simulate(theta, return_history=False):
    f, n, rR, a1, a2, t0, mu, K, m = [float(x) for x in theta]
    alpha = np.array([a1, a2, 1.0 - a1 - a2])
    rho = roller_height(rR)
    d_bal = balanced_depth(rho)
    d_fin = OVERFEED * d_bal
    H_star = H_G - d_fin                      # target rib height above original surface

    u = np.zeros(M_FINE)                      # outer-surface height rel. original
    eps = np.zeros(M_FINE)
    T = np.full(M_FINE, T_AMB)
    D = np.zeros(M_FINE)
    V_esc = 0.0
    delta = 0.0
    DSUB = 0.02                               # fixed infeed sub-increment [mm]
    out = {"eta": [], "D": [], "E": [], "F": [], "Tmax": [], "nrev": []}
    hist = []
    for k in range(3):
        target = d_fin * alpha[: k + 1].sum()
        Fpeak = 0.0
        nsub = int(np.ceil((target - delta) / DSUB - 1e-9))
        step_k = (target - delta) / max(nsub, 1)
        nrev = (target - delta) / f                # revolutions in this pass (real)
        for _ in range(nsub):
            inc = step_k
            delta += inc
            dt = (inc / f) * 60.0 / n             # time for this sub-increment [s]
            ceil = -delta + rho
            t_old = t0 + u.copy()
            pen = np.clip(u - ceil, 0, None)
            contact = pen > 1e-12
            u = np.minimum(u, ceil)
            rate = (f * n / 60.0) / np.maximum(t_old, 0.3)      # 1/s
            sig = flow_stress(K, m, eps, rate, T)
            dEps = np.zeros(M_FINE)
            tri = np.full(M_FINE, -1.0 / 3.0)
            Frev = 0.0
            for jt in range(N_T):
                gidx = np.flatnonzero(contact & (NEAREST_TOOTH == jt))
                if gidx.size == 0:
                    continue
                Vc = pen[gidx].sum() * DS
                sc = TEETH[jt]
                tbar = max(t_old[gidx].mean(), 0.3)
                sbar = sig[gidx].mean()
                # partition the displaced area in sub-increments (least resistance)
                n_sub = max(1, int(np.ceil(Vc / 0.015)))
                dV = Vc / n_sub
                c_e = 1.6 + 1.0 * np.exp(-f * rR / 0.04)
                ell_e = L_WALL - sc
                p_e = sbar * (1.0 + 2 * mu * ell_e / tbar) * c_e
                jc = jt
                v_esc_seg, p_hist, w_last = 0.0, [], None
                for _ in range(n_sub):
                    dest, pres = [], []
                    for jj in (jc - 1, jc):
                        if 0 <= jj < N_T - 1:
                            cells = np.flatnonzero((CAV == jj) & (u < ceil - 1e-12))
                            if cells.size == 0:
                                continue
                            cmid = 0.5 * (TEETH[jj] + TEETH[jj + 1])
                            Hc = -delta + H_G
                            hrib = u[CAV == jj].max()
                            phi = np.clip(hrib / max(Hc, 1e-6), 0.0, 0.999)
                            ell = abs(cmid - sc)
                            p = sbar * (1.0 + 2 * mu * ell / tbar) * \
                                (1.0 + KAPPA_FILL * phi ** 2 / (1.0 - phi + 0.02))
                            dest.append(cells); pres.append(p)
                    if jt == 0 or jt == N_T - 1:
                        side = (S < TEETH[0]) if jt == 0 else (S > TEETH[-1])
                        cells = np.flatnonzero(side & (u < ceil - 1e-12))
                        if cells.size:
                            dest.append(cells); pres.append(sbar * (1.0 + mu * MARGIN / tbar) * 1.4)
                    dest.append(None); pres.append(p_e)
                    pres = np.array(pres)
                    w = pres ** (-GAMMA); w /= w.sum()
                    left = 0.0
                    for cells, wk in zip(dest, w):
                        if cells is None:
                            v_esc_seg += wk * dV
                        else:
                            left += _water_fill(u, ceil, cells, wk * dV)
                    v_esc_seg += left
                    p_hist.append(float((pres ** (-GAMMA)).sum() ** (-1.0 / GAMMA)))
                V_esc += v_esc_seg
                w_esc = v_esc_seg / Vc if Vc > 0 else 0.0
                p_eff = float(np.mean(p_hist))                            # soft-min pressure
                width = gidx.size * DS
                lc = np.sqrt(2.0 * R_EFF * f)
                Frev += p_eff * width * lc * (1.0 + mu / np.tan(BETA)) / 1000.0   # kN
                # strains and triaxiality in contact cells
                tn = t0 + u[gidx]
                dEps[gidx] += (2 / np.sqrt(3)) * np.abs(np.log(t_old[gidx] / tn)) \
                    + C_SH * (inc / rR) * np.sqrt(f / 0.1)
                tri[gidx] = -1.0 / 3.0 + 0.55 * w_esc + 0.35 * (f / rR) / (1 + f / rR)
            # rib growth strains (cells that rose)
            tn = t0 + u
            rose = tn > t_old + 1e-12
            dEps[rose] += (2 / np.sqrt(3)) * np.log(tn[rose] / t_old[rose])
            tri[rose & ~contact] = 0.10
            # hardening, heating, damage
            sig_new = flow_stress(K, m, eps + dEps, rate, T)
            eps += dEps
            T += CHI * 0.5 * (sig + sig_new) * dEps / RHO_CP + C_FRIC * mu * sig * contact * (inc / f)
            T = T_AMB + (T - T_AMB) * np.exp(-dt / TAU_C)
            T[1:-1] += DIFF * (T[:-2] - 2 * T[1:-1] + T[2:])
            D += np.clip(tri + 1.0 / 3.0, 0, None) * dEps / (EPS_REF * (1.0 + DUCT_T * (T - T_AMB)))
            Fpeak = max(Fpeak, Frev)
            if return_history:
                hist.append((k, delta, (t0 + u).copy(), T.copy(), eps.copy()))
        # end of pass
        ribs = np.array([u[CAV == j].max() for j in range(N_T - 1)])
        out["eta"].append(float(ribs.min() / H_star))
        out["D"].append(float(D.max()))
        out["E"].append(float(V_esc))
        out["F"].append(float(Fpeak))
        out["Tmax"].append(float(T.max()))
        out["nrev"].append(float(nrev))
        T = T_AMB + (T - T_AMB) * np.exp(-DWELL / TAU_C)
    t_fine = t0 + u
    res = dict(
        t_fine=t_fine,
        t_coarse=t_fine.reshape(M_COARSE, -1).mean(axis=1),
        eps=eps, T=T, Dfield=D,
        V_esc=V_esc, H_star=H_star, d_fin=d_fin,
        rib_fill=np.array([u[CAV == j].max() for j in range(N_T - 1)]) / H_star,
        t_form=float(d_fin / f * 60.0 / n),
        cycle_time=float(d_fin / f * 60.0 / n + 2 * DWELL),
        **{k: np.array(v, dtype=float) for k, v in out.items()},
    )
    res["vol_err"] = float((u.sum() * DS + V_esc) / (t0 * L_WALL))
    if return_history:
        res["history"] = hist
    return res


def envelope(rR):
    """Final roller envelope S_final(s) = -d_fin + rho(s) on fine and coarse grids,
    the target rib height H*, and d_fin.  Depends on rR only."""
    rho = roller_height(rR)
    d_fin = OVERFEED * balanced_depth(rho)
    Sf = -d_fin + rho
    return Sf, Sf.reshape(M_COARSE, -1).mean(axis=1), H_G - d_fin, d_fin


def sample_box(N, rng, lo=LO, hi=HI, method="sobol"):
    from scipy.stats import qmc
    if method == "sobol":
        x = qmc.Sobol(d=len(lo), scramble=True, seed=rng).random(N)
    else:
        x = rng.random((N, len(lo)))
    return lo + x * (hi - lo)


if __name__ == "__main__":
    import time
    th = np.array([0.12, 800, 0.5, 0.42, 0.3, 2.9, 0.12, 620, 0.19])
    t1 = time.time(); r = simulate(th); t2 = time.time()
    print("time", t2 - t1)
    for k in ["eta", "D", "E", "F", "Tmax", "nrev"]:
        print(k, r[k])
    print("rib_fill", r["rib_fill"], "Vesc", r["V_esc"], "vol_err", r["vol_err"],
          "d_fin", r["d_fin"], "H*", r["H_star"], "cycle", r["cycle_time"])
