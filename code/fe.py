"""Independent 2-D axisymmetric finite element model (FEM) of multi-pass radial-infeed rib forming.

Rigid-viscoplastic flow formulation (Kobayashi-Oh-Altan), updated Lagrangian, bilinear quadrilaterals:
  * axisymmetric (r, z) section of the wall, mandrel at r = R_in (v_r = 0), clamped end z = 0 (v_z = 0),
    free end z = L (traction free) so that material can escape axially;
  * the profiled roller is idealised as a rigid axisymmetric ring die with the tooth profile rho(z) of the RM,
    advancing radially by f per revolution; unilateral contact by an active-set penalty method, regularised
    Coulomb friction with coefficient mu;
  * Swift flow stress with strain-rate sensitivity, sigma = K (eps0 + epsbar)^m (epsdot/epsdot0)^ms (isothermal);
  * incompressibility by a reduced-integration penalty;
  * ductile damage by the normalised Cockcroft-Latham integral D = int <sigma_1>/sigma_bar d epsbar / eps_ref.
The FEM shares only the geometry of the tooth profile and the material law with the RM; contact, flow and
damage are computed from continuum mechanics, so it is an independent second simulator.

Outputs on the RM output grid: thickness field (64 cells), per-pass filling ratio, damage, escaped volume and
peak roller force.  The escaped volume and the thickness field are reported in area-equivalent form
(volume per radian divided by the mean radius), for which axisymmetric volume conservation is linear:
    sum_i (tau_i - t0) ds + E = (V - V0)/R_m,   tau = ((R_in + t)^2 - R_in^2) / (2 R_m).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import rm

NZ, NR = 128, 6
DD = 0.02
EPS0, MS, EPSDOT0 = 0.01, 0.02, 1.0
EPS_REF = rm.EPS_REF
U0_FRIC = 1e-3                     # friction regularisation velocity [mm/s]
GP = np.array([-1, 1]) / np.sqrt(3.0)


def rho_fun(z, rR):
    """Roller height above the tooth-tip line and its derivative at arbitrary axial positions z."""
    a_signed = z[:, None] - rm.TEETH[None, :]
    a = np.abs(a_signed)
    a_t = rR * np.cos(rm.BETA)
    rho_t = rR * (1 - np.sin(rm.BETA))
    ac = np.minimum(a, rR * 0.999999)
    tip = rR - np.sqrt(rR ** 2 - ac ** 2)
    dtip = ac / np.sqrt(rR ** 2 - ac ** 2)
    flank = rho_t + (a - a_t) / np.tan(rm.BETA)
    dflank = np.full_like(a, 1 / np.tan(rm.BETA))
    rh = np.where(a < a_t, tip, flank)
    dr = np.where(a < a_t, dtip, dflank) * np.sign(a_signed)
    j = np.argmin(rh, axis=1)
    idx = np.arange(len(z))
    rho, drho = rh[idx, j], dr[idx, j]
    cap = rho >= rm.H_G
    return np.where(cap, rm.H_G, rho), np.where(cap, 0.0, drho)


class Mesh:
    def __init__(self, t0, R_in, L):
        zz = np.linspace(0, L, NZ + 1)
        rr = np.linspace(R_in, R_in + t0, NR + 1)
        Z, R = np.meshgrid(zz, rr, indexing="ij")
        self.X = np.c_[R.ravel(), Z.ravel()]                   # node (iz, jr) -> iz*(NR+1)+jr
        nid = lambda i, j: i * (NR + 1) + j
        el = []
        for i in range(NZ):
            for j in range(NR):
                el.append([nid(i, j), nid(i, j + 1), nid(i + 1, j + 1), nid(i + 1, j)])
        self.E = np.array(el)
        self.inner = np.array([nid(i, 0) for i in range(NZ + 1)])
        self.outer = np.array([nid(i, NR) for i in range(NZ + 1)])
        self.clamp = np.array([nid(0, j) for j in range(NR + 1)])
        self.nn = len(self.X)
        ne = len(self.E)
        dof = np.c_[2 * self.E, 2 * self.E + 1][:, [0, 4, 1, 5, 2, 6, 3, 7]]
        self.dof = dof
        self.rows = np.repeat(dof, 8, axis=1).ravel()
        self.cols = np.tile(dof, (1, 8)).ravel()
        self.eps = np.zeros(ne)
        self.dmg = np.zeros(ne)
        self.dmg_raw = np.zeros(ne)


def shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dN = 0.25 * np.array([[-(1 - eta), -(1 - xi)], [(1 - eta), -(1 + xi)], [(1 + eta), (1 + xi)], [-(1 + eta), (1 - xi)]])
    return N, dN


GPTS = [(a, b, 1.0) for a in GP for b in GP]
SH = [shape(a, b) for a, b, _ in GPTS]
SH0 = shape(0.0, 0.0)


def bmat(Xe, sh):
    """Xe: (ne,4,2) node coords (r,z). Returns B (ne,4,8), weight r*detJ (ne,)."""
    N, dN = sh
    J = np.einsum("nai,ak->nik", Xe, dN)                          # dX/dxi : (ne,2,2) rows r,z
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    Jinv = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], -1), np.stack([-J[:, 1, 0], J[:, 0, 0]], -1)], 1) / det[:, None, None]
    dNx = np.einsum("ak,nki->nai", dN, Jinv)                      # (ne,4,2): d/dr, d/dz
    r = Xe[:, :, 0] @ N
    ne = len(Xe)
    B = np.zeros((ne, 4, 8))
    B[:, 0, 0::2] = dNx[:, :, 0]
    B[:, 1, 1::2] = dNx[:, :, 1]
    B[:, 2, 0::2] = N[None, :] / r[:, None]
    B[:, 3, 0::2] = dNx[:, :, 1]
    B[:, 3, 1::2] = dNx[:, :, 0]
    return B, r * det, det


DMAT = np.diag([2 / 3, 2 / 3, 2 / 3, 1 / 3])
CVOL = np.array([1.0, 1.0, 1.0, 0.0])


def simulate(theta, return_history=False):
    try:
        return _simulate(theta, return_history, every=10)
    except Exception:
        return _simulate(theta, return_history, every=2)


def _simulate(theta, return_history=False, every=10):
    f, n, rR, a1, a2, t0, mu, K, m = theta
    R_in = rm.R_W - t0 / 2
    R_m = rm.R_W
    L = rm.L_WALL
    mesh = Mesh(t0, R_in, L)
    X = mesh.X
    rho_c, _, H_star, d_fin = rm.envelope(rR)
    deltas = d_fin * np.cumsum([a1, a2, 1 - a1 - a2])
    dd = DD
    vdie = f * n / 60.0                                            # radial die speed [mm/s]
    sig_ref = K * (EPS0 + 0.3) ** m
    rate_ref = vdie / t0
    kpen = 1e5 * sig_ref / rate_ref
    ndof = 2 * mesh.nn
    fixed = np.r_[2 * mesh.inner, 2 * mesh.clamp + 1]
    free = np.setdiff1d(np.arange(ndof), fixed)
    R_out0 = R_in + t0
    v = np.zeros(ndof)
    v[0::2] = -vdie * (X[:, 0] - R_in) / t0 * 0.0
    V0 = volume(mesh)
    delta = 0.0
    out = {k: [] for k in ["eta", "D", "E", "F", "D_raw", "F_raw"]}
    Fpass = 0.0
    Fpass_raw = 0.0
    Fhist = []
    k_pass = 0
    active = np.zeros(len(mesh.outer), bool)
    hist = []
    nstep = 0
    while k_pass < 3:
        # equal sub-increments per pass (no short final step, as in the RM)
        n_sub = int(np.ceil((deltas[k_pass] - (deltas[k_pass - 1] if k_pass else 0.0)) / dd - 1e-9))
        step = min((deltas[k_pass] - (deltas[k_pass - 1] if k_pass else 0.0)) / n_sub, deltas[k_pass] - delta)
        if step < 1e-9:
            rec = outputs(mesh, R_in, R_m, t0, rR, H_star, L, V0)
            out["eta"].append(rec["eta"]); out["D"].append(nonlocal_max(mesh)); out["E"].append(rec["E"])
            out["D_raw"].append(mesh.dmg_raw.max()); out["F_raw"].append(Fpass_raw)
            out["F"].append(filtered_peak(Fhist)); Fhist = []; Fpass = 0.0; Fpass_raw = 0.0
            k_pass += 1
            continue
        dt = step / vdie
        delta_new = delta + step
        v, press, trib, ok, P_fric = solve_step(mesh, v, dt, delta_new, R_out0, rR, mu, K, m, kpen, free, ndof, active, sig_ref, rate_ref)
        lc = np.sqrt(2 * rm.R_EFF * f)
        Fr_raw = np.sum(press * trib) * lc * (1 + mu / np.tan(rm.BETA)) / 1000.0   # [kN], nodal penalty pressures (v6)
        P_pl = 0.0
        # update state
        Xe = X[mesh.E]
        ve = v[mesh.dof]
        epsdot_avg = np.zeros(len(mesh.E)); s1_avg = np.zeros(len(mesh.E)); sig_avg = np.zeros(len(mesh.E))
        s1r_avg = np.zeros(len(mesh.E))
        B0, w0, _ = bmat(Xe, SH0)
        sm_raw = kpen * np.einsum("nij,nj->ni", B0, ve)[:, :3].sum(1)
        sm_s = smooth_elem(mesh, sm_raw, w0)              # patch-averaged penalty pressure (removes checkerboard modes)
        for sh in SH:
            B, w, det = bmat(Xe, sh)
            ed = np.einsum("nij,nj->ni", B, ve)
            ebar = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", ed, DMAT, ed), 1e-12))
            sig = flow(K, m, mesh.eps, ebar)
            dev = (2 / 3) * (sig / ebar)[:, None] * (ed - (ed[:, :3].sum(1) / 3)[:, None] * CVOL)
            dev[:, 3] = (1 / 3) * (sig / ebar) * ed[:, 3]
            P_pl += float(np.sum(w * sig * ebar))
            for sm, acc in ((sm_s, s1_avg), (sm_raw, s1r_avg)):
                srr, szz, stt, srz = dev[:, 0] + sm, dev[:, 1] + sm, dev[:, 2] + sm, dev[:, 3]
                c = 0.5 * (srr + szz); rad = np.sqrt((0.5 * (srr - szz)) ** 2 + srz ** 2)
                acc += np.maximum(np.maximum(c + rad, stt), 0.0) / 4
            epsdot_avg += ebar / 4; sig_avg += sig / 4
        de = epsdot_avg * dt
        mesh.dmg += s1_avg / sig_avg * de / EPS_REF
        mesh.dmg_raw += s1r_avg / sig_avg * de / EPS_REF
        # energy-based roller force: input power of the die = plastic + friction dissipation (per radian),
        # converted to a force per unit circumferential length at the outer surface and multiplied by l_c
        Fr = (P_pl + P_fric) / vdie / R_out0 * lc / 1000.0                                          # [kN]
        mesh.eps += de
        X += dt * v.reshape(-1, 2)
        nstep += 1
        dets = bmat(X[mesh.E], SH0)[2]
        if nstep % every == 0 or dets.min() < 0.35 * np.median(dets):
            rezone(mesh)
        if np.any(bmat(X[mesh.E], SH0)[2] <= 0):
            raise RuntimeError("element inversion at delta=%.3f" % delta_new)
        delta = delta_new
        Fpass = max(Fpass, Fr)
        Fhist.append(Fr)
        Fpass_raw = max(Fpass_raw, Fr_raw)
        if return_history:
            hist.append((delta, Fr))
    rec = outputs(mesh, R_in, R_m, t0, rR, H_star, L, V0)
    if not (np.all(np.isfinite(rec['tau'])) and np.all(np.isfinite(out['D'])) and np.all(np.isfinite(out['F']))):
        raise RuntimeError('non-finite result')
    res = dict(t_coarse=rec["t"], tau_coarse=rec["tau"], eta=np.array(out["eta"]), D=np.array(out["D"]),
               D_raw=np.array(out["D_raw"]), F_raw=np.array(out["F_raw"]),
               E=np.array(out["E"]), F=np.array(out["F"]), rib_fill=rec["fill"], vol_change=rec["vol_change"],
               vol_resid=rec["vol_resid"], H_star=H_star, d_fin=d_fin, X=X.copy())
    if return_history:
        res["history"] = hist
    return res


L_NL = 0.5                         # nonlocal damage length [mm] (about one element thickness)


N_FILT = 5                         # running-median window (increments) of the roller-force signal


def filtered_peak(h):
    """Peak of the running median (window N_FILT increments) of the per-increment roller force: removes the isolated
    one-increment spikes that follow a re-meshing step, in the same way as a measured force signal is filtered."""
    h = np.asarray(h, float)
    if len(h) < N_FILT:
        return float(np.median(h)) if len(h) else 0.0
    k = N_FILT // 2
    hp = np.r_[np.full(k, h[0]), h, np.full(k, h[-1])]
    return float(max(np.median(hp[i:i + N_FILT]) for i in range(len(h))))


def smooth_elem(mesh, val, w):
    """Area-weighted element -> node -> element averaging of an element field (pressure smoothing)."""
    nodal = np.zeros(mesh.nn); wt = np.zeros(mesh.nn)
    np.add.at(nodal, mesh.E.ravel(), np.repeat(val * w, 4)); np.add.at(wt, mesh.E.ravel(), np.repeat(w, 4))
    nodal /= np.maximum(wt, 1e-30)
    return nodal[mesh.E].mean(1)


def nonlocal_max(mesh):
    """Largest Gaussian-weighted nonlocal average of the element damage (length L_NL); a regularised peak damage
    that does not depend on the damage of a single, most strongly loaded element."""
    from scipy.spatial import cKDTree
    c = mesh.X[mesh.E].mean(1)
    a = bmat(mesh.X[mesh.E], SH0)[1]
    tree = cKDTree(c)
    nb = tree.query_ball_point(c, 2 * L_NL)
    best = 0.0
    for i, js in enumerate(nb):
        js = np.asarray(js)
        wgt = a[js] * np.exp(-(np.sum((c[js] - c[i]) ** 2, 1)) / L_NL ** 2)
        best = max(best, float(np.sum(wgt * mesh.dmg[js]) / np.sum(wgt)))
    return best


def rezone(mesh):
    """Structured re-meshing of the strip: the mandrel nodes are redistributed uniformly in z, the surface nodes
    uniformly in arc length along the current surface polyline, and the interior nodes of every column linearly
    between them; strain and damage are mapped by nearest element centroid."""
    from scipy.spatial import cKDTree
    X = mesh.X
    c_old = X[mesh.E].mean(1)
    Xn = X.reshape(NZ + 1, NR + 1, 2)
    inn, out = Xn[:, 0, :], Xn[:, -1, :]
    zi = np.linspace(inn[0, 1], inn[-1, 1], NZ + 1)
    inner = np.c_[np.full(NZ + 1, inn[0, 0]), zi]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]
    sn = np.linspace(0, seg[-1], NZ + 1)
    outer = np.c_[np.interp(sn, seg, out[:, 0]), np.interp(sn, seg, out[:, 1])]
    lam = np.linspace(0, 1, NR + 1)[None, :, None]
    Xnew = (inner[:, None, :] + lam * (outer - inner)[:, None, :]).reshape(-1, 2)
    if np.any(bmat(Xnew[mesh.E], SH0)[2] <= 0):
        return
    c_new = Xnew[mesh.E].mean(1)
    idx = cKDTree(c_old).query(c_new)[1]
    mesh.eps = mesh.eps[idx]
    mesh.dmg = mesh.dmg[idx]
    mesh.dmg_raw = mesh.dmg_raw[idx]
    mesh.X[:] = Xnew


def flow(K, m, eps, rate):
    return K * (EPS0 + eps) ** m * (np.maximum(rate, 1e-6) / EPSDOT0) ** MS


def volume(mesh):
    B, w, det = bmat(mesh.X[mesh.E], SH0)
    return float(np.sum(w * 4.0))                                   # per radian: int r dA


def die_surface(z, delta, R_out0, rR):
    rho, drho = rho_fun(z, rR)
    return R_out0 + rho - delta, drho


def solve_step(mesh, v, dt, delta_new, R_out0, rR, mu, K, m, kpen, free, ndof, active, sig_ref, rate_ref):
    """Minimise the convex step functional (plastic power + incompressibility penalty + contact penalty +
    regularised friction) by Newton's method with backtracking line search; active-set loop for contact."""
    X = mesh.X
    Xe = X[mesh.E]
    pre = [bmat(Xe, sh) for sh in SH]
    B0, w0, _ = bmat(Xe, SH0)
    bv = np.einsum("j,nji->ni", CVOL, B0)
    BDBs = [np.einsum("nji,jk,nkl->nil", B, DMAT, B) for (B, w, d) in pre]
    Keff = K * (EPS0 + mesh.eps) ** m / EPSDOT0 ** MS
    ec = 1e-3 * rate_ref
    on = mesh.outer
    Xo = X[on]
    seg = np.abs(np.diff(Xo[:, 1]))
    trib = np.zeros(len(on)); trib[:-1] += seg / 2; trib[1:] += seg / 2
    alpha_c = 1e2 * sig_ref / rate_ref * np.median(Xo[:, 0]) * np.median(seg)
    dofr, dofz = 2 * on, 2 * on + 1

    def contact_geom(vv):
        vo = vv.reshape(-1, 2)[on]
        zp = Xo[:, 1] + dt * vo[:, 1]
        h, dh = die_surface(zp, delta_new, R_out0, rR)
        return vo, h - (Xo[:, 0] + dt * vo[:, 0]), dh

    def energy(vv, act, pn, need_grad=True):
        ve = vv[mesh.dof]
        Pi = 0.0
        g_e = np.zeros((len(mesh.E), 8)); H_e = np.zeros((len(mesh.E), 8, 8))
        for (B, w, d), BDB in zip(pre, BDBs):
            Pv = np.einsum("nil,nl->ni", BDB, ve)
            eb2 = np.einsum("ni,ni->n", ve, Pv)
            er = np.sqrt(eb2 + ec ** 2)
            sig = Keff * er ** MS
            Pi += np.sum(w * Keff * er ** (1 + MS) / (1 + MS))
            if need_grad:
                g_e += (w * sig / er)[:, None] * Pv
                H_e += (w * sig / er)[:, None, None] * BDB + (w * (MS - 1) * sig / er ** 3)[:, None, None] * Pv[:, :, None] * Pv[:, None, :]
        ev = np.einsum("ni,ni->n", bv, ve)
        Pi += np.sum(4 * w0 * 0.5 * kpen * ev ** 2)
        vo, gap, dh = contact_geom(vv)
        viol = np.where(act, -gap, 0.0)
        coef = alpha_c * trib / dt ** 2
        Pi += np.sum(0.5 * coef * viol ** 2)
        tvec = np.c_[dh, np.ones(len(on))] / np.sqrt(1 + dh ** 2)[:, None]
        vt = np.einsum("ni,ni->n", vo, tvec)
        x = vt / U0_FRIC
        ft = np.where(act, mu * pn, 0.0)
        Pi += np.sum(ft * U0_FRIC * (2 / np.pi) * (x * np.arctan(x) - 0.5 * np.log1p(x ** 2)))
        if not need_grad:
            return Pi
        g_e += 4 * (w0 * kpen * ev)[:, None] * bv
        H_e += 4 * (w0 * kpen)[:, None, None] * bv[:, :, None] * bv[:, None, :]
        g = np.zeros(ndof); np.add.at(g, mesh.dof, g_e)
        Hm = sp.coo_matrix((H_e.ravel(), (mesh.rows, mesh.cols)), shape=(ndof, ndof))
        a_r = np.where(act, dt, 0.0); a_z = np.where(act, -dh * dt, 0.0)
        g[dofr] += coef * viol * a_r; g[dofz] += coef * viol * a_z
        phi = (2 / np.pi) * np.arctan(x)
        g[dofr] += ft * phi * tvec[:, 0]; g[dofz] += ft * phi * tvec[:, 1]
        dphi = ft * (2 / np.pi) / U0_FRIC / (1 + x ** 2)
        rr = np.r_[dofr, dofr, dofz, dofz]; cc = np.r_[dofr, dofz, dofr, dofz]
        Hc = sp.coo_matrix((np.r_[coef * a_r * a_r + dphi * tvec[:, 0] ** 2, coef * a_r * a_z + dphi * tvec[:, 0] * tvec[:, 1],
                                  coef * a_r * a_z + dphi * tvec[:, 0] * tvec[:, 1], coef * a_z * a_z + dphi * tvec[:, 1] ** 2],
                                 (rr, cc)), shape=(ndof, ndof))
        return Pi, g, (Hm + Hc).tocsr()

    pn = np.zeros(len(on))
    ok = False
    for outer_it in range(12):
        for it in range(40):
            Pi, g, H = energy(v, active, pn)
            gf = g[free]
            Hff = H[free][:, free].tocsc()
            dv = spla.spsolve(Hff, -gf)
            s, dec = 1.0, gf @ dv
            vn = v.copy()
            while True:
                vn[free] = v[free] + s * dv
                if energy(vn, active, pn, need_grad=False) <= Pi + 1e-4 * s * dec or s < 1e-6:
                    break
                s *= 0.5
            v = vn
            if abs(s * dec) <= 1e-10 * (abs(Pi) + 1e-12):
                break
        vo, gap, dh = contact_geom(v)
        new_active = (gap < 0) | (active & (gap < 1e-5))
        pn = np.where(new_active, alpha_c * trib * np.maximum(-gap, 0) / dt, 0.0)
        if np.array_equal(new_active, active) and outer_it > 0:
            ok = True
            break
        active[:] = new_active
    vo, gap, dh = contact_geom(v)
    press = np.where(active, alpha_c * np.maximum(-gap, 0) / (dt * Xo[:, 0]), 0.0)     # [MPa]
    tvec = np.c_[dh, np.ones(len(on))] / np.sqrt(1 + dh ** 2)[:, None]
    vt = np.einsum("ni,ni->n", vo, tvec)
    P_fric = float(np.sum(np.where(active, mu * pn, 0.0) * vt * (2 / np.pi) * np.arctan(vt / U0_FRIC)))
    return v, press, trib, ok, P_fric


def outputs(mesh, R_in, R_m, t0, rR, H_star, L, V0):
    X = mesh.X
    Xo = X[mesh.outer]
    order = np.argsort(Xo[:, 1])
    zo, ro = Xo[order, 1], Xo[order, 0]
    zs = (np.arange(rm.M_COARSE * 8) + 0.5) * (L / (rm.M_COARSE * 8))
    rs = np.interp(zs, zo, ro)
    t_f = rs - R_in
    tau_f = ((R_in + t_f) ** 2 - R_in ** 2) / (2 * R_m)
    t = t_f.reshape(rm.M_COARSE, -1).mean(1)
    tau = tau_f.reshape(rm.M_COARSE, -1).mean(1)
    V_in = np.sum((rs ** 2 - R_in ** 2) / 2) * (L / len(zs))
    V = volume(mesh)
    E = (V - V_in) / R_m
    ds = L / rm.M_COARSE
    # rib filling: max outward displacement within each cavity / H*
    u = t_f - t0
    fill = []
    for j in range(rm.N_T - 1):
        msk = (zs > rm.TEETH[j]) & (zs < rm.TEETH[j + 1])
        fill.append(u[msk].max() / H_star)
    fill = np.array(fill)
    return dict(t=t, tau=tau, E=float(E), eta=float(fill.min()), fill=fill, vol_change=float((V - V0) / V0),
                vol_resid=float((np.sum(tau - t0) * ds + E) / (t0 * L)))
