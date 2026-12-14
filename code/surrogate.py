"""JAX surrogates: PCS (physics-constrained surrogate), plain MLP, soft-penalty MLP.

Output convention (physical units): dict with
  t   (N,64) coarse thickness field [mm]
  eta (N,3)  worst-rib filling after each pass [-]
  D   (N,3)  maximum damage after each pass [-]
  E   (N,3)  cumulative escaped area after each pass [mm^2]
  F   (N,3)  peak radial force in each pass [kN]
"""
import numpy as np
import jax, jax.numpy as jnp
import optax
import rm, common

jax.config.update("jax_enable_x64", False)
LO = jnp.array(rm.LO, dtype=jnp.float32)
HI = jnp.array(rm.HI, dtype=jnp.float32)
RRG = jnp.array(common.RR_GRID, dtype=jnp.float32)
ENVT = jnp.array(common.ENV_TABLE, dtype=jnp.float32)          # (G,64)
DSC = float(common.DSC)
SP_INV1 = float(np.log(np.expm1(1.0)))                          # softplus^-1(1)


def env_jax(rR):
    """Differentiable coarse roller envelope S_bar(rR): (N,) -> (N,64)."""
    return jax.vmap(lambda col: jnp.interp(rR, RRG, col), in_axes=1, out_axes=1)(ENVT)


def theta_of(x):
    return LO + (x + 1.0) * 0.5 * (HI - LO)


# ------------------------------------------------------------------ network
def init_mlp(key, sizes):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, (a, b) in zip(keys, zip(sizes[:-1], sizes[1:])):
        W = jax.random.normal(k, (a, b)) * jnp.sqrt(2.0 / (a + b))
        params.append((W, jnp.zeros(b)))
    return params


def mlp(params, x):
    h = x
    for W, b in params[:-1]:
        h = jax.nn.silu(h @ W + b)
    W, b = params[-1]
    return h @ W + b


N_FIELD, N_PASS = 64, 3
N_RAW_PCS = N_FIELD + 1 + 3 + 3 + 3 + 3       # z(64), a_E, b_E(3), eta(3), D(3), F(3)
N_RAW_MLP = N_FIELD + 12


class Stats:
    """Target standardisation statistics from the training set."""
    def __init__(self, Y):
        self.t_mu, self.t_sd = Y["t"].mean(0), Y["t"].std(0) + 1e-3
        self.s_mu = {k: Y[k].mean(0) for k in "eta D E F".split()}
        self.s_sd = {k: Y[k].std(0) + 1e-4 for k in "eta D E F".split()}
        self.t_sd_glob = float(Y["t"].std())

    def jnp(self):
        return {"t_mu": jnp.array(self.t_mu, dtype=jnp.float32), "t_sd": jnp.array(self.t_sd, dtype=jnp.float32),
                **{"mu_" + k: jnp.array(v, dtype=jnp.float32) for k, v in self.s_mu.items()},
                **{"sd_" + k: jnp.array(v, dtype=jnp.float32) for k, v in self.s_sd.items()}}


# ------------------------------------------------------------------ PCS heads
def pcs_forward(params, x, st, variant=("env", "mono")):
    """Physics-constrained surrogate.  `variant` toggles the hard-constraint heads:
       'env'  : conservative envelope field head (volume + unilateral contact)
       'mono' : monotone path heads (eta, D, E cumulative) with E3 coupled to the field."""
    raw = mlp(params, x)
    th = theta_of(x)
    t0, rR = th[:, 5], th[:, 2]
    z = raw[:, :N_FIELD]
    aE, bE = raw[:, N_FIELD], raw[:, N_FIELD + 1:N_FIELD + 4]
    ce, cd, cf = (raw[:, N_FIELD + 4:N_FIELD + 7], raw[:, N_FIELD + 7:N_FIELD + 10],
                  raw[:, N_FIELD + 10:N_FIELD + 13])
    mE3 = st["mu_E"][2]
    E3 = jax.nn.softplus(aE + SP_INV1) * mE3
    if "mono" in variant:
        frac = jnp.cumsum(jax.nn.softmax(bE, axis=1), axis=1)
        E = E3[:, None] * frac
        logit0 = jnp.log(st["mu_eta"] / (1 - st["mu_eta"]))
        lg = jnp.concatenate([ce[:, :1] + logit0[0],
                              jax.nn.softplus(ce[:, 1:] + SP_INV1) * (logit0[1:] - logit0[:-1])], axis=1)
        eta = jax.nn.sigmoid(jnp.cumsum(lg, axis=1))
        dD = jax.nn.softplus(cd + SP_INV1) * jnp.concatenate(
            [st["mu_D"][:1], st["mu_D"][1:] - st["mu_D"][:-1]])
        D = jnp.cumsum(dD, axis=1)
    else:
        E = st["mu_E"] + st["sd_E"] * bE
        E = E.at[:, 2].set(E3)
        eta = st["mu_eta"] + st["sd_eta"] * ce
        D = st["mu_D"] + st["sd_D"] * cd
    F = jax.nn.softplus(cf + SP_INV1) * st["mu_F"]
    if "env" in variant:
        Sb = env_jax(rR)
        G = Sb.sum(1) * DSC + E3                       # total unfilled gap [mm^2]
        pi = jax.nn.softplus(z)
        pi = pi / (pi.sum(1, keepdims=True) * DSC)
        t = t0[:, None] + Sb - G[:, None] * pi
    else:
        t = st["t_mu"] + st["t_sd"] * z
    return dict(t=t, eta=eta, D=D, E=E, F=F)


def mlp_forward(params, x, st, variant=None):
    raw = mlp(params, x)
    t = st["t_mu"] + st["t_sd"] * raw[:, :N_FIELD]
    out = {"t": t}
    o = N_FIELD
    for k in ["eta", "D", "E", "F"]:
        out[k] = st["mu_" + k] + st["sd_" + k] * raw[:, o:o + 3]
        o += 3
    return out


# ------------------------------------------------------------------ losses
def std_err(pred, Y, st):
    lt = jnp.mean(((pred["t"] - Y["t"]) / st["t_sd"]) ** 2)
    ls = sum(jnp.mean(((pred[k] - Y[k]) / st["sd_" + k]) ** 2) for k in ["eta", "D", "E", "F"]) / 4.0
    return lt + ls


def phys_penalty(pred, x, st):
    th = theta_of(x)
    t0, rR = th[:, 5], th[:, 2]
    Sb = env_jax(rR)
    vol = ((pred["t"] - t0[:, None]).sum(1) * DSC + pred["E"][:, 2]) / (t0 * rm.L_WALL) * 100.0
    contact = jnp.mean(jax.nn.relu(pred["t"] - t0[:, None] - Sb) ** 2) / st["t_sd"].mean() ** 2
    mono = 0.0
    for k in ["eta", "D", "E"]:
        d = (pred[k][:, :-1] - pred[k][:, 1:]) / st["sd_" + k][1:]
        mono = mono + jnp.mean(jax.nn.relu(d) ** 2)
    bound = jnp.mean(jax.nn.relu(pred["eta"] - 1.0) ** 2) / st["sd_eta"][2] ** 2
    return jnp.mean(vol ** 2) + contact + mono + bound


def std_vec(pred, st):
    """Concatenate standardised outputs (for Jacobian regularisation)."""
    parts = [(pred["t"] - st["t_mu"]) / st["t_sd"]]
    parts += [(pred[k] - st["mu_" + k]) / st["sd_" + k] for k in ["eta", "D", "E", "F"]]
    return jnp.concatenate(parts, axis=1)


# ------------------------------------------------------------------ training
def train(kind, Xtr, Ytr, seed=0, epochs=3000, lr=3e-3, width=128, depth=3,
          lam_phys=0.0, lam_jac=0.0, n_col=256, variant=("env", "mono"), wd=1e-5, verbose=False):
    """kind in {'pcs','mlp'}; lam_phys>0 adds soft physics penalties on collocation points."""
    stats = Stats(Ytr)
    st = stats.jnp()
    fwd = pcs_forward if kind == "pcs" else mlp_forward
    nout = N_RAW_PCS if kind == "pcs" else N_RAW_MLP
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    params = init_mlp(k1, [9] + [width] * depth + [nout])
    # small output layer init
    W, b = params[-1]
    params[-1] = (W * 0.1, b)
    X = jnp.array(Xtr, dtype=jnp.float32)
    Y = {k: jnp.array(Ytr[k], dtype=jnp.float32) for k in ["t", "eta", "D", "E", "F"]}
    sched = optax.cosine_decay_schedule(lr, epochs, alpha=3e-3)
    opt = optax.adamw(sched, weight_decay=wd)
    state = opt.init(params)

    def single(p, xi):
        return std_vec(fwd(p, xi[None, :], st, variant), st)[0]

    def loss_fn(p, kcol):
        pred = fwd(p, X, st, variant)
        L = std_err(pred, Y, st)
        if lam_phys > 0 or lam_jac > 0:
            xc = jax.random.uniform(kcol, (n_col, 9), minval=-1.0, maxval=1.0)
            if lam_phys > 0:
                L = L + lam_phys * phys_penalty(fwd(p, xc, st, variant), xc, st)
            if lam_jac > 0:
                J = jax.vmap(jax.jacfwd(lambda xi: single(p, xi)))(xc[:64])
                L = L + lam_jac * jnp.mean(jnp.sum(J ** 2, axis=2))
        return L

    @jax.jit
    def step(p, s, kcol):
        L, g = jax.value_and_grad(loss_fn)(p, kcol)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, L

    for ep in range(epochs):
        k2, kc = jax.random.split(k2)
        params, state, L = step(params, state, kc)
        if verbose and ep % 500 == 0:
            print(ep, float(L))
    predict = jax.jit(lambda x: fwd(params, x, st, variant))

    def pred_np(x):
        out = predict(jnp.array(x, dtype=jnp.float32))
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
    return dict(params=params, st=st, stats=stats, predict=pred_np, fwd=fwd, variant=variant, kind=kind)


def predict_ensemble(models, x):
    preds = [m["predict"](x) for m in models]
    mean = {k: np.mean([p[k] for p in preds], 0) for k in preds[0]}
    std = {k: np.std([p[k] for p in preds], 0) for k in preds[0]}
    return mean, std, preds
