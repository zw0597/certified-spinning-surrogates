import numpy as np
import rm, common


def r2(y, yh):
    return 1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def accuracy(pred, s):
    out = {}
    out["t_rmse_um"] = 1000 * np.sqrt(np.mean((pred["t"] - s["t"]) ** 2))
    out["t_rel_l2"] = np.mean(np.linalg.norm(pred["t"] - s["t"], axis=1) /
                              np.linalg.norm(s["t"] - s["theta"][:, 5:6], axis=1))
    out["t_sup_um"] = 1000 * np.mean(np.abs(pred["t"] - s["t"]).max(1))
    q, qh = common.qoi(s), {"eta3": pred["eta"][:, 2], "D3": pred["D"][:, 2],
                            "Fmax": pred["F"].max(1), "E3": pred["E"][:, 2]}
    for k in q:
        out[k + "_mae"] = np.mean(np.abs(q[k] - qh[k]))
        out[k + "_r2"] = r2(q[k], qh[k])
    return {k: float(v) for k, v in out.items()}


def physics_violations(pred, theta, tol_um=1.0):
    t0, rR = theta[:, 5], theta[:, 2]
    Sb = common.envelope_np(rR)
    vol = np.abs((pred["t"] - t0[:, None]).sum(1) * common.DSC + pred["E"][:, 2]) / (t0 * rm.L_WALL)
    contact = np.mean(np.any(pred["t"] - t0[:, None] - Sb > tol_um * 1e-3, axis=1))
    mono = np.zeros(len(theta), bool)
    for k in ["eta", "D", "E"]:
        mono |= np.any(pred[k][:, :-1] - pred[k][:, 1:] > 1e-6, axis=1)
    bound = np.mean(pred["eta"].max(1) > 1.0)
    return dict(vol_res_mean=float(vol.mean()), vol_res_max=float(vol.max()),
                contact_viol_frac=float(contact), mono_viol_frac=float(mono.mean()),
                eta_gt1_frac=float(bound))
