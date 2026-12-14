"""Loading helpers for the result files (merges partial runs)."""
import json, os
R = os.path.join(os.path.dirname(__file__), "..", "results")


def load_acc():
    out = json.load(open(os.path.join(R, "acc_nn.json"))) + json.load(open(os.path.join(R, "acc_gp.json")))
    ens = [r for r in json.load(open(os.path.join(R, "acc_ens.json"))) if r["seed"] in (0, 1, 2)]
    ens += [r for r in json.load(open(os.path.join(R, "acc_ens_b.json"))) if r["seed"] in (3, 4)]
    return out + ens
