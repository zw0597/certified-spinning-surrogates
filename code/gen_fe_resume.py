"""Resume gen_fe_data.py: simulate any set missing from ../data/fe_datasets.pkl (same designs and seeds)."""
import pickle, time
from multiprocessing import Pool
from gen_fe_data import make_sets, run

if __name__ == "__main__":
    sets = make_sets()
    res = pickle.load(open("../data/fe_datasets.pkl", "rb"))
    t0 = time.time()
    with Pool(2) as p:
        for k in ["test", "pool", "cal", "ood"]:
            if k in res:
                continue
            res[k] = p.map(run, list(sets[k]), chunksize=2)
            print(k, len(res[k]), "ok", sum(r["ok"] for r in res[k]), f"{time.time() - t0:.0f}s", flush=True)
            pickle.dump(res, open("../data/fe_datasets.pkl", "wb"))
    print("done", flush=True)
