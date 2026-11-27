"""Evaluate controllers over randomized seeds and scenarios.

usage: python scripts/evaluate.py --methods B1 B2 A1 A2 Oracle --scenarios S1 S2 S3 S4 S5 \
           --seeds 50 --out results/main.csv
Model-based variants: A1/A2 use --model; extra variants 'A1:<path>' use another ensemble.
"""
import argparse, os, time, json
import numpy as np
import pandas as pd
from multiprocessing import Pool
from _common import MODELS, RESULTS
import torch

_env = None; _ctrls = {}


def _make(method, model):
    from bimanual.controllers import ComputedTorque, SlotineLiObject, Teacher
    from bimanual.learn import Ensemble, ResidualController, feature_mask
    if method == "B1":
        return ComputedTorque(_env)
    if method == "B2":
        return SlotineLiObject(_env)
    if method == "Oracle":
        return Teacher(_env)
    # spec: NAME[:path][#M]   e.g. "A2", "A1:models/abl_mlp.pt", "A2#1" (first M ensemble members)
    spec, _, nm = method.partition("#")
    name, _, path = spec.partition(":")
    path = path or model
    if not path.startswith("/"):
        path = os.path.join(os.path.dirname(MODELS), path)
    ens = Ensemble.load(path, n_models=int(nm) if nm else None)
    mask = feature_mask(ens.stats.get("mask", "none"))
    kw = {}
    # gate variants: A2[s][u<thr>]  s = spread-only gate, u<thr> = threshold u0 (default 1)
    if name.startswith("A2") and name != "A2":
        rest = name[2:]
        if rest.startswith("s"):
            kw["gate_mode"] = "sigma"; rest = rest[1:]
        if rest.startswith("u"):
            kw["u0"] = float(rest[1:])
        name = "A2"
    c = ResidualController(_env, ens, gated=(name == "A2"), feat_mask=mask, **kw)
    c.name = method
    return c


def _init(model, seed_offset=0):
    global _env
    torch.set_num_threads(1)
    from bimanual.env import BimanualEnv
    _env = BimanualEnv()
    _env._model = model
    _env._seed_offset = seed_offset


def _job(a):
    scen, seed, method, keep = a
    from bimanual.env import sample_params
    from bimanual.rollout import rollout, metrics
    key = method
    if key not in _ctrls:
        _ctrls[key] = _make(method, _env._model)
    ctrl = _ctrls[key]
    s = 900000 + 1000 * int(scen[1]) + seed + _env._seed_offset
    par = sample_params(np.random.default_rng(s), scen)
    log = rollout(_env, ctrl, par, s)
    m = metrics(log, step_time=3.0 if scen == "S2" else None)
    m.update(scenario=scen, seed=seed, method=method, mass=par["mass"],
             base_off_mm=float(np.linalg.norm(par["base_dp"]) * 1e3))
    tr = None
    if keep:
        tr = {k: log[k] for k in ("t", "tilt", "pos_err", "f_int", "squeeze", "alpha", "box_p")}
        if hasattr(ctrl, "theta"):
            pass
    return m, tr, (scen, seed, method)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["B1", "B2", "A1", "A2", "Oracle"])
    ap.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4", "S5"])
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--model", default=f"{MODELS}/ensemble.pt")
    ap.add_argument("--out", default=f"{RESULTS}/main.csv")
    ap.add_argument("--traces", type=int, default=3, help="keep time series for first N seeds")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed_offset", type=int, default=0, help="use e.g. 500 for tuning seeds disjoint from test seeds")
    a = ap.parse_args()
    jobs = [(sc, s, m, s < a.traces) for sc in a.scenarios for s in range(a.seeds) for m in a.methods]
    # group by method within a worker for controller reuse: interleave scenarios
    t0 = time.time(); rows = []; traces = {}
    with Pool(a.workers, initializer=_init, initargs=(a.model, a.seed_offset)) as pool:
        for i, (m, tr, key) in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            rows.append(m)
            if tr is not None:
                traces["|".join(map(str, key))] = tr
            if (i + 1) % 50 == 0:
                print(f"{i+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "method", "seed"])
    df.to_csv(a.out, index=False)
    np.save(a.out.replace(".csv", "_traces.npy"), traces, allow_pickle=True)
    print("saved", a.out, len(df), "rows")
