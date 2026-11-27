"""Closed-loop calibration of the gate scales sigma_0 and w_0: run A1 on in-distribution
episodes (unseen seeds), take the 95th percentile of ensemble spread and of the filtered
wrench innovation, and write them into the model file.

usage: python scripts/calibrate_gate.py --model models/ensemble.pt --episodes 12"""
import argparse
import numpy as np
from multiprocessing import Pool
from _common import MODELS
import torch

_env = _ctrl = None


def _init(path):
    global _env, _ctrl
    torch.set_num_threads(1)
    from bimanual.env import BimanualEnv
    from bimanual.learn import Ensemble, ResidualController
    _env = BimanualEnv(); _ctrl = ResidualController(_env, Ensemble.load(path), gated=False)


def _job(i):
    from bimanual.env import sample_params
    from bimanual.rollout import rollout
    seed = 700000 + i
    rollout(_env, _ctrl, sample_params(np.random.default_rng(seed), "train"), seed)
    return np.array(_ctrl.gate_log[20:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{MODELS}/ensemble.pt")
    ap.add_argument("--episodes", type=int, default=12)
    a = ap.parse_args()
    with Pool(2, initializer=_init, initargs=(a.model,)) as pool:
        G = np.concatenate(pool.map(_job, range(a.episodes)))
    d = torch.load(a.model, weights_only=False)
    d["stats"]["sig0"] = float(np.percentile(G[:, 0], 95))
    d["stats"]["inn0"] = float(np.percentile(G[:, 1], 95))
    torch.save(d, a.model)
    print("sig0", d["stats"]["sig0"], "inn0", d["stats"]["inn0"],
          "median", np.median(G, 0))
