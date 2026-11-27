"""Generate teacher-labelled data.
Round 0: behaviour = B1 + beta*teacher + OU noise, curriculum on randomisation scale.
Round r>0 (DAgger): behaviour = current student (A1) + small noise; labels still from teacher.

usage: python scripts/gen_data.py --round 0 --episodes 240 [--student models/ensemble.pt] [--workers 2]
"""
import argparse, time
import numpy as np
from multiprocessing import Pool
from _common import DATA, MODELS
import torch

_env = None; _student = None


def _init(student_path):
    global _env, _student
    torch.set_num_threads(1)
    from bimanual.env import BimanualEnv
    _env = BimanualEnv()
    if student_path:
        from bimanual.learn import Ensemble, ResidualController
        _student = ResidualController(_env, Ensemble.load(student_path), gated=False)


def _job(a):
    ep, rnd, scale = a
    from bimanual.env import sample_params
    from bimanual.learn import collect_episode
    seed = 100000 * (rnd + 1) + ep
    par = sample_params(np.random.default_rng(seed), "train", scale=scale)
    noise = 1.0 if _student is None else 0.3
    return collect_episode(_env, par, seed, student=_student, noise=noise)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--student", default="")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    # curriculum: randomisation range widens from 50% to 100% (+10% beyond for coverage)
    scales = np.linspace(0.5, 1.1, a.episodes) if a.round == 0 else np.full(a.episodes, 1.1)
    jobs = [(i, a.round, float(scales[i])) for i in range(a.episodes)]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.student,)) as pool:
        out = []
        for i, r in enumerate(pool.imap(_job, jobs)):
            out.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{a.episodes} episodes  {time.time()-t0:.0f}s", flush=True)
    X = np.concatenate([o[0] for o in out]); Y = np.concatenate([o[1] for o in out])
    W = np.concatenate([o[2] for o in out]); L = np.array([len(o[0]) for o in out])
    np.savez_compressed(f"{DATA}/round{a.round}.npz", X=X, Y=Y, W=W, L=L)
    print("saved", X.shape, "label |max| per joint", np.round(np.abs(Y).max(0), 1),
          "label std", np.round(Y.std(0), 2))
