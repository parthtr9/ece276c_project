import sys, numpy as np, torch; sys.path.insert(0, '.')
torch.set_num_threads(1)
from bimanual.env import BimanualEnv, sample_params
from bimanual.controllers import ComputedTorque, SlotineLiObject, Teacher
from bimanual.learn import Ensemble, ResidualController
from bimanual.rollout import rollout, metrics
path = sys.argv[1]; scs = sys.argv[2:] or ["S3", "S4", "S2"]
env = BimanualEnv(); ens = Ensemble.load(path)
for sc in scs:
    for s in range(2):
        par = sample_params(np.random.default_rng(900 + s), sc)
        for c in [ComputedTorque(env), ResidualController(env, ens)]:
            m = metrics(rollout(env, c, par, 900 + s), step_time=3.0 if sc == "S2" else None)
            print(sc, s, c.name, {k: round(v, 2) for k, v in m.items() if k in ("tilt_rms", "pos_rms", "fint_rms", "fint_peak", "sat", "lat_ms", "settle_s", "step_ss_mm")}, m["failed"])
