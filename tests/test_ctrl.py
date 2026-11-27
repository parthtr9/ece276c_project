import sys, time, numpy as np; sys.path.insert(0, '.')
from bimanual.env import BimanualEnv, sample_params
from bimanual.controllers import ComputedTorque, SlotineLiObject, Teacher
from bimanual.rollout import rollout, metrics
env = BimanualEnv()
for sc in sys.argv[1:] or ["S1", "S2", "S3", "S4"]:
    par = sample_params(np.random.default_rng(3), sc)
    for C_ in [ComputedTorque, SlotineLiObject, Teacher]:
        c = C_(env); t = time.time()
        log = rollout(env, c, par, seed=1)
        m = metrics(log, step_time=3.0 if sc == "S2" else None)
        print(sc, c.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()},
              "theta", np.round(getattr(c, 'theta', []), 3), "mass", round(par['mass'], 2), "%.1fs" % (time.time() - t))
