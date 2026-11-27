"""Sanity checks: constraint-wrench sign/frame, gravity hold, friction realisation."""
import sys, time, numpy as np; sys.path.insert(0, '.')
from bimanual.env import BimanualEnv, sample_params, internal_force, GRASPS
from bimanual import config as C
import pybullet as p

env = BimanualEnv()
par = sample_params(np.random.default_rng(0), "S1"); par["mass"] = 2.0
par["com"] = np.array([0.02, -0.025, 0.01])
obs = env.reset(par)
Kp, Kd = 400.0, 40.0
t0 = time.time()
for k in range(480):
    st = obs["_true"]; taus = []
    (refs, _) = env.ref_at(0, oracle=True)
    for i in range(2):
        q, dq = st["q"][i], st["dq"][i]
        M = env.orc[i].mass(q); h = env.orc[i].bias(q, dq)
        taus.append(M @ (-Kp * (q - refs[i][0]) - Kd * dq) + h)
    obs = env.step(taus)
print("step time ms", (time.time() - t0) / 480 * 1e3)
st = obs["_true"]
W = st["wrench"]
print("raw constraint states", [np.round(np.array(p.getConstraintState(c, physicsClientId=env.sim)), 3) for c in env.cons])
print("sum hand forces on box", np.round(W[0][:3] + W[1][:3], 3), " expected +m*g z =", 2.0 * 9.81)
ph = [env.orc[i].fk(st["q"][i])[0] for i in range(2)]
print("hand pos", ph, "box", st["box_p"])
# moment balance about box center: hand moments + r x f + c x (m g) = 0
Mtot = sum(W[i][3:] + np.cross(ph[i] - st["box_p"], W[i][:3]) for i in range(2))
print("moment about center from hands", np.round(Mtot, 4), " expected -(c x m g) =", np.round(-np.cross(st["box_R"] @ env.com, 2.0 * C.GRAVITY), 4))
print("internal", internal_force(W, st["box_p"], ph))
print("tilt", np.degrees(np.arccos(st["box_R"][2, 2])))
