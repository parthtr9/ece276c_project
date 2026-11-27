"""Model checks: ID == M qdd + h, world-frame Jacobian vs finite differences (both arms), IK."""
import sys, numpy as np; sys.path.insert(0, '.')
from bimanual.kin import ArmModel, REST_Q
from bimanual.env import NOMINAL_BASES, GRASPS
from bimanual import config as C
rng = np.random.default_rng(0)
for i, (bp, bR) in enumerate(NOMINAL_BASES):
    m = ArmModel(bp, bR)
    tgt = C.BOX_HOME + GRASPS[i][0]
    q = m.ik(tgt, GRASPS[i][1], REST_Q, iters=300)
    p, R = m.fk(q)
    dq, ddq = rng.normal(size=7), rng.normal(size=7)
    id_err = np.abs(m.inv_dyn(q, dq, ddq) - (m.mass(q) @ ddq + m.bias(q, dq))).max()
    J = m.jacobian(q); eps = 1e-6
    Jn = np.array([(m.fk(q + eps * e)[0] - m.fk(q - eps * e)[0]) / (2 * eps) for e in np.eye(7)]).T
    print(f"arm {i}: IK pos err {np.linalg.norm(p - tgt):.2e}  rot err {np.abs(R - GRASPS[i][1]).max():.2e}  "
          f"ID err {id_err:.1e}  J err {np.abs(J[:3] - Jn).max():.1e}")
    assert np.linalg.norm(p - tgt) < 1e-5 and id_err < 1e-8 and np.abs(J[:3] - Jn).max() < 1e-6
print("ok")
