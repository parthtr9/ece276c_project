"""Kinematic / dynamic model of one Panda arm living in its own PyBullet client.

The *nominal* model (what the controller believes) and the *oracle* model (true base
pose, used only to build privileged labels) are both instances of this class.
Neither contains the payload, so their dynamics are the payload-free arm."""
import numpy as np
import pybullet as p
import pybullet_data

from . import config as C
from .geom import quat_to_R, R_to_quat, rot_err

REST_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])  # Panda 'ready', gripper down


def reset_base(body, pos, R, cid):
    """resetBasePositionAndOrientation expects the base *inertial* (COM) frame, whereas
    loadURDF takes the link frame. Convert so that the link frame lands at (pos, R)."""
    off = np.array(p.getDynamicsInfo(body, -1, physicsClientId=cid)[3])
    p.resetBasePositionAndOrientation(body, (np.asarray(pos) + R @ off).tolist(),
                                      R_to_quat(R).tolist(), physicsClientId=cid)


class ArmModel:
    def __init__(self, base_pos, base_R, client=None):
        if client is None:
            client = p.connect(p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
            p.setGravity(*C.GRAVITY, physicsClientId=client)
        self.cid = client
        self.base_pos = np.asarray(base_pos, float)
        self.base_R = np.asarray(base_R, float)
        self.body = p.loadURDF("franka_panda/panda.urdf", self.base_pos.tolist(),
                               R_to_quat(self.base_R).tolist(), useFixedBase=True,
                               flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client)
        for l in range(-1, p.getNumJoints(self.body, physicsClientId=client)):
            p.changeDynamics(self.body, l, linearDamping=0, angularDamping=0, jointDamping=0,
                             physicsClientId=client)
        info = [p.getJointInfo(self.body, j, physicsClientId=client) for j in C.ARM_JOINTS]
        self.q_lo = np.array([i[8] for i in info])
        self.q_hi = np.array([i[9] for i in info])
        self.finger = 0.02

    def set_base(self, base_pos, base_R):
        self.base_pos = np.asarray(base_pos, float)
        self.base_R = np.asarray(base_R, float)
        reset_base(self.body, self.base_pos, self.base_R, self.cid)

    # ---- helpers -----------------------------------------------------------
    def _full(self, q7, fill=None):
        f = self.finger if fill is None else fill
        return list(map(float, q7)) + [f, f]

    def set_q(self, q):
        for j, qi in zip(C.ARM_JOINTS, q):
            p.resetJointState(self.body, j, float(qi), physicsClientId=self.cid)
        for j in C.FINGER_JOINTS:
            p.resetJointState(self.body, j, self.finger, physicsClientId=self.cid)

    # ---- kinematics --------------------------------------------------------
    def fk(self, q):
        self.set_q(q)
        s = p.getLinkState(self.body, C.EE_LINK, computeForwardKinematics=True,
                           physicsClientId=self.cid)
        return np.array(s[0]), quat_to_R(s[1])

    def jacobian(self, q):
        z = [0.0] * 9
        Jl, Ja = p.calculateJacobian(self.body, C.EE_LINK, [0, 0, 0], self._full(q), z, z,
                                     physicsClientId=self.cid)
        # PyBullet returns the Jacobian in the *base* frame: rotate to world
        Rb = self.base_R
        return np.vstack([Rb @ np.array(Jl)[:, :7], Rb @ np.array(Ja)[:, :7]])

    # ---- dynamics (payload-free, friction-free) ----------------------------
    def mass(self, q):
        M = np.array(p.calculateMassMatrix(self.body, self._full(q), physicsClientId=self.cid))
        return M[:7, :7]

    def inv_dyn(self, q, dq, ddq):
        tau = p.calculateInverseDynamics(self.body, self._full(q), self._full(dq, 0.0),
                                         self._full(ddq, 0.0), physicsClientId=self.cid)
        return np.array(tau[:7])

    def bias(self, q, dq):
        """C(q,dq)dq + g(q)."""
        return self.inv_dyn(q, dq, np.zeros(7))

    # ---- inverse kinematics (damped least squares, warm-started) ------------
    def ik(self, p_d, R_d, q0, iters=100, tol=1e-7, lam=1e-4):
        q = np.array(q0, float)
        for _ in range(iters):
            pos, R = self.fk(q)
            e = np.concatenate([p_d - pos, -rot_err(R, R_d)])
            if np.linalg.norm(e) < tol:
                break
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            # weak posture term in the null space keeps the elbow sensible
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq += N @ (0.02 * (REST_Q - q))
            q = np.clip(q + dq, self.q_lo + 1e-3, self.q_hi - 1e-3)
        return q

    def ik_track(self, P, Rs, q0):
        """IK along a dense pose sequence, warm-started from the previous solution."""
        Q = np.zeros((len(P), 7))
        q = self.ik(P[0], Rs[0], q0, iters=300)
        for k in range(len(P)):
            q = self.ik(P[k], Rs[k], q, iters=20)
            Q[k] = q
        return Q
