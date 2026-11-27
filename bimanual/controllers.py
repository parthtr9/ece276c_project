"""Controllers. All output one joint-torque vector per arm.

B1  ComputedTorque      : nominal (payload-free) computed torque + internal-force term
B2  SlotineLiObject     : B1 + object-level Slotine-Li adaptive payload compensation
OR  Teacher             : privileged oracle (true kinematics, payload, friction)
A1  Residual (gate off) : B1 + bounded learned residual
A2  Residual (gate on)  : B1 + alpha_t * bounded learned residual
"""
import numpy as np

from . import config as C
from .geom import grasp_matrix, skew, rot_err


class InternalForceTerm:
    """P(D) regulation of the squeeze along the grasp axis using the (noisy) wrist wrenches.
    Returns the extra wrench each hand should apply on the box."""

    def __init__(self, kp=0.5, kd=0.0, f_des=0.0, tau_filt=0.02):
        self.kp, self.kd, self.f_des = kp, kd, f_des
        self.a = C.DT / (tau_filt + C.DT)
        self.reset()

    def reset(self):
        self.s_f = None
        self.s_prev = 0.0

    def __call__(self, w, d):
        s = 0.5 * (w[0][:3] @ d - w[1][:3] @ d)          # +ve = compression
        self.s_f = s if self.s_f is None else (1 - self.a) * self.s_f + self.a * s
        ds = (self.s_f - self.s_prev) / C.DT
        self.s_prev = self.s_f
        u = self.kp * (self.s_f - self.f_des) + self.kd * ds
        return [np.concatenate([-u * d, np.zeros(3)]), np.concatenate([u * d, np.zeros(3)])]


class ComputedTorque:
    name = "B1"

    def __init__(self, env, kp=C.KP, kd=C.KD, kf=0.5):
        self.env = env
        self.KP, self.KD = np.asarray(kp), np.asarray(kd)
        self.fterm = InternalForceTerm(kp=kf)

    def reset(self):
        self.fterm.reset()

    def ct(self, obs, k):
        """Nominal computed torque for both arms; also returns per-arm Jacobians."""
        refs, _ = self.env.ref_at(k)
        taus, Js = [], []
        for i in range(2):
            m = self.env.nom[i]
            q, dq = obs["q"][i], obs["dq"][i]
            qd, dqd, ddqd = refs[i]
            e, de = q - qd, dq - dqd
            tau = m.mass(q) @ (ddqd - self.KD * de - self.KP * e) + m.bias(q, dq)
            taus.append(tau); Js.append(m.jacobian(q))
        return taus, Js

    def internal(self, obs, Js):
        d = obs["box_R"][:, 0]
        wint = self.fterm(obs["w"], d)
        return [Js[i].T @ wint[i] for i in range(2)]

    def __call__(self, obs, k):
        taus, Js = self.ct(obs, k)
        ti = self.internal(obs, Js)
        self.last = dict(Js=Js)
        return [taus[i] + ti[i] for i in range(2)]


class SlotineLiObject(ComputedTorque):
    """Object-level Slotine-Li adaptation of the payload parameters
    theta = [m, m c_x, m c_y, m c_z] (c in the box frame).

    Wrench the hands must apply on the box (about its geometric center, world frame):
        F = m (a_r - g),   M = (R m c) x (a_r - g)   =>   w = Y(R, a_r) theta
    with reference acceleration a_r = a_d - Lam (v - v_d) and sliding variable
        s = [ (v - v_d) + Lam (p - p_d) ;  omega + Lam_R e_R ].
    Adaptation law  theta_dot = -Gamma Y^T s,  distributed with the grasp-matrix
    pseudo-inverse and mapped to joints with J_i^T. Arm dynamics stay nominal."""
    name = "B2"

    def __init__(self, env, gamma=(30.0, 0.3, 0.3, 0.3), lam=5.0, lam_R=5.0,
                 ks=(60.0, 60.0, 60.0, 4.0, 4.0, 4.0), **kw):
        super().__init__(env, **kw)
        self.Gamma = np.diag(gamma)
        self.lam, self.lam_R = lam, lam_R
        self.Ks = np.diag(ks)
        self.reset()

    def reset(self):
        super().reset()
        self.theta = np.zeros(4)

    @staticmethod
    def regressor(R, a_r):
        ag = a_r - C.GRAVITY
        Y = np.zeros((6, 4))
        Y[:3, 0] = ag
        Y[3:, 1:] = -skew(ag) @ R
        return Y

    def __call__(self, obs, k):
        taus, Js = self.ct(obs, k)
        ti = self.internal(obs, Js)
        _, (pd, vd, ad) = self.env.ref_at(k)
        R = obs["box_R"]
        e_p, e_v = obs["box_p"] - pd, obs["box_v"] - vd
        e_R = rot_err(R, np.eye(3))
        s = np.concatenate([e_v + self.lam * e_p, obs["box_w"] + self.lam_R * e_R])
        a_r = ad - self.lam * e_v
        Y = self.regressor(R, a_r)
        self.theta = self.theta - C.DT * (self.Gamma @ Y.T @ s)
        self.theta[0] = max(self.theta[0], 0.0)
        w_obj = Y @ self.theta - self.Ks @ s
        ph = [self.env.nom[i].fk(obs["q"][i])[0] for i in range(2)]
        W = np.linalg.pinv(grasp_matrix(obs["box_p"], ph)) @ w_obj
        self.last = dict(theta=self.theta.copy(), Js=Js)
        return [taus[i] + ti[i] + Js[i].T @ W[6 * i:6 * i + 6] for i in range(2)]


class Teacher(ComputedTorque):
    """Privileged oracle: true kinematic reference (true base of arm 1), true payload
    feed-forward (distributed internal-force-free) and true friction feed-forward."""
    name = "Oracle"

    def __init__(self, env, fric_eps=0.05, **kw):
        super().__init__(env, **kw)
        self.eps = fric_eps

    def __call__(self, obs, k, return_parts=False):
        env = self.env
        refs, (pd, vd, ad) = env.ref_at(k, oracle=True)
        taus, Js = [], []
        for i in range(2):
            m = env.orc[i]
            q, dq = obs["q"][i], obs["dq"][i]
            qd, dqd, ddqd = refs[i]
            tau = m.mass(q) @ (ddqd - self.KD * (dq - dqd) - self.KP * (q - qd)) + m.bias(q, dq)
            fc, fv = env.par["fc"][i], env.par["fv"][i]
            tau += fc * np.tanh(dqd / self.eps) + fv * dqd
            taus.append(tau); Js.append(m.jacobian(q))
        R = obs["box_R"]
        th = np.concatenate([[env.mass], env.mass * env.com])
        w_obj = SlotineLiObject.regressor(R, ad) @ th
        ph = [env.orc[i].fk(obs["q"][i])[0] for i in range(2)]
        W = np.linalg.pinv(grasp_matrix(obs["box_p"], ph)) @ w_obj
        ti = self.internal(obs, Js)
        self.last = dict(Js=Js)
        return [taus[i] + Js[i].T @ W[6 * i:6 * i + 6] + ti[i] for i in range(2)]
