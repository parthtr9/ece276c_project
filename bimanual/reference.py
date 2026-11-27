"""Object-frame reference trajectory (shared by both arms) and joint-space references."""
import numpy as np

from . import config as C

# (t_end, displacement from BOX_HOME) ; min-jerk between consecutive waypoints
WAYPOINTS = [
    (1.0, [0.0, 0.0, 0.00]),    # settle
    (2.5, [0.0, 0.0, 0.10]),    # lift
    (4.5, [0.0, 0.0, 0.10]),    # hold (payload step happens at 3.0 s in S2)
    (6.0, [0.0, 0.12, 0.10]),   # carry +y
    (7.5, [0.0, -0.12, 0.08]),  # carry -y
    (9.0, [0.0, 0.0, 0.00]),    # return and lower
]
T_END = WAYPOINTS[-1][0]


def _minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4), (60 * s - 180 * s**2 + 120 * s**3)


def object_reference(dt=C.DT, T=T_END):
    """Returns t, p (N,3), v (N,3), a (N,3) of the box geometric center; R_d = I throughout."""
    t = np.arange(0.0, T + 1e-9, dt)
    P = np.zeros((len(t), 3)); V = np.zeros_like(P); A = np.zeros_like(P)
    t0, x0 = 0.0, np.zeros(3)
    for (t1, x1) in WAYPOINTS:
        x1 = np.asarray(x1, float)
        m = (t >= t0) & (t <= t1)
        D = t1 - t0
        s = (t[m] - t0) / D
        f, fd, fdd = _minjerk(s)
        P[m] = x0 + np.outer(f, x1 - x0)
        V[m] = np.outer(fd / D, x1 - x0)
        A[m] = np.outer(fdd / D**2, x1 - x0)
        t0, x0 = t1, x1
    return t, P + C.BOX_HOME, V, A


def hand_targets(P_obj, R_obj, grasps):
    """grasps: list of (g_pos (3,), g_R (3,3)) in the object frame."""
    out = []
    for gp, gR in grasps:
        out.append((P_obj + (R_obj @ gp), R_obj @ gR))
    return out


def joint_reference(model, P_hand, R_hand, q0, dt=C.DT):
    """IK along the hand path; finite-difference velocities and accelerations."""
    Rs = [R_hand] * len(P_hand)
    Q = model.ik_track(P_hand, Rs, q0)
    dQ = np.gradient(Q, dt, axis=0)
    ddQ = np.gradient(dQ, dt, axis=0)
    return Q, dQ, ddQ
