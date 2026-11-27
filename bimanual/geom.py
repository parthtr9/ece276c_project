"""Small SE(3)/SO(3) helpers (numpy, quaternions in PyBullet xyzw order)."""
import numpy as np
import pybullet as p


def quat_to_R(q):
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)


def R_to_quat(R):
    # robust conversion (Shepperd)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot_err(R, Rd):
    """Orientation error vector (world frame) e = log(R Rd^T) approx: 0.5*vee(R Rd^T - Rd R^T).
    Returns e such that driving e->0 aligns R with Rd (e = R - Rd in so(3))."""
    return log_SO3(R @ Rd.T)


def log_SO3(Re):
    """Rotation vector of Re (robust near pi)."""
    c = np.clip((np.trace(Re) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if np.pi - th < 1e-4:
        # axis from the symmetric part
        A = (Re + np.eye(3)) / 2
        k = np.argmax(np.diag(A))
        ax = A[:, k] / np.sqrt(max(A[k, k], 1e-12))
        return th * ax
    return th / (2 * np.sin(th)) * v


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tilt_deg(R):
    """Angle between body z-axis and world z-axis, degrees."""
    return np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))


def grasp_matrix(p_obj, p_hands):
    """G maps stacked hand wrenches [f1 m1 f2 m2] (world frame, applied at hand points)
    to the net wrench about p_obj."""
    G = np.zeros((6, 6 * len(p_hands)))
    for i, ph in enumerate(p_hands):
        r = ph - p_obj
        G[:3, 6 * i:6 * i + 3] = np.eye(3)
        G[3:, 6 * i:6 * i + 3] = skew(r)
        G[3:, 6 * i + 3:6 * i + 6] = np.eye(3)
    return G
