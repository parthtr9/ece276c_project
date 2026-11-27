"""Global constants for the bimanual payload-carrying setup."""
import numpy as np

DT = 1.0 / 240.0
GRAVITY = np.array([0.0, 0.0, -9.81])

# Arm layout: arm 0 at -x facing +x, arm 1 at +x facing -x
BASE_SEPARATION = 0.9          # m between the two arm bases
BOX_SIZE = np.array([0.22, 0.16, 0.12])   # x (between hands), y, z  [m]
BOX_HOME = np.array([0.0, 0.0, 0.45])     # geometric center at t=0
HANDLE_X = 0.15                           # grasp points at (-/+HANDLE_X, 0, 0) in box frame (handles)

N_ARM = 7                      # actuated arm joints
ARM_JOINTS = list(range(7))
FINGER_JOINTS = [9, 10]
MOVABLE = ARM_JOINTS + FINGER_JOINTS   # PyBullet DOF order for ID / mass matrix
EE_LINK = 11                   # panda_grasptarget
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)

# Nominal randomization ranges (proposal Sec. IV)
RAND = dict(
    mass=(0.2, 3.0),           # kg
    com_max=0.03,              # m, per-axis uniform in [-com_max, com_max]
    base_pos_max=0.02,         # m, per-axis (x, y, z)
    base_yaw_max=np.radians(2.0),
    fc_big=(0.0, 1.5),         # Coulomb friction, joints 1-4  [Nm]
    fc_small=(0.0, 0.4),       # Coulomb friction, joints 5-7  [Nm]
    fv=(0.0, 0.5),             # viscous [Nm s/rad]
)

# Sensor noise
NOISE = dict(q=1e-4, dq=2e-3, force=0.5, torque=0.05, obj_pos=5e-4, obj_rot=1e-3)

# Default PD gains for joint-space computed torque
KP = np.full(7, 400.0)          # omega_n = 20 rad/s (inertia-scaled by computed torque)
KD = 2.0 * np.sqrt(KP)

# Residual bounds
DTAU_MAX = np.array([40, 40, 40, 40, 12, 12, 12], dtype=float)
