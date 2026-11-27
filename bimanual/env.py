"""Bimanual payload-carrying environment (PyBullet, two Franka Pandas, closed chain).

Truth vs. model
---------------
* ``self.sim``          : the "real" system. Arm 1's base carries an unknown offset, the
                          box has unknown mass / COM, joints have Coulomb + viscous friction.
* ``self.nom[i]``       : nominal ArmModel (nominal bases, no payload, no friction). This is
                          everything the controllers are allowed to use.
* ``self.orc[i]``       : oracle ArmModel (true bases) used only for privileged labels.

Friction is realised inside the physics engine (implicit): Coulomb via a velocity motor
with target 0 and max force Fc, viscous via PyBullet jointDamping. Commanded torques are
applied with TORQUE_CONTROL on top. This avoids the explicit-integration chatter of a
hand-written tanh friction model at 240 Hz.
"""
import numpy as np
import pybullet as p
import pybullet_data

from . import config as C
from .geom import Rx, Rz, quat_to_R, R_to_quat, grasp_matrix, tilt_deg, rot_err
from .kin import ArmModel, REST_Q, reset_base
from . import reference as ref

GRASPS = [  # (position, orientation) of each grasp target in the box frame
    (np.array([-C.HANDLE_X, 0.0, 0.0]), Rx(np.pi)),
    (np.array([+C.HANDLE_X, 0.0, 0.0]), Rz(np.pi) @ Rx(np.pi)),
]
NOMINAL_BASES = [
    (np.array([-C.BASE_SEPARATION / 2, 0.0, 0.0]), np.eye(3)),
    (np.array([+C.BASE_SEPARATION / 2, 0.0, 0.0]), Rz(np.pi)),
]


def sample_params(rng, scenario="S4", scale=1.0):
    """Draw one episode's hidden parameters. ``scale`` shrinks ranges (curriculum)."""
    R = C.RAND
    lo, hi = R["mass"]
    mid = 0.5 * (lo + hi)
    par = dict(
        mass=float(rng.uniform(mid - scale * (mid - lo), mid + scale * (hi - mid))),
        com=rng.uniform(-1, 1, 3) * R["com_max"] * scale,
        base_dp=rng.uniform(-1, 1, 3) * R["base_pos_max"] * scale,
        base_dyaw=float(rng.uniform(-1, 1) * R["base_yaw_max"] * scale),
        fc=np.stack([np.concatenate([rng.uniform(*R["fc_big"], 4), rng.uniform(*R["fc_small"], 3)])
                     for _ in range(2)]) * scale,
        fv=rng.uniform(*R["fv"], (2, 7)) * scale,
        noise_scale=1.0, dropout=0.0, step=None,
    )
    sc = scenario
    if sc == "S1":     # nominal: light known-ish payload, no friction, no offset
        par.update(mass=0.5, com=np.zeros(3), base_dp=np.zeros(3), base_dyaw=0.0,
                   fc=np.zeros((2, 7)), fv=np.zeros((2, 7)))
    elif sc == "S2":   # payload step 0.5 -> 2.5 kg at t = 3 s, nothing else
        par.update(mass=0.5, com=np.zeros(3), base_dp=np.zeros(3), base_dyaw=0.0,
                   fc=np.zeros((2, 7)), fv=np.zeros((2, 7)), step=(3.0, 2.5))
    elif sc == "S3":   # base-transform error only (payload light, no friction)
        par.update(mass=0.5, com=np.zeros(3), fc=np.zeros((2, 7)), fv=np.zeros((2, 7)))
    elif sc == "S4":   # everything randomized
        pass
    elif sc == "S5":   # out of distribution
        par.update(mass=3.5, noise_scale=3.0, dropout=0.05)
    elif sc == "S6":   # far out of distribution (stress test for the gate)
        par.update(mass=float(rng.uniform(5.0, 6.0)), noise_scale=3.0, dropout=0.05,
                   base_dp=rng.uniform(-1, 1, 3) * 0.04, base_dyaw=float(rng.uniform(-1, 1) * np.radians(4)),
                   fc=par["fc"] * 2.0)
    elif sc == "train":
        if rng.uniform() < 0.3:   # sometimes include a payload step
            par["step"] = (float(rng.uniform(2.0, 5.0)), float(rng.uniform(*C.RAND["mass"])))
    return par


class BimanualEnv:
    def __init__(self, gui=False, seed=0):
        self.sim = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.sim)
        p.setGravity(*C.GRAVITY, physicsClientId=self.sim)
        p.setTimeStep(C.DT, physicsClientId=self.sim)
        p.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=self.sim)
        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.sim)   # visual only
        self.arms = []
        for bp, bR in NOMINAL_BASES:
            a = p.loadURDF("franka_panda/panda.urdf", bp.tolist(), R_to_quat(bR).tolist(),
                           useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
                           physicsClientId=self.sim)
            for l in range(-1, p.getNumJoints(a, physicsClientId=self.sim)):
                p.changeDynamics(a, l, linearDamping=0, angularDamping=0, jointDamping=0,
                                 physicsClientId=self.sim)
            self.arms.append(a)
        p.setCollisionFilterPair(self.arms[0], self.arms[1], -1, -1, 0, physicsClientId=self.sim)
        self.nom = [ArmModel(bp, bR) for bp, bR in NOMINAL_BASES]
        self.orc = [ArmModel(bp, bR) for bp, bR in NOMINAL_BASES]
        self.box = None
        self.cons = []
        self.rng = np.random.default_rng(seed)
        # nominal reference is the same for every episode: compute once
        self.t_ref, self.P_obj, self.V_obj, self.A_obj = ref.object_reference()
        self.ref_nom = [self._joint_ref(self.nom[i], i) for i in range(2)]

    # ------------------------------------------------------------------ setup
    def _joint_ref(self, model, i):
        P_h, R_h = ref.hand_targets(self.P_obj, np.eye(3), [GRASPS[i]])[0]
        return ref.joint_reference(model, P_h, R_h, REST_Q)

    def reset(self, params, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.par = params
        self.k = 0
        self.t = 0.0
        self.sat_events = 0
        # true base of arm 1
        bp, bR = NOMINAL_BASES[1]
        self.true_base1 = (bp + params["base_dp"], Rz(params["base_dyaw"]) @ bR)
        reset_base(self.arms[1], self.true_base1[0], self.true_base1[1], self.sim)
        self.orc[1].set_base(*self.true_base1)
        # oracle joint reference (true kinematics) for privileged labels
        self.ref_orc = [self.ref_nom[0], self._joint_ref(self.orc[1], 1)]
        # place arms at the TRUE configuration that grasps the box at its start pose
        for i in range(2):
            q0 = self.ref_orc[i][0][0]
            for j, qj in zip(C.ARM_JOINTS, q0):
                p.resetJointState(self.arms[i], j, float(qj), 0.0, physicsClientId=self.sim)
            for j in C.FINGER_JOINTS:
                p.resetJointState(self.arms[i], j, 0.02, 0.0, physicsClientId=self.sim)
            # friction: Coulomb via velocity motor (implicit), viscous via joint damping
            p.setJointMotorControlArray(self.arms[i], C.ARM_JOINTS, p.VELOCITY_CONTROL,
                                        targetVelocities=[0] * 7,
                                        forces=params["fc"][i].tolist(), physicsClientId=self.sim)
            for j in C.ARM_JOINTS:
                p.changeDynamics(self.arms[i], j, jointDamping=float(params["fv"][i][j]),
                                 physicsClientId=self.sim)
            p.setJointMotorControlArray(self.arms[i], C.FINGER_JOINTS, p.POSITION_CONTROL,
                                        targetPositions=[0.02, 0.02], forces=[50, 50],
                                        physicsClientId=self.sim)
        self._make_box(params["mass"], params["com"])
        self.tau_prev = [np.zeros(7), np.zeros(7)]
        self.w_prev = [np.zeros(6), np.zeros(6)]
        return self.observe()

    def _make_box(self, mass, com):
        for c in self.cons:
            p.removeConstraint(c, physicsClientId=self.sim)
        if self.box is not None:
            p.removeBody(self.box, physicsClientId=self.sim)
        he = (C.BOX_SIZE / 2).tolist()
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he, physicsClientId=self.sim)
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * 3,
            halfExtents=[he, [0.03, 0.012, 0.012], [0.03, 0.012, 0.012]],
            visualFramePositions=[[0, 0, 0], [-C.HANDLE_X + 0.01, 0, 0], [C.HANDLE_X - 0.01, 0, 0]],
            rgbaColors=[[0.85, 0.55, 0.2, 1], [0.2, 0.2, 0.2, 1], [0.2, 0.2, 0.2, 1]],
            physicsClientId=self.sim)
        self.com = np.asarray(com, float)
        self.box = p.createMultiBody(mass, col, vis, self.P_obj[0].tolist(), [0, 0, 0, 1],
                                     baseInertialFramePosition=self.com.tolist(),
                                     physicsClientId=self.sim)
        p.changeDynamics(self.box, -1, linearDamping=0, angularDamping=0, physicsClientId=self.sim)
        for a in self.arms:
            for l in range(-1, p.getNumJoints(a, physicsClientId=self.sim)):
                p.setCollisionFilterPair(a, self.box, l, -1, 0, physicsClientId=self.sim)
        self.cons = []
        bpos, bq = p.getBasePositionAndOrientation(self.box, physicsClientId=self.sim)
        inv_p, inv_q = p.invertTransform(bpos, bq)
        for a in self.arms:
            s = p.getLinkState(a, C.EE_LINK, computeForwardKinematics=True, physicsClientId=self.sim)
            rel_p, rel_q = p.multiplyTransforms(inv_p, inv_q, s[0], s[1])   # hand in box-COM frame
            c = p.createConstraint(a, C.EE_LINK, self.box, -1, p.JOINT_FIXED, [0, 0, 0],
                                   [0, 0, 0], rel_p, [0, 0, 0, 1], rel_q, physicsClientId=self.sim)
            p.changeConstraint(c, maxForce=5000, physicsClientId=self.sim)
            self.cons.append(c)
        self.mass = mass

    # ---------------------------------------------------------------- stepping
    def step(self, taus):
        taus = [np.asarray(t, float) for t in taus]
        applied = []
        for i in range(2):
            tc = np.clip(taus[i], -C.TAU_MAX, C.TAU_MAX)
            if np.any(np.abs(taus[i]) > C.TAU_MAX):
                self.sat_events += 1
            applied.append(tc)
            p.setJointMotorControlArray(self.arms[i], C.ARM_JOINTS, p.TORQUE_CONTROL,
                                        forces=tc.tolist(), physicsClientId=self.sim)
        p.stepSimulation(physicsClientId=self.sim)
        self.k += 1
        self.t = self.k * C.DT
        st = self.par.get("step")
        if st is not None and abs(self.t - st[0]) < 0.5 * C.DT:
            self._change_mass(st[1])
        self.tau_prev = applied
        return self.observe()

    def _change_mass(self, m):
        info = p.getDynamicsInfo(self.box, -1, physicsClientId=self.sim)
        I = np.array(info[2]) * (m / self.mass)
        p.changeDynamics(self.box, -1, mass=m, localInertiaDiagonal=I.tolist(),
                         physicsClientId=self.sim)
        self.mass = m

    # ------------------------------------------------------------ measurements
    def true_state(self):
        q, dq = [], []
        for a in self.arms:
            js = p.getJointStates(a, C.ARM_JOINTS, physicsClientId=self.sim)
            q.append(np.array([s[0] for s in js])); dq.append(np.array([s[1] for s in js]))
        cpos, cq = p.getBasePositionAndOrientation(self.box, physicsClientId=self.sim)
        v, w = p.getBaseVelocity(self.box, physicsClientId=self.sim)
        R = quat_to_R(cq)
        center = np.array(cpos) - R @ self.com
        vc = np.array(v) - np.cross(np.array(w), R @ self.com)
        wr = self.hand_wrenches()
        return dict(q=q, dq=dq, box_p=center, box_R=R, box_v=vc, box_w=np.array(w), wrench=wr,
                    box_com=np.array(cpos))

    def hand_wrenches(self):
        """Wrench each hand applies ON the box, world frame, about the grasp point.
        Derived from the fixed-constraint reaction (verified in tests/test_env.py)."""
        out = []
        for a, c in zip(self.arms, self.cons):
            f = np.array(p.getConstraintState(c, physicsClientId=self.sim))
            # Empirically (tests/test_env.py): the linear part is the reaction on the hand in
            # WORLD frame, the angular part is expressed in the HAND (parent link) frame.
            # The box receives the opposite wrench.
            Rh = quat_to_R(p.getLinkState(a, C.EE_LINK, physicsClientId=self.sim)[5])
            out.append(np.concatenate([-f[:3], -Rh @ f[3:]]))
        return out

    def observe(self):
        """Noisy observation available to controllers."""
        st = self.true_state()
        ns = self.par["noise_scale"]
        N = C.NOISE
        r = self.rng
        obs = dict(t=self.t, q=[], dq=[], w=[], tau=self.tau_prev)
        for i in range(2):
            obs["q"].append(st["q"][i] + r.normal(0, N["q"] * ns, 7))
            obs["dq"].append(st["dq"][i] + r.normal(0, N["dq"] * ns, 7))
            w = st["wrench"][i] + np.concatenate([r.normal(0, N["force"] * ns, 3),
                                                  r.normal(0, N["torque"] * ns, 3)])
            if self.par["dropout"] > 0 and r.uniform() < self.par["dropout"]:
                w = np.zeros(6)
            obs["w"].append(w)
        obs["box_p"] = st["box_p"] + r.normal(0, N["obj_pos"] * ns, 3)
        obs["box_R"] = st["box_R"]
        obs["box_v"] = st["box_v"] + r.normal(0, N["obj_pos"] * 10 * ns, 3)
        obs["box_w"] = st["box_w"] + r.normal(0, N["obj_rot"] * 10 * ns, 3)
        obs["_true"] = st
        return obs

    # -------------------------------------------------------------- references
    def ref_at(self, k, oracle=False):
        k = min(k, len(self.t_ref) - 1)
        R = self.ref_orc if oracle else self.ref_nom
        return [(R[i][0][k], R[i][1][k], R[i][2][k]) for i in range(2)], \
            (self.P_obj[k], self.V_obj[k], self.A_obj[k])

    @property
    def n_steps(self):
        return len(self.t_ref)


def internal_force(wrenches, p_obj, p_hands):
    """Internal (null-space of G) part of the hand wrenches: returns (squeeze along the
    grasp axis [N, +ve = compression], norm of internal force vector [N])."""
    G = grasp_matrix(p_obj, p_hands)
    W = np.concatenate(wrenches)
    W_int = W - np.linalg.pinv(G) @ (G @ W)
    d = p_hands[1] - p_hands[0]
    d /= np.linalg.norm(d)
    squeeze = 0.5 * (W_int[0:3] @ d - W_int[6:9] @ d)
    f_int = np.linalg.norm(W_int[0:3] - W_int[6:9]) / 2
    return squeeze, f_int
