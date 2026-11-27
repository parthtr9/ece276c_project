# Uncertainty-Gated Learned Residual Dynamics for Bimanual Payload Carrying

ECE 276C (Fall 2026) project, Rylen Sabhlok and Parth Trivedi.

Two Franka Panda arms rigidly hold a box (closed kinematic chain) and carry it along an
object-frame reference while keeping it upright. The real system differs from the
controller's model in three ways: unknown payload mass/COM, unmodeled joint friction, and
an error in the base transform of the second arm. We compare

| Name | Controller |
|---|---|
| **B1** | Joint-space computed torque, nominal (payload-free, friction-free) model, shared object-frame reference, P internal-force term |
| **B2** | B1 + object-level **Slotine–Li** adaptive payload compensation, θ = [m, m·c] |
| **A1** | B1 + bounded learned residual `δτ_max ⊙ tanh(g_θ(h_t))` (GRU over k=32 steps of both arms) |
| **A2** | A1 with the **uncertainty gate** α_t (ensemble spread + wrench-prediction innovation) |
| **Oracle** | Privileged teacher: true kinematics, true payload and friction (upper bound, also the label source) |

Everything runs in simulation (PyBullet + PyTorch, CPU is enough).

## Quick start

```bash
pip install -r requirements.txt
python tests/test_env.py          # constraint-wrench / gravity-hold sanity check
python tests/test_ctrl.py S3      # B1, B2, Oracle on one S3 episode
./run_all.sh                      # full pipeline: data -> train -> DAgger -> eval -> plots -> GIFs (~2 h, 2 cores)
```

Trained models are in `models/` (`ensemble.pt` is the final 5-member ensemble), so you can
skip straight to evaluation:

```bash
cd scripts
python evaluate.py --seeds 50 --out ../results/main.csv      # S1-S5 x 50 seeds x 5 methods
python plots.py --csv ../results/main.csv                     # tables (.md/.tex) + figures (.pdf/.png)
python render.py --method A2 --scenario S3 --seed 0           # GIF for the video
```

## Layout

```
bimanual/
  config.py        constants: timing, layout, randomization ranges, gains, noise, residual bounds
  geom.py          SO(3)/SE(3) helpers, grasp matrix, tilt
  kin.py           ArmModel: FK, Jacobian (world frame), mass matrix, inverse dynamics, DLS IK
  reference.py     min-jerk object trajectory (lift, hold, carry ±y, return), joint references via IK
  env.py           BimanualEnv: truth sim + nominal and oracle models, randomization, sensors, scenarios
  controllers.py   B1 ComputedTorque, B2 SlotineLiObject, Teacher (oracle), InternalForceTerm
  learn.py         features, GRU/MLP/split nets, Ensemble, ResidualController (A1/A2), data collection
  rollout.py       episode loop, metrics (tilt, position, internal force, settling, saturation, latency)
scripts/
  gen_data.py      teacher-labelled data (round 0: B1+β·teacher+OU noise with curriculum; round r: DAgger)
  train.py         ensemble training (MSE on residual / δτ_max + auxiliary next-wrench head)
  calibrate_gate.py closed-loop 95th-percentile calibration of σ0 and w0
  evaluate.py      parallel evaluation over scenarios x seeds x methods -> CSV + traces
  plots.py         mean ± 95% CI tables (markdown + LaTeX) and figures
  render.py        headless GIF rendering
tests/             sanity checks used while building the env
results/           CSVs, tables, figures, GIFs
models/            trained ensembles (+ ablation models)
```

## Setup details (what the paper's Methods section should say)

**Scene.** Two `franka_panda/panda.urdf` arms, bases 0.9 m apart facing each other (arm 1
yawed by π). The box (0.22 × 0.16 × 0.12 m) has handles at ±0.15 m along its x axis; each
hand holds one handle from above through a `JOINT_FIXED` constraint, which closes the
chain. Box-arm collisions are disabled (the constraint is the grasp). Torque control at
240 Hz; fingers are position-held and excluded from control.

**Truth vs. model.** The controller only has a *nominal* model per arm, a separate PyBullet
client with the nominal base pose and no payload or friction. It supplies FK, the world-frame
Jacobian, M(q) and C(q,q̇)q̇+g(q) (`calculateMassMatrix`, `calculateInverseDynamics`). A second
*oracle* model has arm 1's true base and is used only by the teacher.

**Uncertainty, per episode** (`config.RAND`): box mass 0.2–3.0 kg; COM offset up to ±3 cm
per axis; arm 1 base offset up to ±2 cm per axis and ±2° yaw; Coulomb friction 0–1.5 Nm
(joints 1–4) and 0–0.4 Nm (5–7); viscous friction 0–0.5 Nm·s/rad. Coulomb friction is
realized implicitly in the engine (velocity motor with target 0 and max force F_c, so real
stiction), viscous friction through `jointDamping`. Torques are applied with
`TORQUE_CONTROL` on top.

**Sensors.** Joint positions and velocities with Gaussian noise. Box pose and twist (as if
from mocap) with noise. Wrist wrench per hand: the true wrench the hand applies on the box
(from the constraint reaction, world frame) plus 0.5 N / 0.05 Nm Gaussian noise, which
models a calibrated F/T sensor after hand-gravity compensation. S5 triples all noise and
zeroes 5% of wrench samples.

**Reference.** One object trajectory shared by both arms (min-jerk segments): settle 1 s,
lift 10 cm, hold (payload step at 3 s in S2), carry to +12 cm y, carry to −12 cm y, return.
9 s total. Hand targets come from the nominal grasp offsets, and joint references from
damped-least-squares IK in the *nominal* model. With a base error, the two joint references
are kinematically inconsistent, so the arms fight and produce internal force.

**B1.** τ = M̂(q)(q̈_d − K_D ė − K_P e) + ĥ(q,q̇) + Jᵀ w_int with K_P = 400, K_D = 40
(ω_n = 20 rad/s). The internal-force term regulates the measured squeeze along the grasp axis
to 0 (P gain 0.5 on the 20 ms low-passed wrench).

**B2.** Object-level Slotine–Li. Sliding variable s = [ṽ + Λp̃ ; ω + Λ_R e_R]; reference
acceleration a_r = a_d − Λṽ; payload regressor F = m(a_r − g), M = (R mc)×(a_r − g), so
w = Y(R, a_r)θ with θ = [m, mc_x, mc_y, mc_z]. Update law θ̇ = −ΓYᵀs (m projected ≥ 0). The
wrench Yθ̂ − K_s s is distributed with the grasp-matrix pseudo-inverse (internal-force-free)
and mapped through J_iᵀ. Arm dynamics stay nominal. This is a deviation from the proposal's
joint-space form: adapting only the payload at the object level keeps the regressor small
(4 parameters) and well-excited by gravity.

**Teacher / labels.** The teacher is CT with the *true* kinematic reference (IK with arm 1's
true base), the true payload wrench (G⁺ w_obj, internal-force-free), and friction
feed-forward F_c tanh(q̇_d/ε) + F_v q̇_d. The residual label is δ* = τ_teacher − τ_B1,
evaluated on the same noisy observation. This is the proposal's privileged oracle residual,
plus the term K_P M(q_d* − q_d) that removes the base-transform inconsistency. That term is
what lets the student reduce internal force (H1).

**Student.** Input per step (88-d): for each arm q, q̇, previous applied τ, wrist wrench,
e, ė, plus box position and orientation error. GRU (96 hidden) over k = 32 steps, MLP head
→ 14 outputs → tanh, scaled by δτ_max = [40,40,40,40,12,12,12] Nm. Auxiliary head predicts the
next wrist wrenches (12-d). 5 ensemble members with different seeds. Training data: 240
episodes of B1 + β·δ* + OU exploration noise (β ~ U[0,1], randomization range widening from
50% to 110% over the episodes), then one DAgger round of 120 episodes with the student in
the loop (labels always from the teacher). The residual is evaluated at 120 Hz with
zero-order hold.

**Gate (A2).** u_t = max(σ̂_t/σ0, ‖w̃_t‖/w0), with σ̂ the mean ensemble std (in units of
δτ_max) and w̃ the low-passed innovation of the wrench prediction. α_t = sigmoid((u0 − u_t)/s)
with u0 = 1, s = 0.1, low-passed (50 ms). σ0 and w0 are the closed-loop 95th percentiles on
in-distribution episodes with unseen seeds (`calibrate_gate.py`).

**Scenarios** (`env.sample_params`): S1 nominal (0.5 kg, no friction, no offset); S2 payload
step 0.5 → 2.5 kg at 3 s; S3 base offset only; S4 everything randomized; S5 OOD (3.5 kg,
3× noise, 5% wrench dropout, plus S4 randomization); S6 far OOD stress test (5–6 kg, up to 4 cm /
4° base error, 2× friction, S5 noise). Evaluation seeds are disjoint from
training and calibration seeds.

**Metrics.** Box tilt RMS/peak (deg); box position RMS (mm); internal force RMS/peak (N),
where internal force is the null-space component of the true hand wrenches,
(I − G⁺G)W, reported as ‖f1,int − f2,int‖/2; S2 2% settling time (band relative to the
step-induced deviation, 0.2 mm floor, during the 3.0–4.5 s hold) and steady-state error;
torque-saturation steps; controller latency.

## Results (sim, 50 test seeds per scenario, mean ± 95% CI)

Full tables: `results/main_table.md` / `.tex`. Figures: `results/main_bars.pdf`,
`results/main_traces.pdf`. Raw rows: `results/main*.csv`.

| Scenario | Metric | B1 | B2 | **A1** | A2 | A2-tuned | Oracle |
|---|---|---|---|---|---|---|---|
| S3 base offset | internal force RMS [N] | 19.0 ± 2.0 | 19.8 ± 2.1 | **0.78 ± 0.09** | 14.4 ± 3.0 | 0.83 ± 0.17 | 0.27 |
| S3 | box position RMS [mm] | 9.50 ± 0.92 | 7.50 ± 0.94 | **0.77 ± 0.04** | 7.10 ± 1.46 | 0.79 ± 0.07 | 0.05 |
| S4 all randomized | internal force RMS [N] | 21.7 ± 2.4 | 23.0 ± 2.5 | **1.19 ± 0.09** | 19.2 ± 3.1 | 1.19 ± 0.09 | 0.95 |
| S4 | tilt RMS [deg] | 0.34 ± 0.05 | 0.18 ± 0.03 | **0.03 ± 0.00** | 0.30 ± 0.06 | 0.03 ± 0.00 | 0.01 |
| S2 payload step | 2% settling [s] | 0.23 (to 5.3 mm SS error) | 1.01 ± 0.02 | **0.21 (to 0.2 mm)** | 1.31 ± 0.06 | 0.21 | 0 |
| S5 OOD | position RMS [mm] | 13.3 ± 1.3 | 7.4 ± 0.8 | **1.01 ± 0.10** | 13.3 ± 1.2 | 4.7 ± 1.6 | 0.49 |
| S6 far OOD | position RMS [mm] | 23.1 ± 2.1 | 17.3 ± 2.4 | **5.2 ± 0.7** | 22.9 ± 2.1 | 22.9 ± 2.1 | 0.80 |

**What this says (for the Discussion section):**
- **H1 is supported for the learned residual (A1).** Internal force drops about 20× vs B1/B2 in
  S3/S4 and gets close to the oracle. B2 adapts the payload well (best S1/S2 tracking) but
  can't fix the closed-chain kinematic mismatch, so its internal force matches B1's. This is the
  gap the proposal predicted.
- **H2 is supported for A1.** It settles about 5× faster than B2 after the payload step, with
  near-zero steady-state error. B1 "settles" fast but to a 5 mm sag.
- **H3 is not supported.** The gate as specified (σ0, w0 = closed-loop 95th percentiles,
  u0 = 1) closes even in-distribution. Once α drops, the arms fall back to B1 and start
  fighting, the wrench innovation rises, and the gate locks shut. In S5 the innovation term
  mainly picks up the 3× sensor noise. A2-tuned (spread-only uncertainty, u0 = 2, chosen
  on separate tuning seeds 500+, `results/gate_tuning.csv`) costs nothing in-distribution.
  But in S5/S6 it still closes, and **falling back to B1 is worse than trusting the
  residual**, which degrades gracefully out of distribution (S6: 5.2 vs 23 mm). Gating only
  helps when the fallback beats the learned policy out of distribution. A better fallback would be
  B2 or a residual shrunk toward its last trusted value.
- **Cost.** A1/A2 run at about 2.3 ms per control step on one CPU core (5-model ensemble at
  120 Hz), vs 0.14 ms for B1. That's still inside the 4.2 ms budget at 240 Hz.
- In S1 (nothing wrong with the model) A1 tracks slightly worse than B2 (0.65 vs 0.15 mm).
  The residual's small bias shows up when there's nothing to correct.

**Ablations** (S4 / S5, 20 seeds, internal force RMS [N]; `results/ablations_table.md`).
Ablation models are 2-member ensembles trained for 3 epochs, vs. 5 × 6 for A1:

| Variant | S4 | S5 |
|---|---|---|
| A1 (GRU, k=32, M=5, partner + wrench inputs) | **1.10 ± 0.13** | **1.80 ± 0.18** |
| no wrench input | 1.65 ± 0.19 | 2.22 ± 0.28 |
| no partner (one GRU per arm, own-arm inputs) | 1.39 ± 0.19 | 2.39 ± 0.22 |
| history k = 8 | 1.27 ± 0.16 | 2.00 ± 0.19 |
| MLP encoder instead of GRU | 1.24 ± 0.15 | 1.93 ± 0.23 |
| ensemble M = 1 / M = 3 | 1.16 / 1.12 | 2.02 / 1.82 |

The wrist wrench and the partner's state matter most, which supports the "partner-aware"
design argument. The effects are modest next to the 20× gap to the baselines, because the
teacher-student labels already make the problem fairly easy.

## Implementation gotchas we hit (worth knowing)

- `p.calculateJacobian` returns the Jacobian in the **base frame**, not world. It is rotated
  in `kin.py`. This matters for arm 1 (yawed by π).
- `p.resetBasePositionAndOrientation` sets the base **inertial (COM)** frame, but `loadURDF`
  takes the link frame. The Panda's link0 COM is 5 cm up, so resetting naively drops the arm
  5 cm. See `kin.reset_base`.
- `p.getConstraintState` on a fixed constraint gives the linear reaction in the world frame
  but the angular part in the **parent-link frame** (checked against static force and moment
  balance with an offset COM in `tests/test_env.py`).
- `getLinkState` link-frame position `[4]` vs COM `[0]` differ for the grasp-target link.
  The Jacobian matches `[0]`.
- Explicit tanh Coulomb friction at 240 Hz chatters on the light wrist joints. Use the
  engine's velocity motor with target 0 instead.

## Hardware (later)

The code is sim-only. Two real UR5e arms are available. To transfer: swap `ArmModel` for a UR5e
URDF model, replace `BimanualEnv.step/observe` with the RTDE torque/F-T interface, and
retrain the residual in a matching UR5e sim. The controllers and learning code don't depend
on the Panda.
