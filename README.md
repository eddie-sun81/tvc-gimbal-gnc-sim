# 6-DOF TVC Gimbal & EKF/LQR Flight Computer Simulation Suite

A from-scratch, verified GNC simulation of a **64–70 mm EDF thrust-vector-control hover testbed**
(1.8 kg, T/W = 1.4): nonlinear quaternion 6-DOF dynamics, a 400 Hz error-state EKF, a cascaded-PID
baseline vs an LQR attitude controller with anti-windup, a gimbal linkage tolerance stack-up, and a
100-run Monte Carlo with fault injection. Pure Python (`numpy`/`scipy`/`matplotlib`/`pandas`).

> **Every number below is rendered by `src/make_docs.py` from `results/*.json|csv` written by the
> solvers** — nothing is typed in by hand. Re-run the pipeline and this file updates itself.

## Headline results

| | PID (cascaded) | LQR |
|---|---|---|
| Rise time, 8° step (nominal) | 0.51 s | 0.33 s |
| Overshoot (nominal) | 0.3 % | 0.0 % |
| Settling time ±10 % (nominal) | 0.60 s | 0.41 s |
| Phase margin incl. 15 ms delay | 40.7° | 44.6° |
| Gain margin incl. delay | 10.0 dB | 9.0 dB |
| Loop gain at 70 Hz bending mode | -46 dB | -49 dB |
| Yaw-plane peak tilt, 0.15 N·m torque step | 3.31° | 3.78° |
| Peak gimbal deflection (limit 15°) | 4.2° | 5.4° |
| **Monte Carlo pass rate** (100 runs) | **100 %** | **98 %** |

Honest read of the table: LQR is faster and has more phase margin; the tuned cascaded PID rejects the
torque step faster and has a tighter pointing dispersion under the Monte Carlo disturbances. Neither
is "better" outright — the LQR's slow integral mode (`-1.35` rad/s)
is the price of its low-bandwidth, high-margin weighting. Both exceed the 95 % pass-rate requirement as observed; with only 100 runs, the 95 % confidence lower bound on the LQR rate (93 %) does not by itself demonstrate it.

### Monte Carlo summary (100 runs per controller, mean ± std, 95th percentile)

| Metric | PID | LQR | Requirement |
|---|---|---|---|
| Rise time 10-90 % [s] | 0.46 ± 0.09 (p95 0.62) | 0.35 ± 0.11 (p95 0.47) |  |
| Overshoot [%] | 0.7 ± 1.0 (p95 3.0) | 0.2 ± 0.6 (p95 1.4) | < 25 |
| Settling time ±10 % [s] | 0.55 ± 0.09 (p95 0.72) | 0.43 ± 0.14 (p95 0.64) | < 1.0 |
| RMS pointing error [deg] | 0.32 ± 0.09 (p95 0.48) | 0.39 ± 0.12 (p95 0.57) | < 1.0 |
| Peak pointing error [deg] | 0.72 ± 0.29 (p95 1.30) | 0.91 ± 0.43 (p95 1.71) | < 2.5 |
| Peak gimbal deflection [deg] | 4.3 ± 0.9 (p95 5.7) | 5.4 ± 1.0 (p95 6.8) | < 15 (limit) |
| **Requirement pass rate** | **100 %** (95 % CI lower bound 96 %) | **98 %** (95 % CI lower bound 93 %) | ≥ 95 % |
| Stable runs | 100 % | 100 % | 100 % |

Dispersions per run: CG/thrust-line offset ±5 mm (x, y), mass ±10 % (inertia scales), 3–9 m/s
1-cos lateral gust at a random heading, a 200 ms IMU dropout, gimbal backlash drawn between the RSS and
worst-case stack-up values, random gyro/accel biases and noise, and an injected ~70 Hz bending mode.
Pass = stable **and** RMS pointing < 1.0° **and** peak pointing < 2.5° **and**
settling < 1.0 s **and** overshoot < 25 %. Full per-run data: `results/monte_carlo.csv`.
Pointing error is the angle between the body thrust axis and the commanded axis, over t ≥ 3.0 s
(includes the dropout and the gust). Step metrics use the window before the faults begin.

## Figures

### 1. PID vs LQR step / disturbance response
![Step response](figures/01_step_response_pid_vs_lqr.png)

### 2. EKF attitude error vs ±3σ, with a 200 ms IMU dropout
![EKF bounds](figures/02_ekf_estimation_bounds.png)

EKF errors stay inside ±3σ for 100 % (roll axis) and 100 % (pitch axis) of
samples after t = 1 s; RMS error 0.15° / 0.13°. During the dropout σ grows from
0.19° to 0.43° and recovers to within 1.2× of its pre-dropout value in 0.62 s.

### 3. Monte Carlo dispersion
![Monte Carlo](figures/03_monte_carlo_dispersion.png)

### 4. Gimbal kinematics, tolerance stack-up, structural-mode margin
![Gimbal kinematics and stack-up](figures/04_gimbal_kinematics_stackup.png)

Linkage backlash: worst case **0.276°**, RSS **0.127°** vs the
0.30° limit (0.024° worst-case margin). Servo torque safety factor
4.2 (≥ 2 required). Linkage mode 58 Hz vs servo bandwidth
25 Hz vs control crossover 2.5 Hz.

| Contributor | Play at pushrod [mm] | Gimbal angle [deg] |
|---|---|---|
| Servo gear backlash (0.12 deg @ horn) | 0.0251 | 0.096 |
| Horn ball-link clearance | 0.0120 | 0.046 |
| Gimbal-arm ball-link clearance | 0.0120 | 0.046 |
| Clevis / thread slack | 0.0080 | 0.031 |
| Gimbal bearing radial play | 0.0100 | 0.038 |
| Fastener preload relief (creep) | 0.0050 | 0.019 |

> The tolerance inputs are an **assumed design budget** (editable in `src/tolerance_stack.py`), not
> measurements of real hardware.

## Governing equations

**Attitude kinematics / dynamics** (body z = thrust axis, quaternion `q` body→inertial):

```
q̇ = ½ q ⊗ [0, ω]
I ω̇ = r × F_thrust + r_cp × F_aero + τ_vane + τ_dist − ω × Iω
F_thrust = T · [−sin g_y,  sin g_x cos g_y,  cos g_x cos g_y],   r = [c_x, c_y, −L]
m v̇ = R(q)(F_thrust + F_aero) − m g ẑ,     F_aero = −½ρ·CdA ∘ |v_rel| v_rel
```

**Actuator**: `g̈ = ωₙ²(g_cmd − g) − 2ζωₙ ġ`, `|g| ≤ 15°`, `|ġ| ≤ 350°/s`, 15 ms command delay,
play/backlash deadband, thrust lag τ = 60 ms. Bending mode: `η̈ + 2ζω_b η̇ + ω_b² η = κF_lat + exc(t)`, gyro sees `ω + η̇`.

**Small-angle hover plant** (each tilt axis): `ë = B u`, `B = L·m g / I = 144 rad/s² per rad`.

**EKF** (15-state error-state, 400 Hz, `δx = [δθ, δv, δp, δb_g, δb_a]`):

```
ḋθ = −[ω−b_g]× δθ − δb_g           δv̇ = −R[f−b_a]× δθ − R δb_a           δṗ = δv
P⁺ = (I−KH) P (I−KH)ᵀ + K R Kᵀ,    q ← q ⊗ exp(δθ)
```
Aiding (50 Hz): barometer altitude + horizontal velocity. **Design note:** under thrust the
accelerometer reads the thrust specific force (always ≈ body z), so tilt and gyro bias are *unobservable*
from IMU + baro alone; the horizontal-velocity aid (optical-flow/mocap class sensor) is an addition to the
specified sensor set that makes tilt observable (tilt error ε → lateral acceleration error g·ε → velocity
innovation). During IMU dropout the filter holds the last sample, inflates process noise, and the
controllers hold a filtered trim command with integrators frozen.

**LQR** (per axis, `x = [∫e, e, ω]`, `ẋ = Ax + Bu`): minimise `∫ xᵀQx + uᵀRu` with Bryson weights
`Q = diag(1/zᵢ², 1/e_max², 1/ω_max²)`, `R = 1/u_max²` → `u = −Kx`,
`K = [0.654, 0.647, 0.129]`. Anti-windup: back-calculation
(`ż = e + (u_sat − u)/(K_I T_t)`), a state clamp, and integration of the error w.r.t. a smoothed reference.
**PID**: attitude P → rate PI(D) cascade with the same back-calculation anti-windup. Tilt error is computed
from rotation-matrix axes (no Euler angles → no singularity, heading independent).

**Phase-margin cost of the 15 ms delay** (computed from the loop transfer function incl. servo and half-sample ZOH):

| Transport delay | LQR phase margin | PID phase margin |
|---|---|---|
| 0 ms | 61.1° | 56.2° |
| 5 ms | 55.6° | 51.0° |
| 10 ms | 50.1° | 45.9° |
| 15 ms | 44.6° | 40.7° |
| 20 ms | 39.2° | 35.6° |
| 30 ms | 28.2° | 25.3° |
| 40 ms | 17.2° | 15.0° |

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib pandas pytest
.venv/bin/python -m src.run_all     # tolerance → analyses → Monte Carlo → figures → README
.venv/bin/python -m pytest -q       # unit tests
```

Layout: `src/dynamics.py`, `src/estimator_control.py`, `src/simulation.py`, `src/tolerance_stack.py`,
`src/monte_carlo.py`, `src/analysis.py`, `src/plots.py`, `src/make_docs.py`, `tests/test_gnc.py`,
`results/` (solver outputs), `figures/` (300 DPI).

## Scope and limitations

Software-in-the-loop simulation only — no hardware validation. Gimbal geometry is drawn in matplotlib
(no CAD kernel). The sim models the actuator at gimbal-angle level (the linkage ratio is analysed
separately). Roll is controlled by small vanes (rate damping only); heading is unobserved. Sensor noise,
tolerance budget and servo data are assumed values chosen to be plausible, not measured.
