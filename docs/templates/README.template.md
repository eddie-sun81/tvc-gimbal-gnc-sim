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
| Rise time, 8° step (nominal) | {{step_response.PID.rise_time_s:.2f}} s | {{step_response.LQR.rise_time_s:.2f}} s |
| Overshoot (nominal) | {{step_response.PID.overshoot_pct:.1f}} % | {{step_response.LQR.overshoot_pct:.1f}} % |
| Settling time ±10 % (nominal) | {{step_response.PID.settling_time_s:.2f}} s | {{step_response.LQR.settling_time_s:.2f}} s |
| Phase margin incl. 15 ms delay | {{margins.PID.phase_margin_deg_with_delay:.1f}}° | {{margins.LQR.phase_margin_deg_with_delay:.1f}}° |
| Gain margin incl. delay | {{margins.PID.gain_margin_db_with_delay:.1f}} dB | {{margins.LQR.gain_margin_db_with_delay:.1f}} dB |
| Loop gain at {{structural_mode.LQR.bending_hz:.0f}} Hz bending mode | {{structural_mode.PID.loop_gain_at_mode_db:.0f}} dB | {{structural_mode.LQR.loop_gain_at_mode_db:.0f}} dB |
| Yaw-plane peak tilt, {{step_response.LQR.yaw_disturbance_torque_Nm:.2f}} N·m torque step | {{step_response.PID.yaw_peak_deviation_deg:.2f}}° | {{step_response.LQR.yaw_peak_deviation_deg:.2f}}° |
| Peak gimbal deflection (limit {{step_response.LQR.gimbal_limit_deg:.0f}}°) | {{step_response.PID.peak_gimbal_deg:.1f}}° | {{step_response.LQR.peak_gimbal_deg:.1f}}° |
| **Monte Carlo pass rate** ({{monte_carlo.config.n_runs}} runs) | **{{monte_carlo.PID.pass_rate_pct:.0f}} %** | **{{monte_carlo.LQR.pass_rate_pct:.0f}} %** |

Honest read of the table: LQR is faster and has more phase margin; the tuned cascaded PID rejects the
torque step faster and has a tighter pointing dispersion under the Monte Carlo disturbances. Neither
is "better" outright — the LQR's slow integral mode (`{{margins.LQR.closed_loop_poles.0.0:.2f}}` rad/s)
is the price of its low-bandwidth, high-margin weighting. Both exceed the {{monte_carlo.requirements.pass_rate_pct:.0f}} % pass-rate requirement as observed; with only {{monte_carlo.config.n_runs}} runs, the 95 % confidence lower bound on the LQR rate ({{monte_carlo.LQR.pass_rate_wilson95_low_pct:.0f}} %) does not by itself demonstrate it.

### Monte Carlo summary ({{monte_carlo.config.n_runs}} runs per controller, mean ± std, 95th percentile)

{{@mc_table}}

Dispersions per run: CG/thrust-line offset ±5 mm (x, y), mass ±10 % (inertia scales), 3–9 m/s
1-cos lateral gust at a random heading, a 200 ms IMU dropout, gimbal backlash drawn between the RSS and
worst-case stack-up values, random gyro/accel biases and noise, and an injected ~70 Hz bending mode.
Pass = stable **and** RMS pointing < {{monte_carlo.requirements.rms_pointing_deg:.1f}}° **and** peak pointing < {{monte_carlo.requirements.peak_pointing_deg:.1f}}° **and**
settling < {{monte_carlo.requirements.settling_time_s:.1f}} s **and** overshoot < {{monte_carlo.requirements.overshoot_pct:.0f}} %. Full per-run data: `results/monte_carlo.csv`.
Pointing error is the angle between the body thrust axis and the commanded axis, over t ≥ {{monte_carlo.config.hold_window_start_s:.1f}} s
(includes the dropout and the gust). Step metrics use the window before the faults begin.

## Figures

### 1. PID vs LQR step / disturbance response
![Step response](figures/01_step_response_pid_vs_lqr.png)

### 2. EKF attitude error vs ±3σ, with a 200 ms IMU dropout
![EKF bounds](figures/02_ekf_estimation_bounds.png)

EKF errors stay inside ±3σ for {{ekf.coverage_3sigma_pct_x:.0f}} % (roll axis) and {{ekf.coverage_3sigma_pct_y:.0f}} % (pitch axis) of
samples after t = 1 s; RMS error {{ekf.rms_err_deg_x:.2f}}° / {{ekf.rms_err_deg_y:.2f}}°. During the dropout σ grows from
{{ekf.sigma_pre_dropout_deg:.2f}}° to {{ekf.sigma_peak_dropout_deg:.2f}}° and recovers to within 1.2× of its pre-dropout value in {{ekf.sigma_recovery_time_s:.2f}} s.

### 3. Monte Carlo dispersion
![Monte Carlo](figures/03_monte_carlo_dispersion.png)

### 4. Gimbal kinematics, tolerance stack-up, structural-mode margin
![Gimbal kinematics and stack-up](figures/04_gimbal_kinematics_stackup.png)

Linkage backlash: worst case **{{tolerance.worst_case_deg:.3f}}°**, RSS **{{tolerance.rss_deg:.3f}}°** vs the
{{tolerance.deadband_limit_deg:.2f}}° limit ({{tolerance.deadband_wc_margin_deg:.3f}}° worst-case margin). Servo torque safety factor
{{tolerance.torque_safety_factor:.1f}} (≥ 2 required). Linkage mode {{tolerance.linkage_mode_hz:.0f}} Hz vs servo bandwidth
{{tolerance.servo_bw_hz:.0f}} Hz vs control crossover {{tolerance.control_crossover_hz:.1f}} Hz.

{{@tol_table}}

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

**Small-angle hover plant** (each tilt axis): `ë = B u`, `B = L·m g / I = {{margins.plant_gain_B:.0f}} rad/s² per rad`.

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
`K = [{{margins.LQR.K_integral:.3f}}, {{margins.LQR.K_tilt:.3f}}, {{margins.LQR.K_rate:.3f}}]`. Anti-windup: back-calculation
(`ż = e + (u_sat − u)/(K_I T_t)`), a state clamp, and integration of the error w.r.t. a smoothed reference.
**PID**: attitude P → rate PI(D) cascade with the same back-calculation anti-windup. Tilt error is computed
from rotation-matrix axes (no Euler angles → no singularity, heading independent).

**Phase-margin cost of the 15 ms delay** (computed from the loop transfer function incl. servo and half-sample ZOH):

{{@delay_table}}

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
