"""Closed-loop scenario runner: plant + noisy sensors + EKF + controller (400 Hz)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamics import (DEG, BendingMode, TVCPlant, VehicleParams, quat_conj, quat_exp,
                       quat_mult, quat_to_rot, tilt_angles)
from .estimator_control import EKF, SensorConfig, make_controller

DT = 1.0 / 400.0


@dataclass
class Scenario:
    controller: str = "LQR"
    duration: float = 6.0
    seed: int = 0
    theta_step_deg: float = 8.0
    phi_step_deg: float = 0.0
    t_step: float = 1.5
    dist_torque_x: float = 0.0         # N m step about body x
    t_dist: float = 1.5
    dropout: tuple | None = None       # (t_start, length) [s]
    gust: tuple | None = None          # (peak m/s, direction deg, t_start, duration)
    cg_offset: tuple = (0.0, 0.0)
    mass_scale: float = 1.0
    backlash_rad: float = 0.0
    bending: BendingMode = field(default_factory=BendingMode)
    noise: bool = True
    use_truth: bool = False
    init_att_err_deg: float = 2.0
    z_ref: float = 1.0
    sensors: SensorConfig = field(default_factory=SensorConfig)


def make_params(sc: Scenario) -> VehicleParams:
    par = VehicleParams()
    par.mass = par.mass_nominal * sc.mass_scale
    par.cg_offset = tuple(sc.cg_offset)
    par.backlash = sc.backlash_rad
    par.bending = sc.bending
    return par


def _desired_axis(theta_c: float, phi_c: float) -> np.ndarray:
    return np.array([np.cos(phi_c) * np.sin(theta_c), -np.sin(phi_c),
                     np.cos(phi_c) * np.cos(theta_c)])


def simulate(sc: Scenario) -> dict:
    rng = np.random.default_rng(sc.seed)
    par = make_params(sc)
    par_nom = VehicleParams()          # the controller only knows the nominal vehicle
    plant = TVCPlant(par, DT)
    ctrl = make_controller(sc.controller, par_nom, DT)
    cfg = sc.sensors
    n = int(round(sc.duration / DT))
    ns = 1.0 if sc.noise else 0.0

    bg = rng.normal(0, cfg.gyro_bias_sigma0, 3) * ns
    ba = rng.normal(0, cfg.accel_bias_sigma0, 3) * ns
    # EKF initial state with a random attitude error
    dir_err = rng.normal(size=3)
    dir_err[2] *= 0.3
    dir_err /= np.linalg.norm(dir_err)
    q_est0 = quat_mult(plant.x[6:10], quat_exp(dir_err * sc.init_att_err_deg * DEG * ns))
    p_est0 = plant.x[0:3] + rng.normal(0, 0.05, 3) * ns
    ekf = EKF(cfg, DT, q_est0, p_est0, np.zeros(3))

    keys = ["t", "theta", "phi", "theta_cmd", "phi_cmd", "point_err_deg", "servo_x", "servo_y",
            "cmd_x", "cmd_y", "thrust", "z", "sat", "dropout", "wx", "wy", "wz",
            "att_err_x", "att_err_y", "att_err_z", "sig_x", "sig_y", "sig_z",
            "bg_err_x", "bg_sig_x", "z_err", "z_sig", "gyro_x", "cmd_raw_x", "cmd_raw_y"]
    log = {k: np.zeros(n) for k in keys}

    last_w_m, last_f_m = np.zeros(3), np.array([0.0, 0.0, 9.80665])
    imu_ok = True

    def sense():
        """Sample the sensors at the current plant state."""
        nonlocal last_w_m, last_f_m, bg, ba, imu_ok
        t = plant.t
        bg = bg + rng.normal(0, cfg.gyro_bias_rw * np.sqrt(DT), 3) * ns
        ba = ba + rng.normal(0, cfg.accel_bias_rw * np.sqrt(DT), 3) * ns
        in_drop = sc.dropout is not None and sc.dropout[0] <= t < sc.dropout[0] + sc.dropout[1]
        if not in_drop:
            last_w_m = (plant.x[10:13] + plant.gyro_bending + bg
                        + rng.normal(0, cfg.gyro_sigma, 3) * ns)
            last_f_m = plant.last_f_b + ba + rng.normal(0, cfg.accel_sigma, 3) * ns
        imu_ok = not in_drop
        return in_drop

    for k in range(n):
        t = plant.t
        theta_c = sc.theta_step_deg * DEG if t >= sc.t_step else 0.0
        phi_c = sc.phi_step_deg * DEG if t >= sc.t_step else 0.0
        x = plant.x
        if sc.use_truth:
            est = {"q": x[6:10], "w": x[10:13], "p": x[0:3], "v": x[3:6]}
        else:
            est = {"q": ekf.q, "w": ekf.w_hat, "p": ekf.p, "v": ekf.v}
        u, roll_cmd, thrust_cmd = ctrl.update(est, {"theta": theta_c, "phi": phi_c, "z": sc.z_ref},
                                              imu_ok=imu_ok)
        # ---- log (state at t_k)
        R = quat_to_rot(x[6:10])
        th, ph = tilt_angles(x[6:10])
        zd = _desired_axis(theta_c, phi_c)
        dq = quat_mult(quat_conj(ekf.q), x[6:10])
        att_err = 2 * dq[1:] * np.sign(dq[0] if dq[0] != 0 else 1.0)
        sg = ekf.sigma
        row = dict(t=t, theta=th, phi=ph, theta_cmd=theta_c, phi_cmd=phi_c,
                   point_err_deg=np.degrees(np.arccos(np.clip(R[:, 2] @ zd, -1, 1))),
                   servo_x=x[13], servo_y=x[15], cmd_x=u[0], cmd_y=u[1], thrust=x[18], z=x[2],
                   sat=float(ctrl.last_sat), dropout=float(not imu_ok),
                   wx=x[10], wy=x[11], wz=x[12],
                   att_err_x=att_err[0], att_err_y=att_err[1], att_err_z=att_err[2],
                   sig_x=sg[0], sig_y=sg[1], sig_z=sg[2],
                   bg_err_x=ekf.bg[0] - bg[0], bg_sig_x=sg[9],
                   z_err=ekf.p[2] - x[2], z_sig=sg[8], gyro_x=last_w_m[0],
                   cmd_raw_x=ctrl.u_raw[0], cmd_raw_y=ctrl.u_raw[1])
        for key, val in row.items():
            log[key][k] = val

        # ---- disturbances and plant step
        wind = np.zeros(3)
        if sc.gust is not None:
            amp, dirn, t0, dur = sc.gust
            if t0 <= t <= t0 + dur:
                wind[:2] = 0.5 * amp * (1 - np.cos(2 * np.pi * (t - t0) / dur)) * np.array(
                    [np.cos(dirn * DEG), np.sin(dirn * DEG)])
        tau_d = np.array([sc.dist_torque_x if t >= sc.t_dist else 0.0, 0.0, 0.0])
        plant.step(u, roll_cmd, thrust_cmd, wind, tau_d)

        # ---- sensors + estimator (state at t_{k+1})
        in_drop = sense()
        ekf.predict(last_w_m, last_f_m, dropout=in_drop)
        if (k + 1) % cfg.aid_period == 0:
            xn = plant.x
            z_m = xn[2] + rng.normal(0, cfg.baro_sigma) * ns
            v_m = xn[3:5] + rng.normal(0, cfg.flow_sigma, 2) * ns
            ekf.update_aid(z_m, v_m)

    log["max_quat_norm_err"] = plant.max_norm_err
    log["dt"] = DT
    return log


# ------------------------------------------------------------------------- metrics
def step_metrics(t: np.ndarray, y: np.ndarray, t_step: float, final: float,
                 band_frac: float = 0.10) -> dict:
    """Rise time (10-90 %), overshoot, settling time (+/-10 % band) of a step response."""
    m = t >= t_step
    tt, yy = t[m] - t_step, y[m]
    lo, hi = 0.1 * final, 0.9 * final
    i10 = np.argmax(yy >= lo) if np.any(yy >= lo) else None
    i90 = np.argmax(yy >= hi) if np.any(yy >= hi) else None
    rise = float(tt[i90] - tt[i10]) if (i10 is not None and i90 is not None) else float("nan")
    overshoot = float(max(0.0, (yy.max() - final) / abs(final) * 100.0))
    outside = np.where(np.abs(yy - final) > band_frac * abs(final))[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] >= len(tt) - 1:
        settle = float("nan")
    else:
        settle = float(tt[outside[-1] + 1])
    return {"rise_time_s": rise, "overshoot_pct": overshoot, "settling_time_s": settle}
