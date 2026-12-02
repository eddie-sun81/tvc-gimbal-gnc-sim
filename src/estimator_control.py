"""400 Hz error-state EKF (IMU + barometer + velocity aiding) and two attitude controllers:
a cascaded PID baseline and an LQR with integral action and anti-windup.

Why velocity aiding? Under thrust the accelerometer measures the thrust specific force, which
points along body z regardless of tilt, so tilt/gyro-bias are *unobservable* from IMU + baro
alone. A low-rate (50 Hz) horizontal-velocity sensor (optical flow / mocap) restores
observability: a tilt error ``eps`` produces a lateral acceleration error ``g*eps`` that shows up
in the velocity innovation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_continuous_are

from .dynamics import (DEG, G, VehicleParams, quat_exp, quat_mult, quat_normalize,
                       quat_to_rot, skew)

I3 = np.eye(3)


# ============================================================================== EKF
@dataclass
class SensorConfig:
    gyro_sigma: float = 0.003          # rad/s per sample (400 Hz)
    accel_sigma: float = 0.03          # m/s^2 per sample
    gyro_bias_sigma0: float = 0.01     # rad/s initial bias spread
    gyro_bias_rw: float = 2e-4         # rad/s / sqrt(s)
    accel_bias_sigma0: float = 0.02    # m/s^2 (calibrated)
    accel_bias_rw: float = 5e-4        # m/s^2 / sqrt(s)
    baro_sigma: float = 0.05           # m
    flow_sigma: float = 0.03           # m/s
    aid_period: int = 8                # aiding sensors at 400/8 = 50 Hz
    # EKF tuning (what the filter *believes*)
    ekf_gyro_sigma: float = 0.003
    ekf_accel_sigma: float = 0.03
    # process-noise inflation while IMU samples are missing (zero-order hold)
    drop_gyro_sigma: float = 0.30
    drop_accel_sigma: float = 2.0


class EKF:
    N = 15  # [dtheta(3), dv(3), dp(3), dbg(3), dba(3)]

    def __init__(self, cfg: SensorConfig, dt: float, q0, p0, v0):
        self.cfg, self.dt = cfg, dt
        self.q = quat_normalize(np.asarray(q0, float))
        self.p = np.asarray(p0, float).copy()
        self.v = np.asarray(v0, float).copy()
        self.bg = np.zeros(3)
        self.ba = np.zeros(3)
        self.P = np.diag(np.r_[np.full(3, 0.05 ** 2), np.full(3, 0.1 ** 2), np.full(3, 0.1 ** 2),
                               np.full(3, 0.02 ** 2), np.full(3, 0.03 ** 2)])
        self.w_hat = np.zeros(3)

    def predict(self, w_m: np.ndarray, f_m: np.ndarray, dropout: bool = False):
        dt, cfg = self.dt, self.cfg
        w = w_m - self.bg
        f = f_m - self.ba
        R = quat_to_rot(self.q)
        F = np.zeros((15, 15))
        F[0:3, 0:3] = -skew(w)
        F[0:3, 9:12] = -I3
        F[3:6, 0:3] = -R @ skew(f)
        F[3:6, 12:15] = -R
        F[6:9, 3:6] = I3
        Fd = F * dt
        Phi = np.eye(15) + Fd + 0.5 * (Fd @ Fd)
        sg = cfg.drop_gyro_sigma if dropout else cfg.ekf_gyro_sigma
        sa = cfg.drop_accel_sigma if dropout else cfg.ekf_accel_sigma
        Qd = np.zeros(15)
        Qd[0:3] = (sg * dt) ** 2
        Qd[3:6] = (sa * dt) ** 2
        Qd[6:9] = (0.5 * sa * dt * dt) ** 2
        Qd[9:12] = cfg.gyro_bias_rw ** 2 * dt
        Qd[12:15] = cfg.accel_bias_rw ** 2 * dt
        self.P = Phi @ self.P @ Phi.T + np.diag(Qd)
        a = R @ f + np.array([0.0, 0.0, -G])
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        self.q = quat_normalize(quat_mult(self.q, quat_exp(w * dt)))
        self.w_hat = w

    def update_aid(self, z_baro: float, v_flow_xy: np.ndarray):
        cfg = self.cfg
        H = np.zeros((3, 15))
        H[0, 8] = 1.0
        H[1, 3] = 1.0
        H[2, 4] = 1.0
        y = np.array([z_baro - self.p[2], v_flow_xy[0] - self.v[0], v_flow_xy[1] - self.v[1]])
        Rm = np.diag([cfg.baro_sigma ** 2, cfg.flow_sigma ** 2, cfg.flow_sigma ** 2])
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        IKH = np.eye(15) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.q = quat_normalize(quat_mult(self.q, quat_exp(dx[0:3])))
        self.v = self.v + dx[3:6]
        self.p = self.p + dx[6:9]
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P))


# ============================================================================== controllers
RATE_LPF_HZ = 60.0       # gyro rate filter used by both controllers
DERIV_LPF_HZ = 40.0


@dataclass
class LQRWeights:
    e_max: float = 30.0 * DEG      # tilt error that costs "1"
    w_max: float = 3.0             # rad/s
    zi_max: float = 0.40           # rad*s  (integral state)
    u_max: float = 15.0 * DEG      # gimbal deflection that costs "1"


@dataclass
class PIDGains:
    kp_att: float = 4.0
    kp_rate: float = 0.12
    ki_rate: float = 0.4
    kd_rate: float = 0.0003
    rate_limit: float = 3.0


def hover_gain(par: VehicleParams) -> float:
    """B = arm * T_hover / Ixx  [rad/s^2 per rad of gimbal]."""
    return par.arm * par.mass_nominal * G / par.Ixx


def design_lqr(par: VehicleParams, wts: LQRWeights | None = None):
    """Per-axis LQR on x = [int(e), e, w] with plant  e'' = B u."""
    wts = wts or LQRWeights()
    B = hover_gain(par)
    A = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0.0]])
    Bm = np.array([[0.0], [0.0], [B]])
    Q = np.diag([1 / wts.zi_max ** 2, 1 / wts.e_max ** 2, 1 / wts.w_max ** 2])
    R = np.array([[1 / wts.u_max ** 2]])
    Pm = solve_continuous_are(A, Bm, Q, R)
    K = (np.linalg.solve(R, Bm.T @ Pm)).ravel()
    poles = np.linalg.eigvals(A - Bm @ K[None, :])
    return K, poles, Q, R


class _Common:
    """Shared plumbing: tilt error from the estimated rotation, altitude, vane, dropout hold."""

    def __init__(self, par: VehicleParams, dt: float):
        self.par, self.dt = par, dt
        self.lim = par.gimbal_limit
        self.a_lpf = 1 - np.exp(-2 * np.pi * RATE_LPF_HZ * dt)
        self.a_dlpf = 1 - np.exp(-2 * np.pi * DERIV_LPF_HZ * dt)
        self.w_f = np.zeros(2)
        self.u_trim = np.zeros(2)
        self.trim_tau = 0.3
        # altitude PID (thrust)
        m = par.mass_nominal
        self.kz, self.kzd, self.kzi = m * 4.0 ** 2, 2 * 0.8 * 4.0 * m, 10.0
        self.z_int = 0.0
        self.last_sat = False
        self.u_raw = np.zeros(2)

    @staticmethod
    def tilt_error(R_hat: np.ndarray, theta_c: float, phi_c: float) -> np.ndarray:
        """e = [e_x, e_y] (actual - desired tilt about body x, y), heading independent."""
        zd = np.array([np.cos(phi_c) * np.sin(theta_c), -np.sin(phi_c),
                       np.cos(phi_c) * np.cos(theta_c)])
        zb = R_hat.T @ zd
        return np.array([zb[1], -zb[0]])

    def altitude(self, z, vz, z_ref):
        m = self.par.mass_nominal
        ez = z_ref - z
        if 0.0 < G * m + self.kz * ez + self.kzi * self.z_int - self.kzd * vz < self.par.thrust_max:
            self.z_int = float(np.clip(self.z_int + ez * self.dt, -1.0, 1.0))
        return G * m + self.kz * ez - self.kzd * vz + self.kzi * self.z_int

    def vane(self, wz):
        return float(np.clip(-0.035 * wz, -self.par.vane_limit, self.par.vane_limit))


class LQRController(_Common):
    kind = "LQR"

    def __init__(self, par, dt, wts: LQRWeights | None = None):
        super().__init__(par, dt)
        self.K, self.poles, self.Q, self.R = design_lqr(par, wts)
        self.zi = np.zeros(2)
        self.Tt = 0.1  # anti-windup back-calculation time constant
        self.ref_s = np.zeros(2)
        self.tau_ref = 0.25  # s, reference smoothing for the integral channel

    def update(self, est, ref, imu_ok=True):
        dt = self.dt
        R_hat = quat_to_rot(est["q"])
        e = self.tilt_error(R_hat, ref["theta"], ref["phi"])
        self.w_f += self.a_lpf * (est["w"][:2] - self.w_f)
        if imu_ok:
            u_raw = -(self.K[0] * self.zi + self.K[1] * e + self.K[2] * self.w_f)
            u = np.clip(u_raw, -self.lim, self.lim)
            self.last_sat = bool(np.any(np.abs(u_raw) > self.lim))
            # back-calculation anti-windup (+ hard clamp)
            # integrate the error w.r.t. a smoothed reference (avoids wind-up during the command
            # transient but still integrates a sustained disturbance fully)
            self.ref_s += dt / self.tau_ref * (np.array([ref["phi"], ref["theta"]]) - self.ref_s)
            e_i = self.tilt_error(R_hat, self.ref_s[1], self.ref_s[0])
            self.zi += dt * (e_i + (u - u_raw) / (self.K[0] * self.Tt))
            self.zi = np.clip(self.zi, -0.3, 0.3)
            self.u_trim += dt / self.trim_tau * (u - self.u_trim)
            self.u_raw = u_raw
        else:  # IMU dropout: hold the slowly filtered trim command, freeze integrators
            u = self.u_trim.copy()
            self.last_sat = False
        thrust = self.altitude(est["p"][2], est["v"][2], ref["z"])
        return u, self.vane(est["w"][2]), thrust


class PIDController(_Common):
    kind = "PID"

    def __init__(self, par, dt, gains: PIDGains | None = None):
        super().__init__(par, dt)
        self.g = gains or PIDGains()
        self.ri = np.zeros(2)
        self.wd_prev = np.zeros(2)
        self.d_f = np.zeros(2)
        self.Tt = 0.1

    def update(self, est, ref, imu_ok=True):
        dt, g = self.dt, self.g
        R_hat = quat_to_rot(est["q"])
        e = self.tilt_error(R_hat, ref["theta"], ref["phi"])
        self.w_f += self.a_lpf * (est["w"][:2] - self.w_f)
        if imu_ok:
            rate_cmd = np.clip(-g.kp_att * e, -g.rate_limit, g.rate_limit)
            err = rate_cmd - self.w_f
            dw = (self.w_f - self.wd_prev) / dt
            self.wd_prev = self.w_f.copy()
            self.d_f += self.a_dlpf * (dw - self.d_f)
            u_raw = g.kp_rate * err + g.ki_rate * self.ri - g.kd_rate * self.d_f
            u = np.clip(u_raw, -self.lim, self.lim)
            self.last_sat = bool(np.any(np.abs(u_raw) > self.lim))
            self.ri += dt * (err + (u - u_raw) / (g.ki_rate * self.Tt))
            self.ri = np.clip(self.ri, -0.5, 0.5)
            self.u_trim += dt / self.trim_tau * (u - self.u_trim)
            self.u_raw = u_raw
        else:
            u = self.u_trim.copy()
            self.last_sat = False
        thrust = self.altitude(est["p"][2], est["v"][2], ref["z"])
        return u, self.vane(est["w"][2]), thrust


def make_controller(kind: str, par: VehicleParams, dt: float = 1 / 400):
    return {"LQR": LQRController, "PID": PIDController}[kind](par, dt)


# ============================================================================== loop margins
def loop_response(kind: str, par: VehicleParams, w: np.ndarray, delay: bool = True,
                  dt: float = 1 / 400, ctrl=None) -> np.ndarray:
    """Single-axis open-loop transfer L(jw) broken at the gimbal command."""
    s = 1j * w
    B = hover_gain(par)
    wn = 2 * np.pi * par.servo_fn_hz
    servo = wn ** 2 / (s ** 2 + 2 * par.servo_zeta * wn * s + wn ** 2)
    td = (par.delay_s if delay else 0.0) + 0.5 * dt
    act = servo * np.exp(-s * td)
    H = 1 / (1 + s / (2 * np.pi * RATE_LPF_HZ))
    if kind == "LQR":
        K = (ctrl or LQRController(par, dt)).K
        bracket = K[0] / s ** 3 + K[1] / s ** 2 + K[2] * H / s
    else:
        g = (ctrl or PIDController(par, dt)).g
        Hd = 1 / (1 + s / (2 * np.pi * DERIV_LPF_HZ))
        bracket = (g.kp_rate * g.kp_att / s ** 2 + g.kp_rate * H / s + g.ki_rate * g.kp_att / s ** 3
                   + g.ki_rate * H / s ** 2 + g.kd_rate * H * Hd)
    return act * B * bracket


def margins(kind: str, par: VehicleParams, delay: bool = True, bending_hz: float = 70.0,
            ctrl=None) -> dict:
    w = np.logspace(-1, 3.5, 40000)
    L = loop_response(kind, par, w, delay, ctrl=ctrl)
    mag = np.abs(L)
    ph = np.degrees(np.unwrap(np.angle(L)))
    ph -= 360 * np.round((ph[0] + 270) / 360)
    # last downward gain crossover
    idx = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    out = {}
    if len(idx):
        i = idx[-1]
        out["crossover_hz"] = float(w[i] / (2 * np.pi))
        out["phase_margin_deg"] = float(180 + ph[i])
    else:
        out["crossover_hz"], out["phase_margin_deg"] = float("nan"), float("nan")
    # gain margin: gain increase tolerated before the phase hits -180 above crossover
    jdx = np.where((ph[:-1] > -180) & (ph[1:] <= -180))[0]
    jdx = jdx[jdx >= (idx[-1] if len(idx) else 0)]
    if len(jdx):
        j = jdx[0]
        out["gain_margin_db"] = float(-20 * np.log10(mag[j]))
        out["gm_freq_hz"] = float(w[j] / (2 * np.pi))
    else:
        out["gain_margin_db"], out["gm_freq_hz"] = float("inf"), float("nan")
    wb = 2 * np.pi * bending_hz
    Lb = loop_response(kind, par, np.array([wb]), delay, ctrl=ctrl)[0]
    out["bending_loop_gain_db"] = float(20 * np.log10(abs(Lb)))
    return out
