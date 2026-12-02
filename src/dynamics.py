"""Nonlinear 6-DOF quaternion rigid-body dynamics for a 64-70 mm EDF TVC hover testbed.

Frames: body z is the thrust axis (up); inertial z is up. Quaternions are scalar-first and
rotate body -> inertial. Gimbal sign convention: positive ``gx`` gives positive torque about
body x, positive ``gy`` gives positive torque about body y (thrust direction
``d = [-sin gy, sin gx cos gy, cos gx cos gy]``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665
RHO = 1.225
DEG = np.pi / 180.0


# --------------------------------------------------------------------------- quaternions
def quat_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def quat_exp(rotvec: np.ndarray) -> np.ndarray:
    """Quaternion for a rotation vector (exact exponential map)."""
    ang = np.linalg.norm(rotvec)
    if ang < 1e-12:
        return quat_normalize(np.array([1.0, *(0.5 * rotvec)]))
    axis = rotvec / ang
    return np.array([np.cos(0.5 * ang), *(np.sin(0.5 * ang) * axis)])


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Rotation matrix (body -> inertial) from a unit quaternion."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def quat_from_tilt(theta: float = 0.0, phi: float = 0.0, psi: float = 0.0) -> np.ndarray:
    """q = Rz(psi) Ry(theta) Rx(phi)."""
    qz = np.array([np.cos(psi / 2), 0, 0, np.sin(psi / 2)])
    qy = np.array([np.cos(theta / 2), 0, np.sin(theta / 2), 0])
    qx = np.array([np.cos(phi / 2), np.sin(phi / 2), 0, 0])
    return quat_mult(qz, quat_mult(qy, qx))


def tilt_angles(q: np.ndarray) -> tuple[float, float]:
    """(theta, phi): tilt of the body z-axis about inertial y and x (pitch, yaw-plane)."""
    R = quat_to_rot(q)
    return float(np.arctan2(R[0, 2], R[2, 2])), float(np.arctan2(-R[1, 2], R[2, 2]))


# --------------------------------------------------------------------------- parameters
@dataclass
class BendingMode:
    """Injectable structural bending mode (sensor-mount flexibility seen by the gyro)."""
    enabled: bool = False
    freq_hz: float = 70.0
    zeta: float = 0.01
    gyro_amp_rad_s: float = 0.02      # steady gyro contamination amplitude at resonance
    t_on: float = 1.0
    t_off: float = 1e9
    force_coupling: float = 0.8       # rad/s^2 of modal excitation per N of lateral gimbal force


@dataclass
class VehicleParams:
    mass: float = 1.8
    Ixx: float = 0.022
    Iyy: float = 0.022
    Izz: float = 0.0035
    t_over_w: float = 1.4
    arm: float = 0.18                  # CG -> gimbal pivot [m]
    cg_offset: tuple = (0.0, 0.0)      # thrust-line offset from CG in x, y [m]
    gimbal_limit: float = 15.0 * DEG
    servo_fn_hz: float = 25.0
    servo_zeta: float = 0.7
    servo_slew: float = 350.0 * DEG    # rad/s
    delay_s: float = 0.015
    backlash: float = 0.0              # total gimbal deadband [rad]
    thrust_tau: float = 0.06
    vane_tau: float = 0.05
    vane_limit: float = 0.04           # roll vane torque limit [N m]
    cda_lat: float = 0.03
    cda_axial: float = 0.012
    cp_z: float = 0.03                 # centre of pressure above CG [m]
    bending: BendingMode = field(default_factory=BendingMode)
    mass_nominal: float = 1.8

    @property
    def inertia(self) -> np.ndarray:
        s = self.mass / self.mass_nominal
        return np.diag([self.Ixx, self.Iyy, self.Izz]) * s

    @property
    def thrust_max(self) -> float:
        return self.t_over_w * self.mass_nominal * G


# index map of the continuous state
P, V, Q, W = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13)
SX, SXD, SY, SYD, VANE, THR = 13, 14, 15, 16, 17, 18
NX = 19


class TVCPlant:
    """Continuous plant integrated with RK4 at the control rate, plus discrete elements
    (transport delay, backlash, exact-discretised bending mode)."""

    def __init__(self, params: VehicleParams, dt: float = 1 / 400, q0=None, p0=(0, 0, 1.0),
                 v0=(0, 0, 0), w0=(0, 0, 0), trim_thrust: bool = True):
        self.par = params
        self.dt = dt
        self.x = np.zeros(NX)
        self.x[P] = p0
        self.x[V] = v0
        self.x[Q] = quat_normalize(np.array([1.0, 0, 0, 0]) if q0 is None else np.asarray(q0, float))
        self.x[W] = w0
        self.x[THR] = params.mass * G if trim_thrust else 0.0
        self.t = 0.0
        self.n_delay = int(round(params.delay_s / dt))
        self.cmd_buf = [np.zeros(3) for _ in range(self.n_delay)]  # (gx, gy, roll) commands
        self.bl_out = np.zeros(2)
        self.eta = np.zeros(4)  # bending modal states (x-plane, y-plane)
        self.max_norm_err = 0.0
        self.last_f_b = np.array([0.0, 0.0, G])
        self.last_gimbal_cmd_sat = False
        self._build_bending()

    # ------------------------------------------------------------------ bending (exact ZOH)
    def _build_bending(self):
        b = self.par.bending
        wn = 2 * np.pi * b.freq_hz
        A = np.array([[0, 1], [-wn ** 2, -2 * b.zeta * wn]])
        Bm = np.array([[0.0], [1.0]])
        M = np.zeros((3, 3))
        M[:2, :2] = A * self.dt
        M[:2, 2:] = Bm * self.dt
        from scipy.linalg import expm
        E = expm(M)
        self._Ad, self._Bd = E[:2, :2], E[:2, 2]

    @property
    def gyro_bending(self) -> np.ndarray:
        """Gyro contamination from the bending mode (rad/s, body x / y)."""
        if not self.par.bending.enabled:
            return np.zeros(3)
        return np.array([self.eta[1], self.eta[3], 0.0])

    # ------------------------------------------------------------------ dynamics
    def _gimbal_dir(self, a: float, b: float) -> np.ndarray:
        return np.array([-np.sin(b), np.sin(a) * np.cos(b), np.cos(a) * np.cos(b)])

    def deriv(self, x, cmds, wind, tau_dist):
        par = self.par
        a_eff, b_eff = self.bl_out
        cx, cy, c_roll, T_cmd = cmds
        q = x[Q]
        R = quat_to_rot(q)
        w = x[W]
        T = x[THR]
        d = self._gimbal_dir(a_eff, b_eff)
        F_thr = T * d
        r = np.array([par.cg_offset[0], par.cg_offset[1], -par.arm])
        tau = np.cross(r, F_thr)
        # aero drag (body frame), acting at the centre of pressure
        v_rel_b = R.T @ (x[V] - wind)
        cda = np.array([par.cda_lat, par.cda_lat, par.cda_axial])
        F_aero = -0.5 * RHO * cda * np.abs(v_rel_b) * v_rel_b
        tau = tau + np.cross(np.array([0.0, 0.0, par.cp_z]), F_aero)
        tau = tau + np.array([0.0, 0.0, x[VANE]]) + tau_dist
        I = par.inertia
        wdot = np.linalg.solve(I, tau - np.cross(w, I @ w))
        f_b = (F_thr + F_aero) / par.mass
        acc = R @ f_b + np.array([0.0, 0.0, -G])
        wn = 2 * np.pi * par.servo_fn_hz
        z = par.servo_zeta
        dx = np.zeros(NX)
        dx[P] = x[V]
        dx[V] = acc
        dx[Q] = 0.5 * quat_mult(q, np.array([0.0, *w]))
        dx[W] = wdot
        dx[SX] = x[SXD]
        dx[SXD] = wn ** 2 * (cx - x[SX]) - 2 * z * wn * x[SXD]
        dx[SY] = x[SYD]
        dx[SYD] = wn ** 2 * (cy - x[SY]) - 2 * z * wn * x[SYD]
        dx[VANE] = (np.clip(c_roll, -par.vane_limit, par.vane_limit) - x[VANE]) / par.vane_tau
        dx[THR] = (np.clip(T_cmd, 0.0, par.thrust_max) - T) / par.thrust_tau
        return dx, f_b

    def step(self, gimbal_cmd, roll_cmd: float, thrust_cmd: float, wind=(0, 0, 0),
             tau_dist=(0, 0, 0)):
        """Advance one control period. ``gimbal_cmd`` = (gx, gy) in rad (pre-delay)."""
        par, dt = self.par, self.dt
        lim = par.gimbal_limit
        raw = np.array([gimbal_cmd[0], gimbal_cmd[1]])
        self.last_gimbal_cmd_sat = bool(np.any(np.abs(raw) > lim))
        sat = np.clip(raw, -lim, lim)
        u_now = np.array([sat[0], sat[1], roll_cmd])
        if self.n_delay > 0:
            self.cmd_buf.append(u_now)
            u_eff = self.cmd_buf.pop(0)
        else:
            u_eff = u_now
        cmds = (u_eff[0], u_eff[1], u_eff[2], thrust_cmd)
        wind = np.asarray(wind, float)
        tau_dist = np.asarray(tau_dist, float)

        # backlash (deadband / play) acting between servo output and thrust-vector angle
        h = 0.5 * par.backlash
        for i, s in enumerate((self.x[SX], self.x[SY])):
            if s - self.bl_out[i] > h:
                self.bl_out[i] = s - h
            elif s - self.bl_out[i] < -h:
                self.bl_out[i] = s + h

        x = self.x
        k1, f_b = self.deriv(x, cmds, wind, tau_dist)
        k2, _ = self.deriv(x + 0.5 * dt * k1, cmds, wind, tau_dist)
        k3, _ = self.deriv(x + 0.5 * dt * k2, cmds, wind, tau_dist)
        k4, _ = self.deriv(x + dt * k3, cmds, wind, tau_dist)
        xn = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.last_f_b = f_b

        # actuator hard stops and slew-rate limits
        for ia, ir in ((SX, SXD), (SY, SYD)):
            if xn[ia] > lim:
                xn[ia], xn[ir] = lim, min(xn[ir], 0.0)
            elif xn[ia] < -lim:
                xn[ia], xn[ir] = -lim, max(xn[ir], 0.0)
            xn[ir] = np.clip(xn[ir], -par.servo_slew, par.servo_slew)

        # quaternion: record raw drift, then renormalise
        self.max_norm_err = max(self.max_norm_err, abs(np.linalg.norm(xn[Q]) - 1.0))
        xn[Q] = quat_normalize(xn[Q])

        # bending mode, driven by lateral gimbal force and an injected sinusoid
        bm = par.bending
        if bm.enabled:
            wn_b = 2 * np.pi * bm.freq_hz
            inj = 0.0
            if bm.t_on <= self.t < bm.t_off:
                inj = bm.gyro_amp_rad_s * 2 * bm.zeta * wn_b * np.sin(wn_b * self.t)
            F_lat = x[THR] * np.array([np.sin(self.bl_out[1]), np.sin(self.bl_out[0])])
            for k in range(2):
                u = bm.force_coupling * F_lat[k] + inj
                self.eta[2 * k:2 * k + 2] = self._Ad @ self.eta[2 * k:2 * k + 2] + self._Bd * u

        self.x = xn
        self.t += dt

    # ------------------------------------------------------------------ convenience
    @property
    def gimbal_angles(self) -> np.ndarray:
        return np.array([self.x[SX], self.x[SY]])

    @property
    def gimbal_effective(self) -> np.ndarray:
        return self.bl_out.copy()
