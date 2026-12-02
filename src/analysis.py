"""Deterministic single-scenario analyses that feed the figures and the summary table:
step / disturbance response, EKF consistency with IMU dropout, structural-mode FFT, margins."""
from __future__ import annotations

import json

import numpy as np
from scipy.signal import welch

from .dynamics import DEG, BendingMode, VehicleParams
from .estimator_control import LQRController, PIDController, loop_response, margins
from .results_io import RESULTS, update_summary
from .simulation import DT, Scenario, simulate, step_metrics

BAND_DEG = 0.8  # +/-10 % of the 8 deg step; also the recovery band for disturbance rejection


def _tol() -> dict:
    return json.loads((RESULTS / "tolerance_stack.json").read_text())


def _last_outside(t, y, t0, band):
    m = t >= t0
    out = np.where(np.abs(y[m]) > band)[0]
    if len(out) == 0:
        return 0.0
    if out[-1] >= m.sum() - 1:
        return float("nan")
    return float(t[m][out[-1] + 1] - t0)


def step_response() -> dict:
    tol = _tol()
    bl = np.radians(tol["rss_deg"])
    data, summary = {}, {}
    for kind in ("PID", "LQR"):
        sc = Scenario(controller=kind, duration=5.0, seed=11, dist_torque_x=0.15,
                      backlash_rad=bl)
        r = simulate(sc)
        th, ph = np.degrees(r["theta"]), np.degrees(r["phi"])
        m = step_metrics(r["t"], th, sc.t_step, sc.theta_step_deg)
        m["yaw_peak_deviation_deg"] = float(np.abs(ph).max())
        m["yaw_recovery_time_s"] = _last_outside(r["t"], ph, sc.t_dist, BAND_DEG)
        m["peak_gimbal_deg"] = float(np.degrees(max(np.abs(r["servo_x"]).max(),
                                                     np.abs(r["servo_y"]).max())))
        m["peak_gimbal_cmd_deg"] = float(np.degrees(max(np.abs(r["cmd_x"]).max(),
                                                         np.abs(r["cmd_y"]).max())))
        m["gimbal_saturated_fraction"] = float(r["sat"].mean())
        m["gimbal_limit_deg"] = float(np.degrees(VehicleParams().gimbal_limit))
        m["step_deg"] = sc.theta_step_deg
        m["yaw_disturbance_torque_Nm"] = sc.dist_torque_x
        summary[kind] = m
        for k in ("t", "theta", "phi", "servo_x", "servo_y", "cmd_x", "cmd_y", "theta_cmd"):
            data[f"{kind}_{k}"] = r[k]
    np.savez_compressed(RESULTS / "step_response.npz", **data)
    update_summary("step_response", summary)
    return summary


def ekf_dropout() -> dict:
    sc = Scenario(controller="LQR", duration=7.0, seed=5, dropout=(3.6, 0.2),
                  gust=(8.0, 30.0, 3.4, 1.0), backlash_rad=np.radians(_tol()["rss_deg"]))
    r = simulate(sc)
    keys = ["t", "att_err_x", "att_err_y", "sig_x", "sig_y", "bg_err_x", "bg_sig_x", "z_err",
            "z_sig", "dropout"]
    np.savez_compressed(RESULTS / "ekf_run.npz", **{k: r[k] for k in keys})
    t = r["t"]
    sel = t >= 1.0
    out = {"dropout_start_s": sc.dropout[0], "dropout_length_s": sc.dropout[1]}
    for ax in ("x", "y"):
        e, s = r[f"att_err_{ax}"], r[f"sig_{ax}"]
        out[f"coverage_3sigma_pct_{ax}"] = float(100 * np.mean(np.abs(e[sel]) <= 3 * s[sel]))
        out[f"rms_err_deg_{ax}"] = float(np.degrees(np.sqrt(np.mean(e[sel] ** 2))))
    pre = (t > sc.dropout[0] - 0.3) & (t < sc.dropout[0])
    during = (t >= sc.dropout[0]) & (t < sc.dropout[0] + sc.dropout[1] + 0.02)
    after = t >= sc.dropout[0] + sc.dropout[1]
    s_pre = np.degrees(r["sig_x"][pre].mean())
    out["sigma_pre_dropout_deg"] = float(s_pre)
    out["sigma_peak_dropout_deg"] = float(np.degrees(r["sig_x"][during].max()))
    out["peak_err_during_dropout_deg"] = float(np.degrees(np.maximum(
        np.abs(r["att_err_x"][during]).max(), np.abs(r["att_err_y"][during]).max())))
    sig_deg = np.degrees(r["sig_x"])
    rec = np.where(after & (sig_deg <= 1.2 * s_pre))[0]
    out["sigma_recovery_time_s"] = float(t[rec[0]] - (sc.dropout[0] + sc.dropout[1])) if len(rec) else float("nan")
    out["final_sigma_deg"] = float(sig_deg[-1])
    update_summary("ekf", out)
    return out


def structural_mode() -> dict:
    tol = _tol()
    fb = tol["bending_hz"]
    res, curves = {}, {}
    f_axis = np.logspace(-1, np.log10(190), 600)
    w_axis = 2 * np.pi * f_axis
    par = VehicleParams()
    for kind in ("LQR", "PID"):
        sc = Scenario(controller=kind, duration=8.0, seed=2, theta_step_deg=0.0,
                      bending=BendingMode(enabled=True, freq_hz=fb, gyro_amp_rad_s=0.03, t_on=1.0),
                      backlash_rad=np.radians(tol["rss_deg"]))
        r = simulate(sc)
        m = r["t"] >= 2.0
        f, Pg = welch(r["gyro_x"][m], fs=1 / DT, nperseg=1024)
        _, Pc = welch(r["cmd_x"][m], fs=1 / DT, nperseg=1024)
        curves[f"{kind}_f"], curves[f"{kind}_gyro_psd"], curves[f"{kind}_cmd_psd"] = f, Pg, Pc
        L = loop_response(kind, par, w_axis, True)
        L0 = loop_response(kind, par, w_axis, False)
        curves[f"{kind}_loop_f"] = f_axis
        curves[f"{kind}_loop_db"] = 20 * np.log10(np.abs(L))
        curves[f"{kind}_loop_db_nodelay"] = 20 * np.log10(np.abs(L0))
        i = np.argmin(np.abs(f - fb))
        band = (f > fb - 8) & (f < fb + 8)
        res[kind] = {
            "bending_hz": fb,
            "loop_gain_at_mode_db": margins(kind, par, True, fb)["bending_loop_gain_db"],
            "gyro_psd_peak_over_floor_db": float(10 * np.log10(Pg[band].max() / np.median(Pg))),
            "cmd_psd_peak_over_floor_db": float(10 * np.log10(Pc[band].max() / np.median(Pc))),
            "cmd_rms_deg": float(np.degrees(np.std(r["cmd_x"][m]))),
        }
    np.savez_compressed(RESULTS / "fft_structural.npz", **curves)
    update_summary("structural_mode", res)
    return res


def loop_margins() -> dict:
    par = VehicleParams()
    out = {}
    for kind in ("LQR", "PID"):
        wd = margins(kind, par, True)
        nd = margins(kind, par, False)
        out[kind] = {
            "crossover_hz": wd["crossover_hz"],
            "phase_margin_deg_with_delay": wd["phase_margin_deg"],
            "phase_margin_deg_no_delay": nd["phase_margin_deg"],
            "phase_margin_loss_from_delay_deg": nd["phase_margin_deg"] - wd["phase_margin_deg"],
            "gain_margin_db_with_delay": wd["gain_margin_db"],
            "gain_margin_db_no_delay": nd["gain_margin_db"],
        }
    c = LQRController(par, DT)
    out["LQR"]["K_integral"], out["LQR"]["K_tilt"], out["LQR"]["K_rate"] = [float(k) for k in c.K]
    out["LQR"]["closed_loop_poles"] = [[float(p.real), float(p.imag)] for p in c.poles]
    g = PIDController(par, DT).g
    out["PID"]["gains"] = {"kp_att": g.kp_att, "kp_rate": g.kp_rate, "ki_rate": g.ki_rate,
                           "kd_rate": g.kd_rate}
    # delay sweep for the README: PM vs transport delay
    sweep = []
    for d_ms in (0, 5, 10, 15, 20, 30, 40):
        p2 = VehicleParams()
        p2.delay_s = d_ms * 1e-3
        sweep.append({"delay_ms": d_ms, "LQR_pm_deg": margins("LQR", p2, True)["phase_margin_deg"],
                      "PID_pm_deg": margins("PID", p2, True)["phase_margin_deg"]})
    out["delay_sweep"] = sweep
    out["plant_gain_B"] = float(par.arm * par.mass_nominal * 9.80665 / par.Ixx)
    update_summary("margins", out)
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    print("margins   ", {k: round(v["phase_margin_deg_with_delay"], 1) for k, v in loop_margins().items() if k in ("LQR", "PID")})
    s = step_response()
    print("step      ", {k: {a: round(b, 3) for a, b in v.items() if isinstance(b, float)} for k, v in s.items()})
    print("ekf       ", {k: round(v, 3) for k, v in ekf_dropout().items()})
    print("structural", structural_mode())


if __name__ == "__main__":
    main()
