"""100-run Monte Carlo dispersion + fault-injection sweep for the PID and LQR controllers.

Per-run dispersions: CG/thrust-line offset +/-5 mm (x,y), mass +/-10 % (inertia scales),
lateral wind gust (3-9 m/s peak, random heading), a 200 ms IMU dropout, gimbal backlash
sampled between the RSS and worst-case values from ``tolerance_stack``, random gyro / accel
biases and noise, and an injected 70 Hz structural bending mode (+/-3 Hz).
Both controllers see identical draws (same seed per run index).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from .dynamics import BendingMode
from .results_io import RESULTS, update_summary
from .simulation import Scenario, simulate, step_metrics

N_RUNS = 100
T_STEP = 1.5
STEP_DEG = 8.0
STEP_WINDOW_END = 3.2       # step-response metrics window end [s]
HOLD_START = 3.0            # pointing statistics window start [s]
REQ = {"rms_pointing_deg": 1.0, "peak_pointing_deg": 2.5, "settling_time_s": 1.0,
       "overshoot_pct": 25.0, "pass_rate_pct": 95.0, "divergence_deg": 20.0}


def draw(i: int, tol: dict) -> dict:
    rng = np.random.default_rng(1000 + i)
    return dict(
        cg=tuple(rng.uniform(-5e-3, 5e-3, 2)),
        mass_scale=float(rng.uniform(0.9, 1.1)),
        gust=(float(rng.uniform(3, 9)), float(rng.uniform(0, 360)), float(rng.uniform(4.5, 5.3)), 1.0),
        dropout=(float(rng.uniform(3.3, 4.0)), 0.2),
        backlash_deg=float(rng.uniform(tol["rss_deg"], tol["worst_case_deg"])),
        bend_hz=float(rng.normal(tol["bending_hz"], 3.0)),
        seed=5000 + i,
    )


def run_one(args):
    i, kind, tol = args
    d = draw(i, tol)
    sc = Scenario(controller=kind, duration=7.0, seed=d["seed"], theta_step_deg=STEP_DEG,
                  t_step=T_STEP, dropout=d["dropout"], gust=d["gust"], cg_offset=d["cg"],
                  mass_scale=d["mass_scale"], backlash_rad=np.radians(d["backlash_deg"]),
                  bending=BendingMode(enabled=True, freq_hz=d["bend_hz"], gyro_amp_rad_s=0.02,
                                      t_on=1.0))
    r = simulate(sc)
    t = r["t"]
    th = np.degrees(r["theta"])
    w = t < STEP_WINDOW_END   # step metrics only before the dropout / gust faults begin
    sm = step_metrics(t[w], th[w], T_STEP, STEP_DEG)
    pe = r["point_err_deg"]
    hold = t >= HOLD_START
    rms = float(np.sqrt(np.mean(pe[hold] ** 2)))
    k = np.argmax(np.where(hold, pe, -1))
    peak = float(pe[k])
    ex = float(np.degrees(r["theta"][k] - r["theta_cmd"][k]))
    ey = float(np.degrees(r["phi"][k] - r["phi_cmd"][k]))
    stable = bool(np.all(np.isfinite(pe)) and pe.max() < REQ["divergence_deg"] and pe[-200:].mean() < 3.0)
    settle = sm["settling_time_s"]
    passed = bool(stable and rms < REQ["rms_pointing_deg"] and peak < REQ["peak_pointing_deg"]
                  and np.isfinite(settle) and settle < REQ["settling_time_s"]
                  and sm["overshoot_pct"] < REQ["overshoot_pct"])
    row = dict(run=i, controller=kind, cg_x_mm=d["cg"][0] * 1e3, cg_y_mm=d["cg"][1] * 1e3,
               mass_scale=d["mass_scale"], gust_peak_ms=d["gust"][0], gust_dir_deg=d["gust"][1],
               dropout_start_s=d["dropout"][0], backlash_deg=d["backlash_deg"],
               bending_hz=d["bend_hz"], rise_time_s=sm["rise_time_s"],
               overshoot_pct=sm["overshoot_pct"], settling_time_s=settle,
               rms_pointing_deg=rms, peak_pointing_deg=peak, peak_theta_err_deg=ex,
               peak_phi_err_deg=ey, peak_gimbal_deg=float(np.degrees(max(np.abs(r["servo_x"]).max(),
                                                                          np.abs(r["servo_y"]).max()))),
               sat_fraction=float(r["sat"].mean()), stable=stable, passed=passed)
    dec = slice(None, None, 4)
    return row, th[dec].astype(np.float32), pe[dec].astype(np.float32), t[dec].astype(np.float32)


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for kind, g in df.groupby("controller"):
        m = {"n_runs": int(len(g)), "pass_rate_pct": float(100 * g["passed"].mean()),
             "stable_rate_pct": float(100 * g["stable"].mean())}
        n, p = len(g), g["passed"].mean()
        m["pass_rate_wilson95_low_pct"] = float(100 * (p + 1.96**2 / (2 * n) - 1.96 * np.sqrt(
            p * (1 - p) / n + 1.96**2 / (4 * n * n))) / (1 + 1.96**2 / n))
        for c in ("rise_time_s", "overshoot_pct", "settling_time_s", "rms_pointing_deg",
                  "peak_pointing_deg", "peak_gimbal_deg"):
            v = g[c].to_numpy(float)
            fin = v[np.isfinite(v)]
            m[c] = {"mean": float(fin.mean()), "std": float(fin.std(ddof=1)),
                    "p95": float(np.percentile(fin, 95)), "n_finite": int(len(fin))}
        pk = g["peak_pointing_deg"].to_numpy(float)
        m["pointing_95pct_radius_deg"] = float(np.percentile(pk, 95))
        m["any_gimbal_saturation_runs"] = int((g["sat_fraction"] > 0).sum())
        out[kind] = m
    return out


def main() -> dict:
    RESULTS.mkdir(exist_ok=True)
    tol = json.loads((RESULTS / "tolerance_stack.json").read_text())
    jobs = [(i, k, tol) for k in ("LQR", "PID") for i in range(N_RUNS)]
    ctx = mp.get_context("fork")
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(run_one, jobs, chunksize=4)
    df = pd.DataFrame([r[0] for r in res])
    df.to_csv(RESULTS / "monte_carlo.csv", index=False)
    hist = {"t": res[0][3]}
    for kind in ("LQR", "PID"):
        idx = [j for j, (i, k, _) in enumerate(jobs) if k == kind]
        hist[f"{kind}_theta"] = np.stack([res[j][1] for j in idx])
        hist[f"{kind}_pointing"] = np.stack([res[j][2] for j in idx])
    np.savez_compressed(RESULTS / "mc_timehist.npz", **hist)
    s = summarize(df)
    s["requirements"] = REQ
    s["config"] = {"n_runs": N_RUNS, "step_deg": STEP_DEG, "hold_window_start_s": HOLD_START, "step_window_end_s": STEP_WINDOW_END,
                   "duration_s": 7.0}
    update_summary("monte_carlo", s)
    for k in ("LQR", "PID"):
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in s[k].items()
                  if not isinstance(b, dict)})
    return s


if __name__ == "__main__":
    main()
