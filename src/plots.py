"""Publication-quality report figures. Reads *only* solver outputs saved in results/."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

from .results_io import FIGURES, RESULTS  # noqa: E402

DPI = 300
C_LQR, C_PID, C_LIM, C_REF, C_GRAY = "#1b5fb4", "#d9660f", "#c01c28", "#2b2b2b", "#8a8a8a"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": DPI,
})


def _save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _summary():
    return json.loads((RESULTS / "summary_metrics.json").read_text())


def _fmt(v, f="{:.2f}"):
    return "n/a" if v is None else f.format(v)


# ----------------------------------------------------------------------------- figure 1
def fig1():
    d = np.load(RESULTS / "step_response.npz")
    S = _summary()["step_response"]
    lim = S["LQR"]["gimbal_limit_deg"]
    step, tdist = S["LQR"]["step_deg"], 1.5
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.15, 1]})
    t = d["LQR_t"]
    xlim = (1.0, 4.0)

    a = ax[0, 0]
    a.axhspan(0.9 * step, 1.1 * step, color=C_GRAY, alpha=0.15, lw=0, label="±10 % settling band")
    a.plot(t, np.degrees(d["LQR_theta_cmd"]), color=C_REF, ls="--", lw=1.2, label="command")
    for k, c in (("PID", C_PID), ("LQR", C_LQR)):
        a.plot(t, np.degrees(d[f"{k}_theta"]), color=c, lw=1.8, label=k)
    rows = [f"{'':4s}{'t_r [s]':>9s}{'OS [%]':>9s}{'t_s [s]':>9s}"]
    for k in ("PID", "LQR"):
        m = S[k]
        rows.append(f"{k:4s}{_fmt(m['rise_time_s']):>9s}{_fmt(m['overshoot_pct'], '{:.1f}'):>9s}"
                    f"{_fmt(m['settling_time_s']):>9s}")
    a.text(0.97, 0.06, "\n".join(rows), transform=a.transAxes, ha="right", va="bottom",
           family="monospace", fontsize=8.5,
           bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=C_GRAY, alpha=0.95))
    a.set_ylabel("Pitch tilt θ [deg]")
    a.set_title(f"(a) Pitch: {step:.0f}° attitude-command step at t = {tdist:.1f} s")
    a.legend(loc="upper left", ncol=2, frameon=False)

    b = ax[0, 1]
    b.axhspan(-0.1 * step, 0.1 * step, color=C_GRAY, alpha=0.15, lw=0, label="±0.8° recovery band")
    for k, c in (("PID", C_PID), ("LQR", C_LQR)):
        b.plot(t, np.degrees(d[f"{k}_phi"]), color=c, lw=1.8, label=k)
    rows = [f"{'':4s}{'peak [deg]':>11s}{'recover [s]':>13s}"]
    for k in ("PID", "LQR"):
        m = S[k]
        rows.append(f"{k:4s}{_fmt(m['yaw_peak_deviation_deg']):>11s}{_fmt(m['yaw_recovery_time_s']):>13s}")
    b.text(0.97, 0.06, "\n".join(rows), transform=b.transAxes, ha="right", va="bottom",
           family="monospace", fontsize=8.5,
           bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=C_GRAY, alpha=0.95))
    b.set_ylabel("Yaw-plane tilt φ [deg]")
    b.set_title(f"(b) Yaw plane: {S['LQR']['yaw_disturbance_torque_Nm']:.2f} N·m torque step "
                f"at t = {tdist:.1f} s")
    b.legend(loc="upper right", ncol=3, frameon=False)

    for col, key, title in ((0, "servo_y", "(c) Pitch gimbal deflection"),
                            (1, "servo_x", "(d) Yaw gimbal deflection")):
        g = ax[1, col]
        for k, c in (("PID", C_PID), ("LQR", C_LQR)):
            tr = np.degrees(d[f"{k}_{key}"])
            pk = np.abs(tr).max()   # peak of the trace actually plotted in this panel
            g.plot(t, tr, color=c, lw=1.6, label=f"{k} (peak ≈ {pk:.1f}°)")
        for s in (-1, 1):
            g.axhline(s * lim, color=C_LIM, ls="--", lw=1.3)
        g.axhspan(lim, lim * 1.35, color=C_LIM, alpha=0.08, lw=0)
        g.axhspan(-lim * 1.35, -lim, color=C_LIM, alpha=0.08, lw=0)
        g.text(xlim[1] - 0.03, lim + 0.6, f"+{lim:.0f}° gimbal limit (saturation)", color=C_LIM,
               ha="right", va="bottom", fontsize=8)
        g.text(xlim[1] - 0.03, -lim - 0.6, f"−{lim:.0f}° gimbal limit (saturation)", color=C_LIM,
               ha="right", va="top", fontsize=8)
        g.set_ylim(-lim * 1.35, lim * 1.35)
        g.set_ylabel("Gimbal angle [deg]")
        g.set_xlabel("Time [s]")
        g.set_title(title)
        g.legend(loc="center right", frameon=True, framealpha=0.95, bbox_to_anchor=(1.0, 0.68))
    ax[0, 0].set_xlim(*xlim)
    fig.suptitle("PID vs LQR attitude response - nominal vehicle, full EKF feedback, 15 ms delay, "
                 "slew-limited servo", fontsize=11, y=0.995)
    fig.tight_layout()
    _save(fig, "01_step_response_pid_vs_lqr.png")


# ----------------------------------------------------------------------------- figure 2
def fig2():
    d = np.load(RESULTS / "ekf_run.npz")
    E = _summary()["ekf"]
    t = d["t"]
    t0, t1 = E["dropout_start_s"], E["dropout_start_s"] + E["dropout_length_s"]
    rows = [("att_err_x", "sig_x", "Roll-axis attitude error [deg]", 180 / np.pi),
            ("att_err_y", "sig_y", "Pitch-axis attitude error [deg]", 180 / np.pi),
            ("bg_err_x", "bg_sig_x", "Gyro-x bias error [deg/s]", 180 / np.pi)]
    fig, ax = plt.subplots(3, 2, figsize=(12, 8), gridspec_kw={"width_ratios": [2.2, 1]})
    for i, (ek, sk, lab, sc) in enumerate(rows):
        e, s = d[ek] * sc, d[sk] * sc
        for j in range(2):
            a = ax[i, j]
            a.axvspan(t0, t1, color="#f6c177", alpha=0.55, lw=0, zorder=0)
            a.fill_between(t, -3 * s, 3 * s, color=C_LQR, alpha=0.16, lw=0, label="±3σ (EKF covariance)")
            a.plot(t, 3 * s, color=C_LQR, lw=0.8, alpha=0.7)
            a.plot(t, -3 * s, color=C_LQR, lw=0.8, alpha=0.7)
            a.plot(t, e, color=C_REF, lw=0.9, label="estimation error")
            a.axhline(0, color=C_GRAY, lw=0.6)
            if j == 0:
                a.set_ylabel(lab)
        ax[i, 1].set_xlim(t0 - 0.5, t1 + 1.3)
        m = (t > t0 - 0.5) & (t < t1 + 1.3)
        lim = 1.15 * np.max(3 * s[m])
        ax[i, 1].set_ylim(-lim, lim)
        ax[i, 0].set_xlim(0, t[-1])
        peak = np.max(np.abs(e[(t > 1.0)]))
        ax[i, 0].set_ylim(-1.15 * max(np.max(3 * s[t > 0.0]) * 0.55, peak), 1.15 * max(np.max(3 * s[t > 0.0]) * 0.55, peak))
    ax[0, 0].set_title("(a) EKF error vs ±3σ bounds - full run")
    ax[0, 1].set_title("(b) zoom on the 200 ms IMU dropout")
    ax[0, 0].legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2)
    ax[0, 0].annotate("200 ms IMU dropout\n(σ inflated, gyro held)", xy=((t0 + t1) / 2, 0), xytext=(t0 + 0.7, -3.4),
                      ha="left", va="center", fontsize=8,
                      arrowprops=dict(arrowstyle="-|>", color="#a35e00"), color="#a35e00",
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a35e00", alpha=0.9))
    ax[2, 0].set_xlabel("Time [s]")
    ax[2, 1].set_xlabel("Time [s]")
    fig.suptitle(
        f"EKF attitude estimation consistency: {E['coverage_3sigma_pct_x']:.0f} % / "
        f"{E['coverage_3sigma_pct_y']:.0f} % of samples inside ±3σ; σ recovers to 1.2× pre-dropout "
        f"in {E['sigma_recovery_time_s']:.2f} s", fontsize=11, y=0.995)
    fig.tight_layout()
    _save(fig, "02_ekf_estimation_bounds.png")


# ----------------------------------------------------------------------------- figure 3
def fig3():
    h = np.load(RESULTS / "mc_timehist.npz")
    df = pd.read_csv(RESULTS / "monte_carlo.csv")
    S = _summary()["monte_carlo"]
    R = S["requirements"]
    t = h["t"]
    cfg = S["config"]
    step = cfg["step_deg"]
    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(2, 2)
    a, b, c, e = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                  fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    tc = {"LQR": C_LQR, "PID": C_PID}
    for k in ("PID", "LQR"):
        th, pe = h[f"{k}_theta"], h[f"{k}_pointing"]
        lo, med, hi = np.percentile(th, [0, 50, 100], axis=0)
        p5, p95 = np.percentile(th, [5, 95], axis=0)
        a.fill_between(t, lo, hi, color=tc[k], alpha=0.14, lw=0)
        a.fill_between(t, p5, p95, color=tc[k], alpha=0.28, lw=0)
        a.plot(t, med, color=tc[k], lw=1.6, label=f"{k} median / 5-95 % / min-max")
        pl, pm, ph = np.percentile(pe, [50, 95, 100], axis=0)
        b.fill_between(t, 0, ph, color=tc[k], alpha=0.14, lw=0)
        b.plot(t, pm, color=tc[k], lw=1.5, label=f"{k} 95th percentile")
        b.plot(t, pl, color=tc[k], lw=1.0, ls=":", label=f"{k} median")
    a.axhline(step, color=C_REF, ls="--", lw=1)
    a.set_xlim(1.0, t[-1])
    a.set_ylabel("Pitch tilt θ [deg]")
    a.set_xlabel("Time [s]")
    a.set_title(f"(a) Pitch response envelope, {cfg['n_runs']} runs per controller")
    a.legend(loc="lower right", frameon=True, framealpha=0.95)
    b.axhline(R["peak_pointing_deg"], color=C_LIM, ls="--", lw=1.4)
    b.text(t[-1], R["peak_pointing_deg"] + 0.08, f"peak requirement {R['peak_pointing_deg']:.1f}°",
           color=C_LIM, ha="right", va="bottom", fontsize=8)
    b.set_xlim(cfg["hold_window_start_s"] - 0.5, t[-1])
    b.set_ylim(0, 4.2)
    b.set_xlabel("Time [s]")
    b.set_ylabel("Pointing error [deg]")
    b.set_title("(b) Pointing-error envelope (shaded = max)")
    b.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95)

    th_ = np.linspace(0, 2 * np.pi, 361)
    rq_ = R["peak_pointing_deg"]
    for k, mk in (("PID", "^"), ("LQR", "o")):
        g = df[df.controller == k]
        ok = g[g.passed]
        bad = g[~g.passed]
        c.scatter(ok.peak_theta_err_deg, ok.peak_phi_err_deg, s=22, marker=mk, color=tc[k],
                  alpha=0.65, lw=0, label=f"{k} pass ({len(ok)})")
        if len(bad):
            why = []
            if (bad.peak_pointing_deg >= R["peak_pointing_deg"]).any():
                why.append("peak")
            if (bad.rms_pointing_deg >= R["rms_pointing_deg"]).any():
                why.append("RMS")
            if not (bad.settling_time_s < R["settling_time_s"]).all():
                why.append(f"settling > {R['settling_time_s']:.1f} s")
            if (bad.overshoot_pct >= R["overshoot_pct"]).any():
                why.append("overshoot")
            if (~bad.stable).any():
                why.append("stability")
            c.scatter(bad.peak_theta_err_deg, bad.peak_phi_err_deg, s=40, marker=mk,
                      facecolors="none", edgecolors=C_LIM, lw=1.4,
                      label=f"{k} fail ({len(bad)}): {', '.join(why)} only;\n"
                            f"   peak pointing within {rq_:.1f}° limit")
        r95 = S[k]["pointing_95pct_radius_deg"]
        c.plot(r95 * np.cos(th_), r95 * np.sin(th_), color=tc[k], ls=":", lw=1.5,
               label=f"{k} 95 % radius = {r95:.2f}°")
    rq = R["peak_pointing_deg"]
    c.plot(rq * np.cos(th_), rq * np.sin(th_), color=C_LIM, ls="--", lw=1.5,
           label=f"requirement: {rq:.1f}° peak")
    c.set_aspect("equal")
    c.set_xlim(-3.1, 3.1)
    c.set_ylim(-3.1, 3.1)
    c.set_xlabel("Pitch pointing error at peak [deg]")
    c.set_ylabel("Yaw-plane pointing error at peak [deg]")
    c.set_title("(c) 95 % pointing dispersion (peak error after t = "
                f"{cfg['hold_window_start_s']:.1f} s)")
    c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, frameon=False, ncol=2)

    for k in ("PID", "LQR"):
        g = df[df.controller == k].rms_pointing_deg.sort_values().to_numpy()
        y = np.arange(1, len(g) + 1) / len(g) * 100
        e.step(g, y, where="post", color=tc[k], lw=1.8,
               label=f"{k}: pass {S[k]['pass_rate_pct']:.0f} % (95 % CI lower bound "
                     f"{S[k]['pass_rate_wilson95_low_pct']:.0f} %)")
    e.axvline(R["rms_pointing_deg"], color=C_LIM, ls="--", lw=1.4)
    e.text(R["rms_pointing_deg"] - 0.015, 50, f"RMS requirement {R['rms_pointing_deg']:.1f}°", color=C_LIM,
           ha="right", va="center", fontsize=8, rotation=90)
    e.axhline(95, color=C_GRAY, ls=":", lw=1)
    e.text(0.0, 96.5, "95 %", color=C_GRAY, fontsize=8, ha="left", va="bottom")
    e.set_xlabel("RMS pointing error, hold window [deg]")
    e.set_ylabel("Cumulative % of runs")
    e.set_xlim(0, 1.15)
    e.set_ylim(0, 103)
    e.set_title("(d) RMS pointing-error CDF and requirement pass rate")
    e.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.suptitle("Monte Carlo dispersion: CG ±5 mm, mass ±10 %, wind gusts 3-9 m/s, 200 ms IMU dropout, "
                 "backlash, bending mode", fontsize=11, y=0.995)
    fig.tight_layout()
    _save(fig, "03_monte_carlo_dispersion.png")


# ----------------------------------------------------------------------------- figure 4
def _schematic(ax, T):
    ax.set_aspect("equal")
    ax.set_xlim(-98, 98)
    ax.set_ylim(-86, 84)
    ax.axis("off")
    ax.grid(False)
    # fixed frame (hatched)
    ax.add_patch(Rectangle((-82, -70), 164, 140, fc="#f2f2f2", ec="#555", hatch="////", lw=1.2, zorder=0))
    ax.add_patch(Rectangle((-66, -56), 132, 112, fc="white", ec="#555", lw=1.2, zorder=1))
    ax.text(0, 77, "Fixed airframe mount", ha="center", va="center", fontsize=8, color="#444")
    # outer ring (square, pivots on x axis -> left/right)
    ax.add_patch(Rectangle((-50, -50), 100, 100, fc="none", ec=C_LQR, lw=5, zorder=2))
    # inner ring (circle, pivots on y axis -> top/bottom)
    ax.add_patch(Circle((0, 0), 40, fc="none", ec=C_PID, lw=5, zorder=3))
    # EDF
    ax.add_patch(Circle((0, 0), 35, fc="#dfe7f3", ec="#333", lw=1, zorder=2.5, alpha=0.9))
    ax.add_patch(Circle((0, 0), 10, fc="#333", ec="#333", zorder=4))
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax.plot([10 * np.cos(ang), 33 * np.cos(ang + 0.5)], [10 * np.sin(ang), 33 * np.sin(ang + 0.5)],
                color="#666", lw=0.8, zorder=3.5)
    ax.plot(0, 0, marker="o", ms=7, mfc="white", mec="k", zorder=5)
    ax.plot(0, 0, marker=".", ms=3, color="k", zorder=6)
    ax.text(0, -24, "EDF fan\n(thrust ⊙ out of page)", ha="center", va="center", fontsize=6.5,
            color="#222", zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    # pivot pins
    for x in (-50, 50):
        ax.add_patch(Circle((x, 0), 3.2, fc="k", zorder=6))
    for y in (-40, 40):
        ax.add_patch(Circle((0, y), 3.2, fc="k", zorder=6))
    bb = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.95)
    ax.annotate("outer-ring pivot\n(rotation about x)", xy=(-50, 0), xytext=(-79, 30), fontsize=7.5,
                color=C_LQR, ha="left", va="center", zorder=10, bbox=bb,
                arrowprops=dict(arrowstyle="-", color=C_LQR, lw=0.8))
    ax.annotate("inner-ring pivot\n(rotation about y)", xy=(0, 40), xytext=(-52, 63), fontsize=7.5,
                color=C_PID, ha="left", va="center", zorder=10, bbox=bb,
                arrowprops=dict(arrowstyle="-", color=C_PID, lw=0.8))
    # servos + horns + pushrods (schematic, not to scale)
    # servo X: below left, drives outer ring arm
    ax.add_patch(Rectangle((-92, -76), 26, 12, fc="#444", ec="k", zorder=5))
    ax.text(-79, -70, "Servo X", color="white", ha="center", va="center", fontsize=7, zorder=6)
    ax.plot([-72, -72, -50], [-64, -50, -26], color=C_LQR, lw=1.8, zorder=4)
    ax.plot([-50, -50], [0, -26], color=C_LQR, lw=2.5, zorder=4)
    ax.plot(-72, -64, "o", color=C_LQR, ms=4, zorder=6)
    # servo Y: right, drives inner ring arm
    ax.add_patch(Rectangle((66, 40), 26, 12, fc="#444", ec="k", zorder=5))
    ax.text(79, 46, "Servo Y", color="white", ha="center", va="center", fontsize=7, zorder=6)
    ax.plot([72, 22], [40, 50], color=C_PID, lw=1.8, zorder=4)
    ax.plot([22, 0], [50, 40], color=C_PID, lw=2.5, zorder=4)
    ax.plot(72, 40, "o", color=C_PID, ms=4, zorder=6)
    ax.text(10, -80, f"horn r = {T['horn_radius_mm']:.0f} mm, gimbal arm r = {T['arm_radius_mm']:.0f} mm "
            f"(ratio {T['horn_radius_mm'] / T['arm_radius_mm']:.2f})", fontsize=7.2, color="#222",
            ha="center", va="center")
    ax.text(30, -63, f"±{T_LIMIT:.0f}° gimbal travel", fontsize=8, color=C_LIM, ha="center",
            va="center", zorder=10, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_LIM, lw=0.6))
    # deflection arcs
    ax.add_patch(FancyArrowPatch((-58, 12), (-58, -12), connectionstyle="arc3,rad=-0.5",
                                 arrowstyle="<|-|>", mutation_scale=9, color=C_LQR, lw=1.2))
    ax.add_patch(FancyArrowPatch((-12, 47), (12, 47), connectionstyle="arc3,rad=-0.5",
                                 arrowstyle="<|-|>", mutation_scale=9, color=C_PID, lw=1.2))


T_LIMIT = 15.0


def fig4():
    T = json.loads((RESULTS / "tolerance_stack.json").read_text())
    F = np.load(RESULTS / "fft_structural.npz")
    S = _summary()
    fig = plt.figure(figsize=(12.5, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 0])
    d = fig.add_subplot(gs[1, 1])
    _schematic(a, T)
    a.set_title("(a) 2-axis TVC gimbal schematic (front view, not to scale)", loc="left")

    # (b) tolerance breakdown
    names = [x["name"] for x in T["contributors"]]
    deg = np.array([x["play_deg"] for x in T["contributors"]])
    order = np.argsort(deg)
    labels = [names[i] for i in order] + ["RSS total", "Worst-case total"]
    vals = list(deg[order]) + [T["rss_deg"], T["worst_case_deg"]]
    colors = ["#9db7d9"] * len(order) + [C_LQR, C_PID]
    y = np.arange(len(vals))
    b.barh(y, vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        if v > 0.2:
            b.text(v - 0.004, yi, f"{v:.3f}°", va="center", ha="right", fontsize=8, color="white")
        else:
            b.text(v + 0.004, yi, f"{v:.3f}°", va="center", fontsize=8)
    b.axvline(T["deadband_limit_deg"], color=C_LIM, ls="--", lw=1.5)
    b.text(T["deadband_limit_deg"] - 0.004, y[-1] + 0.62, f"{T['deadband_limit_deg']:.2f}° limit",
           color=C_LIM, ha="right", va="bottom", fontsize=8)
    b.set_yticks(y)
    b.set_yticklabels(labels, fontsize=8)
    b.set_xlim(0, 0.37)
    b.set_ylim(-0.6, len(vals) - 0.1 + 0.4)
    b.set_xlabel("Equivalent gimbal angular deadband [deg]")
    b.set_title(f"(b) Linkage backlash stack-up: margin to limit {T['deadband_wc_margin_deg']:.3f}° "
                f"({'PASS' if T['deadband_pass'] else 'FAIL'})", loc="left")
    b.grid(axis="y", visible=False)

    # (c) linkage kinematics
    K = T["kinematics"]
    s, g = np.array(K["servo_curve_deg"]), np.array(K["gimbal_curve_deg"])
    c.plot(s, g, color=C_LQR, lw=2, label="exact pushrod kinematics")
    c.plot(s, K["neutral_ratio_deg_per_deg"] * s, color=C_GRAY, ls="--", lw=1.2,
           label=f"linear: r_horn/r_arm = {K['neutral_ratio_deg_per_deg']:.2f}")
    for sgn in (-1, 1):
        c.axhline(sgn * T_LIMIT, color=C_LIM, ls="--", lw=1.2)
    c.fill_between(s, -T_LIMIT, T_LIMIT, color="#2e8b57", alpha=0.07, lw=0)
    c.axvline(K["servo_angle_for_15deg_gimbal"], color=C_GRAY, ls=":", lw=1)
    c.axvline(-K["servo_angle_for_15deg_gimbal"], color=C_GRAY, ls=":", lw=1)
    c.text(K["servo_angle_for_15deg_gimbal"] + 1, -33, f"servo ±{K['servo_angle_for_15deg_gimbal']:.1f}°\nfor ±15° gimbal",
           fontsize=8, ha="left", va="center")
    c.text(-44, T_LIMIT + 1.5, "+15° gimbal limit", color=C_LIM, fontsize=8, va="bottom")
    c.set_xlim(-45, 45)
    c.set_ylim(-42, 42)
    c.set_xlabel("Servo horn angle [deg]")
    c.set_ylabel("Gimbal angle [deg]")
    c.set_title(f"(c) Linkage kinematics: max nonlinearity {K['max_nonlinearity_deg']:.2f}° within travel",
                loc="left")
    c.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, framealpha=0.95)

    # (d) FFT + loop gain
    fb = T["bending_hz"]
    f, Pg, Pc = F["LQR_f"], F["LQR_gyro_psd"], F["LQR_cmd_psd"]
    d.semilogx(f[1:], 10 * np.log10(Pg[1:]), color=C_GRAY, lw=1.2, label="gyro-x PSD (bending-contaminated)")
    d.semilogx(f[1:], 10 * np.log10(Pc[1:]), color=C_LQR, lw=1.4, label="LQR gimbal-command PSD")
    d.axvline(fb, color=C_LIM, ls="--", lw=1.2)
    d.set_xlim(0.5, 200)
    d.set_xlabel("Frequency [Hz]")
    d.set_ylabel("PSD [dB re 1 unit²/Hz]")
    d2 = d.twinx()
    d2.spines["right"].set_visible(True)
    d2.grid(False)
    d2.semilogx(F["LQR_loop_f"], F["LQR_loop_db"], color="#2e8b57", lw=1.6, ls="-", label="LQR loop gain |L| (with delay)")
    d2.semilogx(F["PID_loop_f"], F["PID_loop_db"], color=C_PID, lw=1.3, ls="-.", label="PID loop gain |L| (with delay)")
    d2.axhline(0, color="#2e8b57", lw=0.8, ls=":")
    d2.set_ylabel("Loop gain |L(jω)| [dB]")
    d2.set_ylim(-110, 70)
    sm = S["structural_mode"]["LQR"]
    d.text(fb * 1.06, d.get_ylim()[1], f"{fb:.0f} Hz bending mode", color=C_LIM, rotation=90, ha="left",
           va="top", fontsize=8)
    d.set_title(f"(d) Structural-mode margin: loop gain at {fb:.0f} Hz = {sm['loop_gain_at_mode_db']:.0f} dB", loc="left")
    h1, l1 = d.get_legend_handles_labels()
    h2, l2 = d2.get_legend_handles_labels()
    d.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.2, frameon=True, framealpha=0.95)
    fig.tight_layout()
    _save(fig, "04_gimbal_kinematics_stackup.png")


def main():
    for f in (fig1, fig2, fig3, fig4):
        f()
        print("saved", f.__name__)


if __name__ == "__main__":
    main()
