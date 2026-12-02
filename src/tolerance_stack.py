"""1-D linkage tolerance stack-up for the 2-axis gimbal pushrod, plus servo torque and
natural-frequency margin checks.

Every contributor is expressed as *linear play at the pushrod* [mm] and mapped to gimbal
angle through the gimbal arm radius. Inputs are an assumed design tolerance budget (not
measured hardware data) - change them in ``BUDGET`` and rerun to re-verify.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"

R_HORN = 12.0      # servo horn radius [mm]
R_ARM = 15.0       # gimbal arm radius [mm]
DEADBAND_LIMIT_DEG = 0.30

# (name, linear play at pushrod [mm])  -> total deadband contributors
BUDGET = [
    ("Servo gear backlash (0.12 deg @ horn)", np.radians(0.12) * R_HORN),
    ("Horn ball-link clearance", 0.012),
    ("Gimbal-arm ball-link clearance", 0.012),
    ("Clevis / thread slack", 0.008),
    ("Gimbal bearing radial play", 0.010),
    ("Fastener preload relief (creep)", 0.005),
]

# Servo / structure data for torque and frequency margin checks
SERVO_STALL_TORQUE_NM = 0.88       # ~9 kg.cm class digital servo
GIMBAL_MASS_KG = 0.25              # EDF + nacelle carried by the gimbal
GIMBAL_RADIUS_GYR_M = 0.045
THRUST_MAX_N = 1.4 * 1.8 * 9.80665
THRUST_LINE_OFFSET_M = 0.002       # misalignment between thrust line and pivot axis
FRICTION_NM = 0.01                 # pivot friction at gimbal
MAX_GIMBAL_ACCEL = 400.0           # rad/s^2 (peak commanded)
LINK_STIFFNESS_N_PER_M = 3.0e5     # servo horn + pushrod + clevis, in series
SERVO_BW_HZ = 25.0
CONTROL_CROSSOVER_HZ = 2.5
BENDING_HZ = 70.0


PIVOT_SEPARATION = 30.0   # servo axis -> gimbal axis [mm]


def gimbal_from_servo(alpha_deg):
    """Exact planar pushrod kinematics: gimbal angle [deg] for a servo horn angle [deg].

    Servo axis S=(0,0), horn tip H=r_h(sin a, cos a); gimbal axis G=(D,0), arm tip
    A=G + r_a(sin b, cos b); rigid pushrod |A-H| = L fixed at the neutral pose.
    """
    from scipy.optimize import brentq
    D = PIVOT_SEPARATION
    L = np.hypot(D, R_ARM - R_HORN)
    out = []
    for a in np.atleast_1d(alpha_deg):
        ar = np.radians(a)
        H = np.array([R_HORN * np.sin(ar), R_HORN * np.cos(ar)])

        def f(b):
            A = np.array([D + R_ARM * np.sin(b), R_ARM * np.cos(b)])
            return np.linalg.norm(A - H) - L
        out.append(np.degrees(brentq(f, -1.2, 1.2)))
    return np.array(out)


def kinematics() -> dict:
    a = np.linspace(-45, 45, 361)
    b = gimbal_from_servo(a)
    k0 = np.gradient(b, a)[np.argmin(np.abs(a))]
    inside = np.abs(b) <= 15.0
    dev = b - k0 * a
    a15 = float(np.interp(15.0, b, a))
    return {"neutral_ratio_deg_per_deg": float(k0), "servo_angle_for_15deg_gimbal": a15,
            "max_nonlinearity_deg": float(np.abs(dev[inside]).max()),
            "servo_curve_deg": a.tolist(), "gimbal_curve_deg": b.tolist()}


def compute() -> dict:
    names = [b[0] for b in BUDGET]
    play = np.array([b[1] for b in BUDGET])
    wc_mm = play.sum()
    rss_mm = np.sqrt((play ** 2).sum())
    to_deg = lambda mm: np.degrees(mm / R_ARM)
    wc_deg, rss_deg = to_deg(wc_mm), to_deg(rss_mm)

    # servo torque margin
    J = GIMBAL_MASS_KG * GIMBAL_RADIUS_GYR_M ** 2
    M_gimbal = J * MAX_GIMBAL_ACCEL + THRUST_MAX_N * THRUST_LINE_OFFSET_M + FRICTION_NM
    ratio = R_HORN / R_ARM
    M_servo = M_gimbal * ratio          # torque seen at servo shaft through the linkage
    torque_sf = SERVO_STALL_TORQUE_NM / M_servo

    # natural-frequency margins
    k_theta = LINK_STIFFNESS_N_PER_M * (R_ARM * 1e-3) ** 2
    f_link = np.sqrt(k_theta / J) / (2 * np.pi)
    out = {
        "contributors": [
            {"name": n, "play_mm": float(p), "play_deg": float(to_deg(p)),
             "rss_share_pct": float(100 * p ** 2 / (play ** 2).sum())}
            for n, p in zip(names, play)
        ],
        "arm_radius_mm": R_ARM, "horn_radius_mm": R_HORN,
        "worst_case_mm": float(wc_mm), "rss_mm": float(rss_mm),
        "worst_case_deg": float(wc_deg), "rss_deg": float(rss_deg),
        "deadband_limit_deg": DEADBAND_LIMIT_DEG,
        "deadband_wc_margin_deg": float(DEADBAND_LIMIT_DEG - wc_deg),
        "deadband_pass": bool(wc_deg < DEADBAND_LIMIT_DEG),
        "gimbal_inertia_kgm2": float(J),
        "required_servo_torque_Nm": float(M_servo),
        "servo_stall_torque_Nm": SERVO_STALL_TORQUE_NM,
        "torque_safety_factor": float(torque_sf),
        "torque_pass": bool(torque_sf >= 2.0),
        "linkage_mode_hz": float(f_link),
        "servo_bw_hz": SERVO_BW_HZ,
        "control_crossover_hz": CONTROL_CROSSOVER_HZ,
        "servo_to_control_ratio": SERVO_BW_HZ / CONTROL_CROSSOVER_HZ,
        "link_to_servo_ratio": float(f_link / SERVO_BW_HZ),
        "bending_hz": BENDING_HZ,
        "bending_to_servo_ratio": BENDING_HZ / SERVO_BW_HZ,
        "frequency_pass": bool(SERVO_BW_HZ / CONTROL_CROSSOVER_HZ >= 5.0
                               and f_link / SERVO_BW_HZ >= 2.0
                               and BENDING_HZ / SERVO_BW_HZ >= 2.0),
    }
    out["kinematics"] = kinematics()
    return out


def main() -> dict:
    RESULTS.mkdir(exist_ok=True)
    res = compute()
    (RESULTS / "tolerance_stack.json").write_text(json.dumps(res, indent=2))
    from .results_io import update_summary
    brief = {k: v for k, v in res.items() if k not in ("kinematics", "contributors")}
    brief.update({k: v for k, v in res["kinematics"].items() if "curve" not in k})
    update_summary("tolerance", brief)
    print(f"Backlash worst-case {res['worst_case_deg']:.3f} deg, RSS {res['rss_deg']:.3f} deg "
          f"(limit {DEADBAND_LIMIT_DEG}) -> {'PASS' if res['deadband_pass'] else 'FAIL'}")
    print(f"Servo torque SF {res['torque_safety_factor']:.2f}, linkage mode {res['linkage_mode_hz']:.1f} Hz")
    return res


if __name__ == "__main__":
    main()
