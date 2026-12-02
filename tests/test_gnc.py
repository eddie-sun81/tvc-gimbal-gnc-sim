"""Unit tests: quaternion conservation, hover trim, EKF convergence, actuator limits, margins."""
import numpy as np

from src.dynamics import DEG, G, TVCPlant, VehicleParams, quat_from_tilt, quat_to_rot
from src.estimator_control import LQRController, margins
from src.simulation import DT, Scenario, simulate
from src.tolerance_stack import compute


def test_quaternion_unit_norm_conserved():
    """Aggressive tumble with gimbal activity: raw (pre-renormalisation) norm drift stays tiny."""
    plant = TVCPlant(VehicleParams(), DT, w0=(3.0, -2.0, 4.0), q0=quat_from_tilt(0.4, -0.3, 1.0))
    rng = np.random.default_rng(0)
    for k in range(4000):
        g = 0.2 * np.sin(2 * np.pi * 3 * plant.t) * np.ones(2) + 0.05 * rng.normal(size=2)
        plant.step(g, 0.0, plant.par.mass * G)
    assert plant.max_norm_err < 1e-9
    assert abs(np.linalg.norm(plant.x[6:10]) - 1.0) < 1e-12


def test_hover_equilibrium_trim():
    """T = m g, gimbal centred, no wind: the open-loop plant stays at rest."""
    plant = TVCPlant(VehicleParams(), DT)
    p0 = plant.x[0:3].copy()
    for _ in range(int(5 / DT)):
        plant.step((0.0, 0.0), 0.0, plant.par.mass * G)
    assert np.linalg.norm(plant.x[0:3] - p0) < 1e-9
    assert np.linalg.norm(plant.x[3:6]) < 1e-9
    assert np.linalg.norm(plant.x[10:13]) < 1e-9
    assert abs(plant.x[6] - 1.0) < 1e-12


def test_hover_trim_thrust_to_weight():
    par = VehicleParams()
    assert abs(par.thrust_max / (par.mass * G) - 1.4) < 1e-9


def test_closed_loop_holds_hover_with_truth_state():
    for kind in ("LQR", "PID"):
        r = simulate(Scenario(controller=kind, duration=3.0, theta_step_deg=0.0, noise=False,
                              use_truth=True))
        assert np.abs(r["theta"]).max() < 1e-3 and abs(r["z"][-1] - 1.0) < 1e-3


def test_ekf_converges_and_is_consistent():
    r = simulate(Scenario(controller="LQR", duration=6.0, seed=3, theta_step_deg=0.0,
                          init_att_err_deg=3.0))
    t = r["t"]
    late = t >= 2.0
    err = np.hypot(r["att_err_x"], r["att_err_y"])
    assert np.degrees(err[0]) > 0.5                       # started off
    assert np.degrees(err[late].max()) < 0.8              # converged
    assert np.degrees(err[late].mean()) < 0.3
    for ax in ("x", "y"):                                 # inside the 3-sigma bounds
        assert np.all(np.abs(r[f"att_err_{ax}"][late]) <= 3 * r[f"sig_{ax}"][late])
    assert np.abs(r["bg_err_x"][late]).max() < 3 * r["bg_sig_x"][late].max()
    assert np.abs(r["z_err"][late]).max() < 0.1


def test_ekf_survives_imu_dropout():
    r = simulate(Scenario(controller="LQR", duration=5.0, seed=4, dropout=(2.5, 0.2)))
    t = r["t"]
    d = (t >= 2.5) & (t < 2.7)
    assert r["sig_x"][d].max() > 1.5 * r["sig_x"][t < 2.5][-1]       # covariance grows
    assert np.degrees(np.abs(r["att_err_x"][t > 3.5]).max()) < 0.8   # recovers
    assert r["point_err_deg"][t > 3.0].max() < 1.5                 # pointing stays bounded


def test_actuator_saturation_bounds_and_slew():
    par = VehicleParams()
    plant = TVCPlant(par, DT)
    prev, max_rate = plant.gimbal_angles.copy(), 0.0
    for k in range(1600):
        cmd = 1.0 * np.sign(np.sin(2 * np.pi * 2.0 * plant.t))  # 57 deg demand, square wave
        plant.step((cmd, -cmd), 0.0, par.mass * G)
        a = plant.gimbal_angles
        assert np.all(np.abs(a) <= par.gimbal_limit + 1e-12)
        max_rate = max(max_rate, np.abs(plant.x[[14, 16]]).max())
    assert max_rate <= par.servo_slew + 1e-9
    assert plant.last_gimbal_cmd_sat
    assert np.abs(plant.gimbal_angles).max() > 0.99 * par.gimbal_limit  # actually reached the stop


def test_transport_delay_is_15ms():
    par = VehicleParams()
    plant = TVCPlant(par, DT)
    plant.step((0.1, 0.0), 0.0, par.mass * G)
    moved_at = None
    for k in range(1, 20):
        plant.step((0.1, 0.0), 0.0, par.mass * G)
        if moved_at is None and plant.x[13] > 1e-9:
            moved_at = k
    assert moved_at is not None
    assert abs((moved_at + 1) * DT - par.delay_s) <= DT + 1e-12


def test_gimbal_command_clipped_in_closed_loop():
    r = simulate(Scenario(controller="LQR", duration=3.0, theta_step_deg=40.0, noise=False,
                          use_truth=True))
    assert np.abs(r["cmd_x"]).max() <= 15 * DEG + 1e-12
    assert np.abs(r["cmd_y"]).max() <= 15 * DEG + 1e-12
    assert np.abs(r["servo_y"]).max() <= 15 * DEG + 1e-9


def test_loop_margins_and_delay_penalty():
    par = VehicleParams()
    for kind in ("LQR", "PID"):
        with_d, no_d = margins(kind, par, True), margins(kind, par, False)
        assert with_d["phase_margin_deg"] > 30.0
        assert no_d["phase_margin_deg"] > with_d["phase_margin_deg"] + 5.0
        assert with_d["gain_margin_db"] > 6.0
    assert np.all(np.real(LQRController(par, DT).poles) < 0)


def test_tolerance_stack_requirements():
    t = compute()
    assert t["rss_deg"] < t["worst_case_deg"] < 0.30
    assert t["torque_safety_factor"] >= 2.0
    assert t["frequency_pass"]
