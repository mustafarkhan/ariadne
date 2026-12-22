import math

import numpy as np
import pytest

from ariadne.bench.scan_drive import drive
from ariadne.odometry import OdometryConfig, OdometryCore
from ariadne.slip import SlipDetector


def _run(det, seconds, wheel, robot, pitch=lambda t: 0.0, t0=0.0, dt=0.02):
    """wheel and robot are speeds over time; the accelerometer feels the robot's and the slope."""
    seen = False
    for i in range(round(seconds / dt)):
        t = t0 + i * dt
        accel = (robot(t + dt) - robot(t)) / dt - 9.81 * math.sin(pitch(t)) + 0.1
        seen |= det.update(dt, accel, (pitch(t + dt) - pitch(t)) / dt, wheel(t))
    return seen


def _ramp(t, t0, v0, v1, over=0.3):
    return v0 + (v1 - v0) * min(1.0, max(0.0, (t - t0) / over))


def test_sudden_loss_of_grip_is_seen_and_ends_when_grip_returns():
    det = SlipDetector()
    wheel = lambda t: _ramp(t, 2.0, 0.0, 0.6)  # noqa: E731
    robot = lambda t: wheel(t) if t < 6 else _ramp(t, 6, 0.6, 0.0) if t < 10 else _ramp(t, 10, 0.0, 0.6)  # noqa: E731
    assert not _run(det, 5.9, wheel, robot)
    assert _run(det, 1.0, wheel, robot, t0=5.9) and det.slipping
    _run(det, 3.0, wheel, robot, t0=6.9)
    assert det.slipping
    _run(det, 3.0, wheel, robot, t0=9.9)
    assert not det.slipping and det.events == 1


@pytest.mark.parametrize("sign", [1, -1])
def test_driving_onto_a_ramp_and_braking_are_not_slip(sign):
    v = lambda t: sign * _ramp(t, 2.0, 0.0, 0.6) * (1 - _ramp(t, 12.0, 0.0, 1.0))  # noqa: E731
    pitch = lambda t: _ramp(t, 6.0, 0.0, 0.17, 1.0)  # 10 degrees within a second  # noqa: E731
    assert not _run(SlipDetector(), 15.0, v, v, pitch)


def test_missing_accelerometer_changes_nothing():
    core = OdometryCore()
    for i in range(500):
        core.on_wheel(i * 0.02, 0.5, 0.0)
        core.on_imu(i * 0.02, i * 0.02, 0.0)
    assert core.slip.events == 0 and core.ekf.pose[0] == pytest.approx(5.0, abs=0.1)
    core.on_imu(10.0, 10.0, 0.0, float("nan"), 0.0)
    assert np.isfinite(core.ekf.P).all()


@pytest.mark.parametrize("fault", ["slide", "wedged"])
def test_straight_tunnel_reports_slip_as_uncertainty(fault):
    r = drive(1, "pipeline_culvert", 20, fault, scan_hz=2)
    assert r.core.slip.events >= 1 and r.std_m > 3.0 and r.nees < 5.99  # 3 m: the default return limit
    blind = drive(1, "pipeline_culvert", 20, fault, scan_hz=2, accel=False)
    assert blind.std_m < 3.0


def test_unverified_distance_is_counted_and_can_be_distrusted():
    cores = [OdometryCore(OdometryConfig(unverified_sigma_share=s)) for s in (0.0, 0.2)]
    for core in cores:
        for i in range(1000):
            core.on_wheel(i * 0.02, 0.5, 0.0)
            core.on_imu(i * 0.02, i * 0.02, 0.0)
        assert core.unverified_m == pytest.approx(10.0, abs=0.1)
    assert cores[1].ekf.position_std > cores[0].ekf.position_std + 1.0
    core = cores[1]
    assert core.on_fix(core.ekf.pose[:2], 0.1, is_gnss=False)[0].accepted and core.unverified_m == 0.0
