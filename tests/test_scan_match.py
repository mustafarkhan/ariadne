"""Laser scan matching: accuracy, honesty about what the walls cannot show, and the checks that
decide whether a match may correct the odometry."""
import math

import numpy as np
import pytest

from ariadne import se2
from ariadne.bench.scan_drive import ANGLES, drive
from ariadne.odometry import OdometryCore
from ariadne.scan_match import ScanMatcher, scan_to_points


def _view(pose, walls, rng=None, max_range=12.0):
    """Scan points seen from ``pose`` in a world of wall segments (x1, y1, x2, y2)."""
    w = np.asarray(walls, float)
    a = pose[2] + ANGLES
    d = np.stack([np.cos(a), np.sin(a)], 1)[:, None]
    e = (w[:, 2:] - w[:, :2])[None]
    ap = (w[:, :2] - pose[:2])[None]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        t, s = cross(ap, e) / cross(d, e), cross(ap, d) / cross(d, e)
    r = np.where((t > 0) & (s >= 0) & (s <= 1), t, np.inf).min(1)
    r = np.where(r < max_range, r, np.inf) + (rng.normal(0, 0.01, len(r)) if rng is not None else 0.0)
    return scan_to_points(r, ANGLES)


ROOM = [(-3, -2, 5, -2), (5, -2, 5, 2), (5, 2, -3, 2), (-3, 2, -3, -2)]
TUNNEL = [(-60, -1, 60, -1), (-60, 1, 60, 1)]


def test_match_recovers_motion_from_a_wrong_guess():
    rng = np.random.default_rng(0)
    true = np.array([0.25, -0.03, 0.12])
    m = ScanMatcher()
    r = m.match(m.keyframe(_view(np.zeros(3), ROOM, rng)), _view(true, ROOM, rng), np.zeros(3))
    assert r.ok and r.observed
    assert np.abs(r.delta - true).max() < 0.01
    err = r.delta - true
    assert err @ np.linalg.solve(r.cov, err) < 11.34


def test_straight_tunnel_reports_no_information_along_it():
    rng = np.random.default_rng(1)
    true, guess = np.array([0.2, 0.04, 0.03]), np.array([0.5, 0.0, 0.0])
    m = ScanMatcher()
    r = m.match(m.keyframe(_view(np.zeros(3), TUNNEL, rng)), _view(true, TUNNEL, rng), guess)
    assert r.ok and not r.observed
    assert r.delta[0] == pytest.approx(0.5, abs=0.02)  # left at the guess
    assert r.cov[0, 0] > 50 and r.cov[1, 1] < 0.1
    assert r.delta[1:] == pytest.approx(true[1:], abs=0.015)


def test_open_space_and_empty_scans_are_not_matched():
    m = ScanMatcher()
    assert m.keyframe(np.zeros((0, 2))) is None
    key = m.keyframe(_view(np.zeros(3), ROOM))
    assert not m.match(key, np.zeros((0, 2)), np.zeros(3)).ok
    assert not m.match(key, _view(np.zeros(3), ROOM) * 3.0, np.zeros(3)).ok  # a different place
    nan = np.full((100, 2), np.nan)
    assert m.keyframe(nan) is None and not m.match(key, nan, np.zeros(3)).ok


def _feed(core, seconds, v_wheel, pose_at, t0=0.0, gyro=0.0, walls=ROOM):
    """Wheels and gyro at 50 Hz, scans at 10 Hz. pose_at(t) is where the robot really is."""
    for k in range(int(seconds * 50)):
        t = t0 + (k + 1) * 0.02
        core.on_wheel(t, v_wheel, gyro)
        core.on_imu(t, t, gyro)
        if k % 5 == 4:
            p = _view(pose_at(t), walls)
            core.on_scan(t, np.hypot(*p.T), np.arctan2(p[:, 1], p[:, 0]), p)
    return t0 + seconds


def test_sliding_slower_than_the_wheels_is_measured():
    core = OdometryCore()
    _feed(core, 4.0, 0.5, lambda t: np.array([0.2 * t, 0.0, 0.0]))
    assert core.ekf.pose[0] == pytest.approx(0.8, abs=0.1)  # the wheels claim 2.0
    assert core.scan_slips > 0


def test_walls_moving_past_a_standing_robot_do_not_move_it():
    core = OdometryCore()
    t = _feed(core, 2.0, 0.0, lambda t: np.zeros(3))
    _feed(core, 3.0, 0.1, lambda t: np.array([0.8 * (t - 2.0), 0.0, 0.0]), t0=t)  # a vehicle fills the view
    assert core.ekf.pose[0] < 0.4  # the wheels claim 0.3, the walls 2.4
    assert core.scan_rejected > 0
    assert core.ekf.position_std > 0.5  # but the contradiction is not hidden


def test_match_that_contradicts_the_gyro_is_dropped():
    core = OdometryCore()
    _feed(core, 3.0, 0.1, lambda t: np.array([0.1 * t, 0.0, 0.1 * t]))
    assert abs(core.ekf.pose[2]) < 0.06
    assert core.scan_rejected > 0


def test_scan_with_a_foreign_clock_is_ignored():
    core = OdometryCore()
    t = _feed(core, 1.0, 0.0, lambda t: np.zeros(3))
    p = _view(np.array([0.3, 0.0, 0.0]), ROOM)
    for k in range(10):
        core.on_scan(t + 1000 + k, np.hypot(*p.T), np.arctan2(p[:, 1], p[:, 0]), p)
    assert core.scan_updates == 0 and abs(core.ekf.pose[0]) < 1e-3


@pytest.mark.parametrize("fault", ["none", "slide", "wedged"])
def test_reactor_building_position_holds_when_the_wheels_lie(fault):
    r = drive(3, "reactor_building", distance=16.0, fault=fault, scan_hz=5.0)
    assert r.clearance_m > 0.3
    assert r.error_m < 0.3
    assert r.nees < 9.21


def test_scans_carry_the_position_while_the_wheels_are_silent():
    core = OdometryCore()
    rng = np.random.default_rng(3)
    for i in range(400):
        t = i * 0.02
        x = 0.4 * max(0.0, t - 3.0)
        if t < 3.0:
            core.on_wheel(t, 0.0, 0.0)
        core.on_imu(t, t, 0.0)
        core.tick(t)
        if i % 5 == 0:
            p = _view(np.array([x, 0.0, 0.0]), ROOM, rng)
            core.on_scan(t, np.hypot(*p.T), np.arctan2(p[:, 1], p[:, 0]), p)
    assert core.ekf.pose[0] == pytest.approx(x, abs=0.25)  # up to 0.2 m since the last keyframe
