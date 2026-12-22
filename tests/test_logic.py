"""Regression tests for the logic review before the Gazebo work (Dec 2026). Each one failed, or
could not be written, against the code before it."""
import math

import numpy as np
import pytest

from ariadne.breadcrumbs import Breadcrumbs
from ariadne.fusion import PlanarEKF
from ariadne.linkloss import LinkLossConfig, LinkLossSupervisor, Mode
from ariadne.odometry import OdometryCore
from ariadne.returning import ReturnDriver
from ariadne.stall import StallDetector
from ariadne.vo.pairing import FramePairer


# ------------------------------------------------------------------ bad numbers
def test_nan_fix_is_rejected_and_leaves_the_state_alone():
    for gate in (True, False):
        ekf = PlanarEKF()
        assert not ekf.update_position([math.nan, 0.0], np.eye(2), gate=gate).accepted
        assert np.isfinite(ekf.x).all() and np.isfinite(ekf.P).all()


@pytest.mark.parametrize("std", [math.nan, math.inf])
def test_unknown_position_never_allows_a_return(std):
    sup = LinkLossSupervisor(LinkLossConfig(hold_s=1))
    sup.heartbeat(0.0)
    sup.step(1.0, 0.0, 0.1, 20)
    assert sup.step(3.0, 0.0, std, 20).mode == Mode.HOLD_SAFE
    sup.heartbeat(4.0)
    sup.step(4.0, 0.0, 0.1, 20)
    sup.step(5.0, 0.0, 0.1, 20)
    assert sup.step(7.0, 0.0, 0.1, 20).mode == Mode.RETURNING
    assert sup.step(7.1, 0.0, std, 20).mode == Mode.HOLD_SAFE


# ------------------------------------------------------------------ link
def test_good_radio_margin_does_not_hide_a_dead_console():
    sup = LinkLossSupervisor()
    sup.heartbeat(0.0)
    for k in range(20):
        sup.margin(0.1 * k, True)
        cmd = sup.step(0.1 * k, 0.5, 0.1, 5)
    assert cmd.mode == Mode.STOPPING


def test_low_margin_is_a_lost_link_even_with_heartbeats():
    sup = LinkLossSupervisor()
    sup.heartbeat(0.0)
    sup.margin(0.0, False)
    assert sup.step(0.0, 0.5, 0.1, 5).mode == Mode.STOPPING
    sup.heartbeat(0.2)
    sup.margin(0.2, True)
    assert sup.step(0.2, 0.5, 0.1, 5).mode == Mode.NOMINAL


def test_margin_alone_keeps_the_link_up_without_a_console_heartbeat():
    sup = LinkLossSupervisor()
    sup.margin(0.0, True)
    assert sup.step(0.3, 0.5, 0.1, 5).mode == Mode.NOMINAL
    assert sup.step(0.6, 0.5, 0.1, 5).mode == Mode.STOPPING


def test_a_robot_that_never_stops_is_flagged():
    sup = LinkLossSupervisor()
    sup.heartbeat(0.0)
    for k in range(20):
        sup.step(0.1 * k, 0.6, 0.1, 5)
    assert sup.stop_violation


# ------------------------------------------------------------------ stall
def _scan(front):
    a = np.linspace(-np.pi, np.pi, 181)
    r = np.full_like(a, 3.0)
    r[np.abs(a) < 0.5] = front
    return r, a


@pytest.mark.parametrize("v", [0.1, 0.2, 0.25, 0.6])
def test_stall_is_seen_at_any_speed(v):
    d = StallDetector()
    for k in range(50):
        d.add_wheel(v * 0.1)
        d.update_scan(0.1 * k, *_scan(0.4))
    assert d.stalled


def test_stall_clears_when_the_robot_backs_off():
    d = StallDetector()
    t = 0.0
    for _ in range(30):
        d.add_wheel(0.06); t += 0.1; d.update_scan(t, *_scan(0.4))
    assert d.stalled
    for k in range(10):
        d.add_wheel(-0.06); t += 0.1; d.update_scan(t, *_scan(0.4 + 0.06 * (k + 1)))
    assert not d.stalled


def test_single_old_disagreement_is_not_a_stall():
    d = StallDetector()
    t = 0.0
    d.update_scan(t, *_scan(0.4))
    for _ in range(5):
        d.add_wheel(0.06); t += 0.1; d.update_scan(t, *_scan(0.4))  # once, briefly
        for _ in range(12):  # then creeping: no verdict either way
            d.add_wheel(0.0035); t += 0.1; d.update_scan(t, *_scan(0.4))
    assert not d.stalled


def test_turning_through_a_bend_is_not_a_stall():
    segs = [((-9, -1.5), (3, -1.5)), ((3, -1.5), (3, 9)), ((0, 1.5), (0, 9)), ((-9, 1.5), (0, 1.5))]
    a = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    x, y, th = -1.5, 0.0, 0.0
    d = StallDetector()
    for k in range(250):
        w = 0.25 if x > 1.0 and th < np.pi / 2 else 0.0
        x, y, th = x + 0.03 * math.cos(th), y + 0.03 * math.sin(th), th + 0.1 * w
        c, s = np.cos(a + th), np.sin(a + th)
        r = np.full(360, 12.0)
        for (x1, y1), (x2, y2) in segs:
            ex, ey = x2 - x1, y2 - y1
            with np.errstate(divide="ignore", invalid="ignore"):
                den = c * ey - s * ex
                q, u = ((x1 - x) * ey - (y1 - y) * ex) / den, ((x1 - x) * s - (y1 - y) * c) / den
            hit = (q > 0) & (u >= 0) & (u <= 1)
            r[hit] = np.minimum(r[hit], q[hit])
        d.add_wheel(0.03, 0.1 * w)
        assert not d.update_scan(0.1 * k, r, a)


def test_wedged_robot_that_pivots_is_still_a_stall():
    """Gazebo reactor run: the tracks push the hull round while it is stuck against the wall."""
    d = StallDetector()
    for k in range(12):
        d.add_wheel(0.06, 0.05)
        d.update_scan(0.1 * k, *_scan(0.45 + 0.01 * k))
    assert d.stalled


# ------------------------------------------------------------------ odometry core
def _run(core, t, seconds, v=0.0, w=0.0, gyro=None, wheels=True, imu=True, hz=50, each=None):
    """Feed sensors at ``hz`` and tick at 20 Hz-ish, as the ROS node does. Returns the end time."""
    for k in range(int(round(seconds * hz))):
        t += 1.0 / hz
        if wheels:
            core.on_wheel(t, v, w)
        if imu:
            core.on_imu(t, 1000.0 + t, w if gyro is None else gyro(k))
        if k % 2 == 0:
            core.tick(t)
        if each:
            each(k, t)
    return t


def test_no_pose_before_wheel_odometry():
    core = OdometryCore()
    _run(core, 0.0, 2.0, wheels=False)
    assert not core.ready


def test_quiet_wheels_stop_the_distance_and_grow_the_std():
    core = OdometryCore()
    t = _run(core, 0.0, 10.0, v=0.5)
    x, std = core.ekf.pose[0], core.ekf.position_std
    _run(core, t, 6.0, wheels=False)  # driver died at 0.5 m/s; the last value used to be kept for ever
    assert core.ekf.pose[0] - x < 0.3
    assert core.ekf.position_std > std + 1.5  # past the 2 m return limit


def test_quiet_gyro_falls_back_to_the_wheels():
    core = OdometryCore()
    t = _run(core, 0.0, 10.0, v=0.5)
    yaw_std = math.sqrt(core.ekf.P[2, 2])
    t = _run(core, t, 4.0, v=0.5, w=0.2, imu=False)  # the pose used to freeze here
    assert core.ekf.distance == pytest.approx(7.0, abs=0.1)
    assert core.ekf.pose[2] == pytest.approx(0.8, abs=0.05)
    assert math.sqrt(core.ekf.P[2, 2]) > yaw_std + 0.1
    _run(core, t, 2.0, v=0.5)  # and back
    assert core.ekf.distance == pytest.approx(8.0, abs=0.15)


def test_late_imu_samples_are_not_integrated_twice():
    core = OdometryCore()
    t = _run(core, 0.0, 4.0, v=0.5)
    t1 = _run(core, t, 1.0, v=0.5, imu=False)
    for k in range(50):  # the missing second arrives in one burst
        core.on_imu(t1, 1000.0 + t + 0.02 * (k + 1), 0.0)
    assert core.ekf.distance == pytest.approx(2.5, abs=0.05)


def test_clock_jump_is_not_elapsed_time():
    core = OdometryCore()
    core.on_wheel(0.0, 0.5)  # sim time not received yet: the clock reads zero
    core.tick(5000.0)
    assert core.ekf.position_std < 0.1 and core.ekf.distance == 0.0


@pytest.mark.parametrize("bias,noise", [(0.0015, 0.03), (0.012, 0.003)])
def test_standstill_calibration_with_realistic_gyros(bias, noise):
    """Per-sample noise or bias above the old 0.01 rad/s limit used to disable the calibration."""
    rng = np.random.default_rng(0)
    core = OdometryCore()
    _run(core, 0.0, 30.0, gyro=lambda k: bias + rng.normal(0, noise))
    assert core.ekf.x[3] == pytest.approx(bias, abs=0.0015)
    assert abs(core.ekf.pose[2]) < 0.05


def test_turning_is_not_taken_for_gyro_bias():
    core = OdometryCore()
    _run(core, 0.0, 10.0, w=0.1)
    assert abs(core.ekf.x[3]) < 1e-6 and core.ekf.pose[2] == pytest.approx(1.0, abs=0.03)


def test_non_finite_inputs_count_as_silence():
    core = OdometryCore()
    t = _run(core, 0.0, 2.0, v=0.5)
    _run(core, t, 2.0, v=math.nan, gyro=lambda k: math.nan)
    assert np.isfinite(core.ekf.x).all() and np.isfinite(core.ekf.P).all()
    assert core.ekf.position_std > 0.5


@pytest.mark.parametrize("fraction", [0.0, 0.4, 0.6, 0.8])
def test_spoofer_cannot_hold_the_estimate_at_the_portal(fraction):
    """Fixes that follow the robot too slowly kept the estimate shallow, so the depth check that
    should refuse them never fired. The fixes also bent the wheel scale, which kept adding error after
    the spoofer was shut out: up to 18 m after 50 m."""
    core = OdometryCore()
    rng = np.random.default_rng(3)

    def spoof(k, t):
        true_x = 0.5 * t
        if k % 50 == 0:
            fake = true_x if true_x < 2 else 2 + fraction * (true_x - 2)
            core.on_fix((fake + rng.normal(0, 0.3), 0.0), 0.5, True)

    _run(core, 0.0, 100.0, v=0.5, each=spoof)
    assert core.rejected > 70
    assert abs(core.ekf.pose[0] - 50.0) < 3.0
    assert abs(core.ekf.x[7]) < 0.01


def test_marker_deep_inside_is_still_accepted():
    core = OdometryCore()
    _run(core, 0.0, 60.0, v=0.5)
    assert core.on_fix((30.2, 0.1), 0.1, False)[0].accepted
    assert not core.on_fix((30.2, 0.1), 0.5, True)[0].accepted


# ------------------------------------------------------------------ cameras
def test_frozen_camera_is_not_paired_with_itself():
    p = FramePairer()
    a, b = np.zeros(1), np.ones(1)
    p.add("rgb", a); p.add("depth", a)
    assert p.take() == ({}, {})
    p.add("rgb", b)  # depth camera died
    prev, cur = p.take()
    assert list(cur) == ["rgb"] and prev["rgb"] is a and cur["rgb"] is b
    assert p.take() is None and p.active == []  # both dead: no measurement at all


# ------------------------------------------------------------------ return route
ROUTE = [np.array([float(x), 0.0]) for x in range(20, -1, -1)]


def test_return_goals_face_along_the_route():
    d = ReturnDriver()
    d.start(ROUTE)
    g = d.update((20, 0), 0.0)
    assert (g.x, abs(g.yaw)) == (15.0, pytest.approx(math.pi))
    d.k = 20
    assert abs(d._heading(20)) == pytest.approx(math.pi)


def test_goal_accepted_after_the_return_ended_is_cancelled():
    d = ReturnDriver()
    d.start(ROUTE)
    g = d.update((20, 0), 0.0)
    d.stop()  # link came back: the operator drives
    assert not d.on_accepted(g.seq, True, 0.1)


def test_result_of_a_replaced_goal_is_ignored():
    d = ReturnDriver()
    d.start(ROUTE)
    g1 = d.update((20, 0), 0.0)
    assert d.on_accepted(g1.seq, True, 0.1)
    g2 = d.update((16, 0), 5.0)
    assert g2.x == 10.0
    d.on_result(g1.seq, False, 5.1)  # preempted
    assert d.failures == 0 and d.update((16, 0), 5.2) is None


def test_blocked_route_gives_up_instead_of_retrying_for_ever():
    d = ReturnDriver()
    d.start(ROUTE)
    sent, t = 0, 0.0
    while not d.failed and t < 60:
        g = d.update((20, 0), t)
        if g:
            sent += 1
            d.on_accepted(g.seq, True, t)
            d.on_result(g.seq, False, t)
        t += 0.1
    assert d.failed and sent == d.max_failures and t > 3
    sup = LinkLossSupervisor(LinkLossConfig(hold_s=1))
    assert sup.abort_return("blocked") is None  # only while returning
    sup.heartbeat(0.0)
    sup.step(1.0, 0.0, 0.1, 20)
    sup.step(3.0, 0.0, 0.1, 20)
    assert sup.abort_return("blocked").stop
    assert sup.step(3.1, 0.0, 0.1, 20).mode == Mode.HOLD_SAFE


def test_silent_goal_server_counts_as_failure():
    d = ReturnDriver()
    d.start(ROUTE)
    assert d.update((20, 0), 0.0) and d.update((20, 0), 4.0) is None
    assert d.update((20, 0), 5.1) is None and d.failures == 1
    assert d.update((20, 0), 6.2).seq == 2


def test_interrupted_return_does_not_go_back_to_the_far_end():
    b = Breadcrumbs()
    for x in range(51):
        b.add([x, 0])
    d = ReturnDriver()
    d.start(b.return_route((50, 0)))
    for x in np.arange(50, 20, -0.5):
        d.update((x, 0), 0.0)
    here = (20.0, 2.0)  # 2 m off the trail when the link came back
    b.rejoin(d.remaining(here), here)
    route = b.return_route(here)
    assert max(p[0] for p in route) <= 21 and np.allclose(route[-1], [0, 0])
