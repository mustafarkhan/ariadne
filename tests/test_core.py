import math

import numpy as np
import pytest

from ariadne import se2
from ariadne.breadcrumbs import Breadcrumbs
from ariadne.fusion import FusionConfig, PlanarEKF
from ariadne.linkloss import LinkLossConfig, LinkLossSupervisor, Mode


def test_compose_between_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = np.array([*rng.normal(0, 5, 2), rng.uniform(-math.pi, math.pi)])
        d = np.array([*rng.normal(0, 1, 2), rng.uniform(-1, 1)])
        b = se2.compose(a, d)
        assert np.allclose(se2.between(a, b), d, atol=1e-9)


def test_goal_after_motion_matches_pose_algebra():
    rng = np.random.default_rng(1)
    for _ in range(50):
        goal_world = rng.normal(0, 10, 2)
        a = np.array([*rng.normal(0, 3, 2), rng.uniform(-3, 3)])
        d = np.array([*rng.normal(0, 0.3, 2), rng.uniform(-0.5, 0.5)])
        b = se2.compose(a, d)
        g_a = se2.between(a, np.array([*goal_world, 0]))[:2]
        g_b = se2.between(b, np.array([*goal_world, 0]))[:2]
        assert np.allclose(se2.goal_after_motion(g_a, d), g_b, atol=1e-9)


def test_habitat_delta_conversion():
    # PointNav-VO "move forward 0.25 m": dz = -0.25 in Habitat (z backward)
    assert np.allclose(se2.from_habitat_delta(0.0, -0.25, 0.0), [0.25, 0.0, 0.0])


def test_compose_jacobians_numeric():
    a, d = np.array([1.0, 2.0, 0.7]), np.array([0.3, -0.1, 0.2])
    jx, ju = se2.compose_jacobians(a, d)
    eps = 1e-6
    for i in range(3):
        e = np.zeros(3)
        e[i] = eps
        num = (se2.compose(a + e, d) - se2.compose(a - e, d)) / (2 * eps)
        assert np.allclose(jx[:, i], num, atol=1e-5)
        num = (se2.compose(a, d + e) - se2.compose(a, d - e)) / (2 * eps)
        assert np.allclose(ju[:, i], num, atol=1e-5)


def _drive(ekf, n, v=0.5, w=0.05, dt=0.2):
    for _ in range(n):
        ekf.predict(v * dt, w, dt)


def test_ekf_uncertainty_grows_without_fixes_and_shrinks_with_one():
    ekf = PlanarEKF()
    s0 = ekf.position_std
    _drive(ekf, 200)
    assert ekf.position_std > s0
    big = ekf.position_std
    ekf.update_position(ekf.pose[:2], np.eye(2) * 0.01, gate=False)
    assert ekf.position_std < big / 5


def test_ekf_rejects_spoofed_fix_but_accepts_consistent_one():
    ekf = PlanarEKF()
    _drive(ekf, 100)
    good = ekf.update_position(ekf.pose[:2] + 0.3, np.eye(2) * 0.25)
    assert good.accepted
    spoof = ekf.update_position(ekf.pose[:2] + np.array([40.0, 0]), np.eye(2) * 0.25)
    assert not spoof.accepted


def test_vo_update_corrects_wrong_wheel_scale():
    """Wheels read 10 % short; an accurate VO delta must pull the estimate to the truth."""
    ekf = PlanarEKF(FusionConfig(vo_gate=False))
    truth = np.zeros(3)
    for _ in range(100):
        d = np.array([0.1, 0.0, 0.0])
        truth = se2.compose(truth, d)
        ekf.predict(0.09, 0.0, 0.2)
        ekf.update_vo(d, np.diag([1e-6, 1e-6, 1e-6]))
    assert abs(ekf.pose[0] - truth[0]) < 0.05


def test_standstill_calibrates_gyro_bias():
    ekf = PlanarEKF()
    for _ in range(50):
        ekf.predict(0.0, 0.002, 0.2)
        ekf.update_standstill(0.002, 0.2)
    assert abs(ekf.x[3] - 0.002) < 3e-4


def test_breadcrumbs_cut_loops_and_point_home():
    b = Breadcrumbs(spacing_m=1.0, loop_cut_m=1.5)
    path = [(x, 0.0) for x in range(10)] + [(9, y) for y in range(1, 5)] + [(x, 4) for x in range(8, 4, -1)] \
        + [(5, y) for y in range(3, -1, -1)]  # a loop that comes back to (5, 0)
    for p in path:
        b.add(np.array([*p, 0.0]))
    route = b.return_route()
    assert len(route) < len(b.crumbs)
    assert np.allclose(route[-1], [0, 0])
    dist, bearing = b.goal_vector(np.array([5.0, 0.0, 0.0]))
    assert dist == pytest.approx(5.0) and abs(abs(bearing) - math.pi) < 1e-9


def test_linkloss_stops_holds_then_returns_or_holds_safe():
    sup = LinkLossSupervisor(LinkLossConfig(hold_s=5, max_position_std_m=2.0))
    sup.heartbeat(0.0)
    assert sup.step(0.1, 1.0, 0.5, 20).mode == Mode.NOMINAL
    cmd = sup.step(1.0, 1.0, 0.5, 20)  # heartbeat 1 s old
    assert cmd.mode == Mode.STOPPING and cmd.stop
    assert sup.step(1.5, 0.0, 0.5, 20).mode == Mode.HOLDING
    assert not sup.stop_violation
    assert sup.step(7.0, 0.0, 0.5, 20).mode == Mode.RETURNING
    assert sup.step(8.0, 0.5, 2.5, 18).mode == Mode.HOLD_SAFE  # pose got too uncertain
    sup.heartbeat(9.0)
    assert sup.step(9.1, 0.0, 2.5, 18).mode == Mode.NOMINAL


def test_linkloss_flags_late_stop():
    sup = LinkLossSupervisor(LinkLossConfig(stop_deadline_s=1.0))
    sup.heartbeat(0.0)
    sup.step(0.6, 1.0, 0.1, None)
    sup.step(2.5, 0.0, 0.1, None)
    assert sup.stop_violation


def test_linkloss_return_disabled_holds_safe():
    sup = LinkLossSupervisor(LinkLossConfig(hold_s=1, allow_return=False))
    sup.heartbeat(0.0)
    sup.step(0.6, 0.0, 0.1, 10)
    assert sup.step(2.0, 0.0, 0.1, 10).mode == Mode.HOLD_SAFE


def test_sky_gate_rejects_fixes_deep_underground():
    from ariadne.plausibility import SkyGate

    g = SkyGate(max_depth_m=10.0)
    g.set_entry((0.0, 0.0))
    assert g.allow_gnss((3.0, 4.0))
    assert not g.allow_gnss((30.0, 0.0))
    assert g.rejected == 1


def test_wheel_scale_state_keeps_filter_consistent():
    """A 4 % wheel scale error over 100 m must stay inside the reported 3-sigma."""
    import numpy as np

    from ariadne.fusion import PlanarEKF

    ekf = PlanarEKF()
    ekf.reset(np.zeros(3))
    for _ in range(500):
        ekf.predict(0.2 * 1.04, 0.0, 0.2)  # wheels over-report by 4 %, robot drives 100 m straight
    err = abs(ekf.pose[0] - 100.0)
    assert err < 3 * ekf.position_std


def _scan(front):
    import numpy as np

    a = np.linspace(-np.pi, np.pi, 181)
    r = np.full_like(a, 3.0)
    r[np.abs(a) < 0.5] = front
    return r, a


def test_stall_detected_when_wedged():
    from ariadne.stall import StallDetector

    d = StallDetector()
    t = 0.0
    for _ in range(20):  # wheels claim 0.06 m per 0.1 s, wall stays 0.3 m ahead
        d.add_wheel(0.06)
        t += 0.1
        d.update_scan(t, *_scan(0.3))
    assert d.stalled


def test_no_stall_when_really_approaching_or_in_open_corridor():
    from ariadne.stall import StallDetector

    d = StallDetector()
    t, front = 0.0, 1.4
    for _ in range(15):
        d.add_wheel(0.05)
        front -= 0.05
        t += 0.1
        d.update_scan(t, *_scan(front))
    assert not d.stalled
    d2 = StallDetector()  # nothing close ahead: no decision, never a stall
    for k in range(20):
        d2.add_wheel(0.06)
        d2.update_scan(0.1 * k, *_scan(float("inf")))
    assert not d2.stalled


def test_no_stall_when_driving_alongside_a_wall():
    """A side wall 0.5 m away is seen at 1.4 m in a 20-degree sector and its range does not
    shrink while driving parallel to it. That used to look like wheel spin (Gazebo, Dec 2026)."""
    from ariadne.stall import StallDetector

    a = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    with np.errstate(divide="ignore"):
        r = np.where(np.sin(a) > 0.05, 0.5 / np.sin(a), np.inf)  # wall on the left, parallel
    r = np.minimum(r, 12.0)
    d = StallDetector()
    for k in range(40):
        d.add_wheel(0.05)
        d.update_scan(0.1 * k, r, a)
    assert not d.stalled


def test_stall_releases_when_path_ahead_is_clear():
    """Once stalled, driving on with nothing in the swept path must clear the stall, or the
    estimate freezes while the robot really moves (Gazebo reactor run, Dec 2026)."""
    from ariadne.stall import StallDetector

    d = StallDetector()
    t = 0.0
    for _ in range(20):
        d.add_wheel(0.06); t += 0.1; d.update_scan(t, *_scan(0.3))
    assert d.stalled
    for _ in range(20):
        d.add_wheel(0.06); t += 0.1; d.update_scan(t, *_scan(float("inf")))
    assert not d.stalled
