# Changelog

All results are from simulation unless a section says otherwise.

## 0.3.0 (2026-12-11)

- Scan-based return and wheel-spin/stall detection (AR-12) on the swept corridor.
- Stall detector releases in open space; stalled wheel distance grows the reported std.
- HD Gazebo worlds (`make_world --hd`); all four HD missions returned home within 1.2 m.
- Gazebo ground truth no longer double-counts the spawn offset; earlier results re-scored.
- Return node no longer idles after a goal finishes.
- Field kit spec and test protocol (`docs/HARDWARE.md`).
- Demo video composers in `sim/video/`.

## 0.2.0 (2026-12-08)

- Test campaign: 4,000 simulated tunnels in eight environments with fault injection
  (wheel-spin bursts, gyro failure, jumping and slow GNSS spoofers).
- EKF wheel-scale state; "no satellites underground" check for GNSS fixes.
- Full-stack ROS 2 + Gazebo Harmonic end-to-end harness.
- CI: smoke campaign with safety gates on every PR; nightly full campaign and Gazebo runs.

## 0.1.0 (2026-12-08)

- Planar EKF with stochastic cloning, chi-square gating and standstill gyro-bias update.
- Breadcrumb route, link-loss supervisor, any-sensor visual odometry.
- Procedural tunnel benchmark, ROS 2 Jazzy nodes, TREC-SAR integration patch.
