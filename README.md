# Ariadne: GNSS-free navigation and safe return for ground robots underground

Ariadne gives an unmanned ground vehicle a position it can trust where GNSS does
not reach or cannot be trusted: basements, tunnels, sewers, metro and collapsed
buildings. It fuses wheels, a gyro and learned visual odometry from any mix of
RGB, depth and thermal cameras, rejects spoofed position fixes, and remembers the
way in. When the radio link drops, it stops within a second, holds, and drives
back to the entry only if its own uncertainty is small enough to do so safely.

Named after Ariadne's thread: the line that leads you back out of the labyrinth.

**Scope: navigation and safe return only.** No target detection, tracking or
weapon guidance, and none will be accepted.

> Status (v0.3.0, December 2026): field trials on real UGVs in Sweden, Finland and
> Poland started on 12 December 2026. All results published here so far are from
> simulation (procedural tunnels and Gazebo Harmonic) with modelled sensor noise;
> field results will be added as they come in. See [`docs/HARDWARE.md`](docs/HARDWARE.md) for the kit
> and test protocol. Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## Why

- Europe's forces and emergency services are moving robots into GNSS-denied,
  jammed and spoofed environments (PESCO "Infantry Navigation without GNSS",
  iMUGS2, EUDIS, NATO DIANA resilient-PNT challenges).
- Drone visual navigation outdoors is a crowded field. Ground robots
  underground, on low-cost sensors, with an honest uncertainty and a safe
  link-loss behaviour, is not.
- Built on ideas from [PointNav-VO](https://github.com/Xiaoming-Zhao/PointNav-VO)
  (Zhao et al., ICCV 2021): frame-pair visual odometry, action priors and the
  geometric-invariance (mirror) loss, extended to any subset of camera
  modalities with a learned variance.

## What is in the box

| Part | Path |
|---|---|
| Planar EKF with stochastic cloning, chi-square gating, standstill gyro-bias update | `ariadne/fusion.py` |
| Any-sensor visual odometry (RGB / depth / thermal, mean + variance) | `ariadne/vo/` |
| Breadcrumb route with loop cutting | `ariadne/breadcrumbs.py` |
| Link-loss supervisor: stop ≤ 1 s, hold, bounded return or safe hold | `ariadne/linkloss.py` |
| Procedural tunnel renderer (lit, dark, smoke) and mission benchmark | `ariadne/render/`, `ariadne/bench/` |
| ROS 2 Jazzy nodes (`ariadne_odometry`, `ariadne_return`) and launch | `ros2/ariadne_ros/` |
| TREC-SAR integration patch | `integrations/trec-sar/` |
| Specification, requirements, failure modes | `docs/SPEC.md` |
| Integration guide (TREC-SAR worked example) | `docs/INTEGRATION.md` |
| Field kit (ANK-1) and test protocol | `docs/HARDWARE.md` |

## Quick start

```bash
pip install -e ".[vo,bench,dev]"
pytest -q tests                             # unit tests
python scripts/make_data.py                 # ~35k image pairs from procedural tunnels
ariadne-train --data data/train.npz --val data/val.npz --out runs/vo.pt --epochs 18
ariadne-bench --vo runs/vo.pt --seeds 6 --out results
```

ROS 2:

```bash
cd ros2 && colcon build && source install/setup.bash
ros2 launch ariadne_ros ariadne.launch.py vo_checkpoint:=$PWD/../runs/vo.pt return:=true
```

## Test campaign

4,000 simulated missions in 4,000 different tunnels across eight environments
(modelled on Fukushima, mine collapses, flooded metro, sewers, pipelines,
earthquake rubble and tunnel fires), plus five full-stack ROS 2 + Gazebo runs.
Full report: [`docs/TEST_CAMPAIGN.md`](docs/TEST_CAMPAIGN.md).

- Link loss: stops in 0.2–0.3 s in Gazebo (requirement: 1 s), holds, and refuses
  to drive back when its position std reaches the limit.
- Spoofed GNSS: 400/400 jumping spoofs rejected; 389/400 slow-walk spoofs rejected
  with the new "no satellites underground" check (13/400 without it).
- Drift: 3–5 % of distance in regular tunnels, up to 10–15 % in flooded, reactor
  and fire scenarios at 200 m.
- Autonomous return works for short missions (≥ 94 % home at 25 m in regular
  tunnels) and fails often beyond 50 m. Top gap: wheel spin while wedged against
  a wall is invisible to wheels + gyro.

## Benchmark results (simulation)

Four held-out procedural tunnels per condition; 100 m in, a spoofed GNSS fix 40 m off at
50 m, link lost, 10 s hold, then return. Full table: `results/summary.md`.


| Condition | Configuration | Position error after 100 m, median / 95th pct (m) | Drift, % of distance (median) | Returned under the safety rule (std ≤ 3 m) | Return error if forced back, median / 95th pct (m) | Wall contacts on forced return | Spoofed GNSS fix rejected |
|---|---|---|---|---|---|---|---|
| lit | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| lit | ariadne rgb only | 5.30 / 6.74 | 5.3 % | 0/4 | 6.23 / 14.66 | 4/4 | 4/4 |
| lit | ariadne rgb+depth+thermal | 16.32 / 20.34 | 16.3 % | 0/4 | 8.12 / 37.04 | 4/4 | 4/4 |
| dark | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| dark | ariadne rgb only | 3.97 / 4.76 | 4.0 % | 0/4 | 6.11 / 8.41 | 4/4 | 4/4 |
| dark | ariadne rgb+depth+thermal | 9.99 / 13.42 | 10.0 % | 0/4 | 3.14 / 21.73 | 4/4 | 4/4 |
| smoke | wheel+gyro | 3.99 / 5.25 | 4.0 % | 0/4 | 5.98 / 9.60 | 4/4 | 4/4 |
| smoke | ariadne rgb only | 7.99 / 10.55 | 8.0 % | 0/4 | 5.26 / 10.08 | 4/4 | 4/4 |
| smoke | ariadne rgb+depth+thermal | 11.97 / 16.02 | 12.0 % | 0/4 | 7.41 / 11.38 | 4/4 | 4/4 |

What this says, plainly:

- **The safety layer works.** Every spoofed fix was rejected. With position std
  above 3 m after 100 m, the link-loss rule refused to drive back in every run and
  held safe. Forcing the robot back anyway hit a wall in every run, so refusing was
  the right call.
- **Wheels + gyro (with standstill calibration) drift about 4 % of distance.**
- **The learned camera odometry does not help yet; it makes drift worse** (5–16 %).
  Two causes found: (1) feeding the wheel/gyro prior into the network and then
  fusing its output counts the gyro twice (fixed: the prior is now hidden from the
  network by default); (2) even image-only, its yaw error (~0.025 rad per step) is
  worse than the simulated gyro and correlated over time, while its variance is
  too small, so the filter trusts it. At 64×48 px the network did not learn forward
  motion from images at all.
- So the ROS node ships with camera odometry **off** by default
  (`vo_checkpoint: ""`). It is an experimental input until it beats the gyro on
  held-out data. Next steps are in `docs/SPEC.md` §7.

Held-out per-step accuracy of the VO (`scripts/eval_vo.py`, `runs/vo_test.jsonl`):
yaw RMSE 0.009–0.011 rad when the wheel/gyro prior is present (mostly the prior,
which is the double-counting problem) and 0.025–0.028 rad from images alone
(0.117 rad for RGB in the dark, i.e. blind, while depth and thermal still work).

## Limits

Read section 7 of `docs/SPEC.md` before relying on any number here. In short:
simulation only; depth alone cannot see forward motion in a straight corridor;
wheel slip is not yet tested; drift is unbounded without fixes, which is why the
robot holds instead of guessing when its uncertainty is too large.

## Export control

The open core is a civil navigation library. Take export-control advice before
publishing defence-specific integrations, weights trained on military data or
military trial results.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
