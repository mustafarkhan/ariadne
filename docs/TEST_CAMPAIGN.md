# Ariadne test campaign (v0.2, 2026-12-08)

Simulation only. No real robot has run Ariadne yet. Every number here comes from
procedural worlds and assumed sensor noise; it tells us whether the design holds
up and where it breaks, not how a fielded robot will do.

## What was tested

Two layers:

1. **Monte-Carlo campaign** (`ariadne/bench/campaign.py`): 4,000 missions, each in
   its own procedurally generated tunnel. The robot calibrates its gyro at the
   portal, has GNSS for the first 5 m, is driven in by an operator, loses the link,
   holds 10 s and is then sent back with a corridor-following local planner and
   physical wall contact. Eight environments × four mission lengths (25, 50, 100,
   200 m) × 50 tunnels, plus six fault types at 100 m × 8 environments × 50 tunnels.
2. **Full-stack ROS 2 + Gazebo Harmonic runs** (`sim/gazebo_e2e/`): the real
   `ariadne_odometry` and `ariadne_return` nodes, `ros_gz_bridge`, a diff-drive UGV
   with a noisy gyro and a 2 % wheel-radius error, in a tunnel built from the same
   generator. Five missions of 30 m. Nav2 binaries could not be downloaded in this
   environment, so a minimal NavigateToPose server (pure pursuit on Ariadne's own
   pose, no obstacle avoidance) stands in for it.

## Environments

Procedural stand-ins modelled on conditions robots met in real incidents. They are
not reconstructions of those sites.

| Environment | Modelled on | What it stresses |
|---|---|---|
| service_tunnel | Generic utility tunnel (baseline) | — |
| mine_collapse | Copiapó (Chile, 2010), Crandall Canyon (USA, 2007) | rough walls, dust, wheel-spin burst on rubble |
| sewer_pipe | Sewer and storm-drain inspection | 1.4–2 m pipe, wet floor slip |
| pipeline_culvert | Large pipelines and culverts | 1.3–1.6 m, smooth and featureless |
| flooded_metro | Zhengzhou Line 5 (2021), New York subway after Sandy (2012) | wide tunnel, water slip, long spin burst |
| reactor_building | Fukushima Daiichi (2011 onward) | narrow debris corridors, many turns, radiation modelled as 5× faster gyro drift; tethered robots were lost there on snagged cables, which is the link-loss case |
| earthquake_rubble | Collapsed buildings (Türkiye–Syria 2023, Amatrice 2016) | voids, very rough walls, heavy slip |
| road_tunnel_fire | Mont Blanc and Tauern tunnel fires (1999) | wide and long, heat modelled as 2× gyro drift |

Faults: wheel-spin burst (wheels over-report 50 % for 15 m), gyro failure at 30 m
(fall back to track-differential yaw), GNSS spoofer that jumps 40 m, GNSS spoofer
that captures and walks the fix away slowly (with and without the new sky gate),
and all of these combined.

## Results

Full tables: `results/campaign/summary.md`. Plots: `results/campaign/drift_and_return.png`,
`results/campaign/safety_rule.png`, `results/gazebo_e2e/tracks.png`.

### Localisation drift (no faults), median of 50 tunnels each

| Environment | 25 m | 50 m | 100 m | 200 m |
|---|---|---|---|---|
| service_tunnel | 3.2 % | 3.6 % | 4.0 % | 5.7 % |
| sewer_pipe | 3.3 % | 4.8 % | 5.0 % | 9.2 % |
| pipeline_culvert | 2.6 % | 4.1 % | 6.8 % | 10.4 % |
| mine_collapse | 3.3 % | 7.6 % | 4.2 % | 5.9 % |
| flooded_metro | 3.4 % | 11.5 % | 9.6 % | 8.9 % |
| reactor_building | 3.4 % | 5.2 % | 7.7 % | 9.5 % |
| earthquake_rubble | 15.1 % | 7.4 % | 4.5 % | 4.5 % |
| road_tunnel_fire | 3.6 % | 4.5 % | 8.4 % | 15.5 % |

(The high short-range numbers in rubble and flooded metro come from a wheel-spin
episode early in those missions: a fixed few metres of error divided by a short
distance.)

### Safety functions

The depth check refuses satellite fixes only beyond 10 m (`gnss_max_depth_m`). Nearer the portal a slow spoofer
can pass: in a Gazebo mission 4 of 125 fakes were accepted 8 to 10 m in and moved the position by about 0.3 m.

| Check | Result |
|---|---|
| Jumping GNSS spoofer rejected | 400 / 400 |
| Slow-walk spoofer rejected, with the new sky gate | 389 / 400 |
| Slow-walk spoofer rejected, without it (old behaviour) | 13 / 400 |
| Gazebo: stop after link loss (TREC-EOD R-07, ≤ 1 s) | 5 / 5, 0.2–0.3 s after it is noticed, so up to 0.8 s after the cut (`link_lost_after_s` is 0.5 s) |
| Gazebo: hold before acting | 5 / 5 |
| Gazebo: holds safe when position std reaches 3 m | 5 / 5 |

### Is the reported uncertainty honest?

No-fault runs, position NEES at link loss (2 dof; ideally 5 % above the 95 % bound):
service tunnel 2 %, sewer 1 %, pipeline 1 %, road tunnel 6 %, mine 14 %, flooded
metro 22 %, reactor building 29 %, rubble 41 %. Honest in regular tunnels,
overconfident where slip and gyro stress are worse than the filter is told.

### Autonomous return

| Environment | 25 m | 50 m | 100 m | 200 m |
|---|---|---|---|---|
| service_tunnel | 98 % | 80 % | 48 % | 10 % |
| sewer_pipe | 98 % | 76 % | 58 % | 24 % |
| pipeline_culvert | 94 % | 82 % | 56 % | 30 % |
| reactor_building | 60 % | 28 % | 2 % | 2 % |
| earthquake_rubble | 36 % | 24 % | 10 % | 2 % |

Gazebo: the estimate on the way in was 0.3–0.8 m off after 30 m in all five runs (re-scored on
2026-12-10: the recorder had added the 1 m spawn offset to the ground truth twice; the real-GNSS
fixes near the portal also carried that 1 m bias in those runs).
On the way back, the stand-in driver (no obstacle avoidance) pushed the robot into a
wall in four of five runs; the wheels kept turning, the estimate kept moving
(13–30 m of motion that never happened), and the robot stopped when its std
reached 3 m. One run ended 1.8 m from the entry.

## What we learned

1. **Fixed during the campaign:** the filter treated wheel scale error as white
   noise and was badly overconfident (NEES ~100). It now estimates wheel scale
   (NEES ~1 in regular tunnels).
2. **Fixed during the campaign:** a spoofer that walks the fix away slowly passed
   the chi-square gate in every run. New rule: no satellite fix is physically
   possible more than 10 m underground (`ariadne/plausibility.py`, also in the ROS
   node).
3. **Works:** link-loss stop, hold, and refusing to return when uncertain.
   Localisation is good for short missions in regular tunnels (3–5 % drift).
4. **Does not work yet:**
   - **Wheel spin while wedged against a wall is invisible to wheels + gyro.**
     The Gazebo runs show the estimate running away while the robot is stuck.
     This is the top item: a stall detector (motor current, bumper, or a range or
     depth scan that stops changing while the wheels turn). This is also where the
     cameras should earn their place: as a motion check before a motion source.
   - **Return beyond about 50 m** fails often, because drift grows and because the
     return planner is a stand-in. The real target is Nav2 with a local costmap
     from depth or LiDAR, plus a "teach and repeat" return that matches the scans
     recorded on the way in.
   - **The safety threshold on reported std does not separate good from bad
     returns well** (`results/campaign/safety_rule.png`): most failed returns come
     from the planner and wall contact, not only from position error.
   - **Rubble, reactor and flooded environments** are overconfident: the filter
     needs per-environment slip settings or online slip detection.

## Re-run after the logic review (2026-12-22)

Same 4,000 tunnels and seeds. Full tables: `results/campaign_2026-12-22/`. The tables above
are the original v0.2 run.

| | v0.2 | After the review |
|---|---|---|
| Median position error at link loss, no faults | 3.87 m | 3.84 m |
| Runs with NEES above the 95 % bound, no faults (ideal 5 %) | 14.5 % | 10.9 % |
| Same, slow-walk spoofer | 16.0 % | 8.0 % |
| Return allowed at std ≤ 2 m, got home | 373 | 293 |
| Return allowed at std ≤ 2 m, did not get home | 485 | 208 |
| Got home, all runs (return forced) | 1,266 | 1,308 |

GNSS fixes no longer change heading, gyro bias or wheel scale, so the filter stops claiming a
precision it does not have. The robot therefore holds more often: fewer bad returns, but also
80 fewer good ones at the 2 m limit. The campaign does not cover sensor silence, the stall
detector or the ROS nodes; `tests/test_logic.py` and the Gazebo runs do.

Gazebo, scanner on: service tunnel (seeds 7 and 11), mine and sewer at 30 m all drove home and
stopped within 1.1 m of the entry; seed 7 under GNSS spoofing too. The
reactor building at 25 m (seed 3) wedged against a wall after about 6 m in
both the old and the new code; the stall was detected and the robot was not sent back.

### Gazebo with the real Nav2 (2026-12-22)

Nav2 1.3 (NavFn planner, MPPI controller, collision monitor) in place of the stand-in driver, run natively on an
Apple M2 (`docs/MACOS.md`). No prior map: both costmaps come from the laser scan, map -> odom from Ariadne. One
run per scenario, return allowed up to a std of 3 m. Data: `results/gazebo_nav2/`.

| Scenario | Distance from entry at link loss | Position error at link loss | Ended from entry |
|---|---|---|---|
| service_tunnel, seed 7 | 17.2 m (30 m driven) | 0.24 m | 0.98 m |
| service_tunnel, seed 11 | 29.5 m | 0.54 m | 0.81 m |
| service_tunnel, seed 23 | 28.7 m | 0.61 m | 0.85 m |
| mine_collapse, seed 9 | 29.1 m | 0.66 m | 0.91 m |
| sewer_pipe, seed 5 | 30.4 m | 0.62 m | 0.63 m |
| reactor_building, seed 3 | 22.9 m | 3.12 m | held in place, std 3.38 m |

The reactor building (1.87 m wide) is a localisation problem, not a planning one. On the way in the robot slid
along a wall at less than half its wheel speed. The stall detector took that for standing still, so the estimate
stopped while the robot moved on. With the limit raised to 6 m, Nav2 drove the whole way out,
but passed the entry and stopped 3.06 m from it, because the position was 3.6 m off. `check_e2e.py` counts a run
that holds in place as a pass for "home within 3 m (if it returned)".

### Laser scan matching (2026-12-22)

`ariadne/scan_match.py` measures the motion between scans; `ariadne/odometry.py` checks it against wheels and gyro
before it may correct the pose. Same missions, same 3 m limit, one run each. Data: `results/gazebo_laser/`.

| Scenario | Error at link loss, wheels + gyro | With the laser | Std, wheels + gyro | With the laser | Ended from entry |
|---|---|---|---|---|---|
| service_tunnel, seed 7 | 0.24 m | 0.04 m | 1.02 m | 0.58 m | 0.92 m |
| service_tunnel, seed 11 | 0.54 m | 0.38 m | 1.56 m | 0.84 m | 1.01 m |
| service_tunnel, seed 23 | 0.61 m | 0.13 m | 1.53 m | 0.83 m | 0.98 m |
| mine_collapse, seed 9 | 0.66 m | 0.20 m | 1.55 m | 0.84 m | 0.97 m |
| sewer_pipe, seed 5 | 0.62 m | 0.60 m | 1.60 m | 1.60 m | 0.57 m |
| reactor_building, seed 3 | 3.12 m, held in place | 0.90 m | 3.38 m | 0.63 m | 0.88 m |
| reactor_building, seed 4 | 0.51 m | 0.08 m | 1.24 m | 0.64 m | 0.99 m |
| reactor_building, seed 5 | 0.10 m | 0.03 m | 0.62 m | 0.35 m | 0.94 m |

What the first version got wrong: it took a new keyframe every 0.25 m and believed the matches to a few
millimetres. Gazebo's scanner has errors that travel with the robot and look like "no motion", so distances came
out up to 20 % short where few walls face the direction of travel, and the reported std was too small (1.78 m error
at a std of 0.69 m). Keyframes are now 1 m apart, and the match covariance includes such errors. The settings were
chosen on a recording of service_tunnel 11 and then checked on three others (`scripts/replay_bag.py`).

`python -m ariadne.bench.scan_drive` makes the wheels lie on purpose, 6 tunnels per case (`results/scan_drive.md`).
In the bending environments (mine, reactor, rubble) an error of 6 to 9 m becomes 0.15 to 0.3 m.

**What it cannot do:** between straight, parallel walls a scan looks the same all along the tunnel. Sewer, pipeline,
metro and road tunnel gain little, and one service tunnel in six can fail too. The next section makes the robot
notice most of these cases. Measuring the distance there still needs surveyed markers or vision.

### Wheel slip in straight tunnels (2026-12-22)

`ariadne/slip.py` compares the accelerometer with the wheels. When the robot loses speed and the wheels do not,
the position std grows along the tunnel until grip returns or a scan confirms the wheels.

**Gazebo.** A 14 cm bar, too low for the laser, stops the robot 11 m into the sewer (seed 5) for 10 s while its
wheels turn. One run each on a quiet machine (`results/gazebo_slip/`, `E2E_BAR=12`):

| | Error at link loss | Std | Ended from entry |
|---|---|---|---|
| Without slip detection | 6.22 m | 1.64 m | 6.02 m, reported as home |
| With slip detection | 1.16 m | 2.56 m | 1.80 m |

The error itself shrinks because the larger std lets the scans at the next bend correct the distance.

The eight missions above were repeated with this version: all home, 0.40 to 1.02 m from the entry, error at link loss
0.08 to 0.67 m. The detector fired for a moment when the robot set off in all of them, which costs under 0.1 m of std;
once more in service_tunnel 11 while driving; and during the real sliding in the reactor building.

**Drive simulator** (`results/scan_drive.md`, 6 tunnels per case). In pipeline, sewer, metro and road tunnel the error
after sudden slip is still 4 to 7 m (median), but the std is now 4 to 16 m, above the default 3 m limit, so a robot
that loses the link holds. Runs with a std that was far too small: 47 of 48 before, 0 of 48 now.

**Not caught: grip that fades over several seconds.** The accelerometer cannot tell that from a slope. 23 of 24
straight-tunnel runs are still 7 to 9 m off with a std of about 1.9 m. `unverified_sigma_share: 0.15` covers it by
distrusting all distance that no scan or fix has confirmed. The price is that the robot also holds after a longer
healthy drive in a straight tunnel, so it is off by default. `unverified_m` in the health message shows the distance.

**IMU requirement.** At 50 Hz the simulated IMU missed the collision, which lasted a few milliseconds. Use 200 Hz or
more, or an IMU that filters before sampling, mounted in line with the base frame.

## How to run

```bash
pip install -e ".[bench]"
python -m ariadne.bench.campaign --seeds 50 --out results/campaign   # ~20 min on 4 cores
python scripts/check_campaign.py results/campaign/runs.csv

# Gazebo (inside osrf/ros:jazzy-desktop-full, after colcon build of ros2/ariadne_ros
# and nav2_msgs: apt ros-jazzy-nav2-msgs, or sim/gazebo_e2e/nav2_msgs_min offline)
bash sim/gazebo_e2e/run_e2e.sh /tmp/e2e/run1 7 service_tunnel 30 3.0
# add E2E_NAV2=1 for the real Nav2 (needs ros-jazzy-navigation2); on a Mac see docs/MACOS.md
python3 sim/gazebo_e2e/check_e2e.py /tmp/e2e/*
```

## Automated pipeline

`.github/workflows/campaign.yml`:

- **Every pull request and push:** smoke campaign (about 170 tunnels) and the
  safety gates in `scripts/check_campaign.py`: every jumping spoof rejected, ≥ 95 %
  of slow spoofs rejected, NEES honest in regular tunnels, short missions get home.
- **Nightly and on demand:** full campaign (1,600 tunnels) and the Gazebo runs.
  The Gazebo runs use the laser scanner, so stall detection is active. Before 2026-12-22
  they ran without it, and one tunnel failed now and then because the robot pushed against
  a wall unseen.

## Sources for the scenarios

- Zhengzhou subway flooding (2021): https://en.wikipedia.org/wiki/Zhengzhou_subway_flooding
- Fukushima, Quince robot stuck in Unit 2 (2011): https://jdarchive.org/api/item/1531741
- Fukushima robot breakdown during radiation survey: https://www.neimagazine.com/news/robot-breaks-down-during-radiation-survey/
- TEPCO robot deployment summary: https://www.nist.gov/document/session2presentation1arahatadeployment-robotics-stabilize-accident-fukushima-daiichi-nps
