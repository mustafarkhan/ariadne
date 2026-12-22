# Ariadne specification (v0.1)

Ariadne gives an unmanned ground vehicle (UGV) a position it can trust where GNSS
is absent, jammed or spoofed: basements, tunnels, sewers, metro, underground car
parks and collapsed buildings. When the radio link drops, it stops the robot,
holds, and (only if its own uncertainty allows) drives it back to the entry along
the route it came in.

**Scope.** Navigation, localisation and safe return. Ariadne does not detect,
classify, track or engage targets, and offers no interface for weapon guidance.
Contributions that add such functions will not be accepted.

## 1. Problem and users

| Who | Need | Today |
|---|---|---|
| EOD and CBRN teams (TREC-EOD) | Robot keeps a known position in a cellar or culvert, and comes back when the link fails | Operator drives by camera; on link loss the robot stops and is often recovered by hand |
| Search and rescue (TREC-SAR) | Map and report victim positions in collapsed structures without GNSS | Ground truth in simulation; LiDAR SLAM on expensive platforms |
| Infantry/engineer UGVs (iMUGS2 class) | GNSS-free position in subterranean terrain, standard vehicle interfaces | Tactical-grade IMUs (costly, export-controlled) or nothing |

Programme fit: PESCO "Infantry Navigation without GNSS", EDF ground-robotics calls,
EUDIS hackathons, NATO DIANA (resilient PNT). These are routes to users, not claims
of endorsement.

## 2. Requirements

Verification methods: **T** test (automated), **S** simulation benchmark,
**F** field trial, **I** inspection.

| ID | Requirement | Method | Where | Status |
|---|---|---|---|---|
| AR-01 | Publish a 6-DoF `nav_msgs/Odometry` (planar state) with a covariance that reflects the real error, at ≥ 20 Hz | T, S | `odometry_node.py`, `fusion.py` | Built; covariance consistency measured in S |
| AR-02 | Fuse wheel odometry, gyro and learned visual odometry from any subset of RGB, depth and thermal; keep running if a camera fails or is blinded | T, S | `vo/model.py` (masked fusion, modality dropout) | Built; S shows VO adds drift in v0.1, so off by default |
| AR-03 | Estimate gyro bias at standstill (zero-velocity update), also with a noisy gyro or a bias up to 0.03 rad/s | T | `odometry.py`, `PlanarEKF.hold_still` | Built, tested |
| AR-04 | Accept absolute fixes (surveyed marker, last good GNSS) only if they pass a chi-square gate at the 99 % level; reject spoofed fixes | T, S | `PlanarEKF.update_position` | Built; S: spoofed fix 40 m off |
| AR-05 | Record a breadcrumb route (1 m spacing) and shorten it when the path loops back on itself | T | `breadcrumbs.py` | Built, tested |
| AR-06 | On link loss (no heartbeat for 0.5 s or margin < 3 dB), command zero velocity and reach standstill within 1 s | T | `linkloss.py` | Built, tested. Maps to TREC-EOD R-07 |
| AR-07 | Hold for a configured time (default 30 s); if the link returns, give control back | T | `linkloss.py` | Built, tested |
| AR-08 | Drive back along the breadcrumbs only if return is allowed by the mission **and** position std ≤ a threshold (default 2 m); otherwise stay in a safe hold. Never continue the last command blind | T, S | `linkloss.py`, `return_node.py` | Built; S measures both outcomes |
| AR-09 | Report health: sensors alive, VO rate, modalities in use, gate rejections, position std | I | `~/health` | Built |
| AR-14 | A sensor, node or navigation server that goes quiet must not leave a confident pose or a moving robot behind: fall back or grow the std, and never return on it | T | `odometry.py`, `returning.py`, `return_node.py` | Built, tested |
| AR-10 | Expose the pose on an NGVA data-model gateway (STANAG 4754) | I | not started | WP5 |
| AR-11 | Run on an embedded GPU (Jetson Orin class) at ≥ 5 Hz VO with ≤ 15 W extra | F | not measured | WP4 |

The R-07 mapping uses the TREC-EOD brief's link-loss rule (stop within 1 s, hold,
never continue blind). The bounded return in AR-08 goes beyond R-07 and is off
unless the mission enables it.

## 3. Architecture

```
 wheels ─┐                         ┌─ ~/odometry  (nav_msgs/Odometry + cov)
 IMU ────┼─► PlanarEKF ────────────┼─ ~/pose_world, ~/position_std, map→odom TF
 RGB  ─┐ │   (8 states, stochastic │
 depth ┼─┴► AnySensorVO ───────────┘
 thermal┘   (mean + variance)
 fix ──────► chi-square gate
                                      ┌─ Nav2 NavigateToPose (breadcrumbs back)
 heartbeat / link margin ─► LinkLossSupervisor ─┤
                                      └─ /cmd_vel stop, ~/mode
```

- **AnySensorVO** (`ariadne/vo/`): frame-pair CNN in the spirit of PointNav-VO
  (Zhao et al., ICCV 2021). Per-modality stems, masked-mean fusion, so any subset
  of cameras works. A wheel/gyro prior goes into the head. It predicts the motion
  (dx, dy, dyaw) and a log-variance per axis, trained with Gaussian NLL plus
  PointNav-VO's mirror-consistency loss.
- **PlanarEKF** (`ariadne/fusion.py`): state [x, y, yaw, gyro bias] plus a cloned
  pose, so the relative VO measurement is applied correctly (stochastic cloning).
  Joseph-form update; NIS gate on every measurement.
- **LinkLossSupervisor** (`ariadne/linkloss.py`): NOMINAL → STOPPING → HOLDING →
  RETURNING or HOLD_SAFE. Pure Python, no ROS, so it is unit-testable.

## 4. Interfaces (ROS 2 Jazzy)

| Topic / action | Type | Dir | Notes |
|---|---|---|---|
| `/odom` | nav_msgs/Odometry | in | wheel odometry, also at standstill; turn rate used if the gyro goes quiet |
| `/imu` | sensor_msgs/Imu | in | gyro z; accelerometer x and gyro y for slip detection, at 200 Hz or more and aligned with the base |
| `/camera/image`, `/camera/depth_image`, `/thermal/image` | sensor_msgs/Image | in | any subset; thermal as 16-bit Kelvin |
| `/ariadne/fix` | geometry_msgs/PointStamped | in | gated; `fix_is_gnss: false` for surveyed markers |
| `/scan` | sensor_msgs/LaserScan | in | wheel-spin and stall detection; scan matching, which needs TF `base_footprint` -> scanner |
| `/ocu/heartbeat`, `/link/margin_db` | std_msgs/Header, Float32 | in | link state |
| `~/odometry`, `~/pose_world` | nav_msgs/Odometry, PoseStamped | out | REP-105 frames |
| `~/position_std`, `~/mode`, `~/health` | Float32, String, String (JSON) | out | |
| `navigate_to_pose` | nav2_msgs/action | client | return legs |

## 5. Work packages

| WP | Content | Exit criterion | Status |
|---|---|---|---|
| WP1 | Core: EKF, breadcrumbs, link-loss, VO model, training, procedural tunnel benchmark | Unit tests green; benchmark table published | Done (v0.1) |
| WP2 | ROS 2 nodes; TREC-SAR integration in Gazebo | colcon build green; TREC-SAR mission with `localization:=ariadne` | Code done; Gazebo run pending |
| WP3 | Photoreal data: Habitat-Sim pairs at UGV height (`ariadne/habitat/gen_pairs.py`), real recordings | VO trained on mixed data; held-out scene results | Generator written, untested |
| WP4 | Real robot: basement and tunnel trials, Jetson timing | ISO/IEC 18305-style report from ≥ 10 runs | Not started |
| WP5 | NGVA gateway, TREC-EOD integration, documentation for evaluators | Demo to an end user | Not started |

## 6. Verification

- `pytest` (23 tests): geometry, EKF consistency and gating, standstill bias,
  breadcrumbs and loop cutting, link-loss timing (stop deadline), VO shapes,
  mirror equivariance, modality masking, ROS image helpers.
- `ariadne-bench`: procedural tunnels never seen in training. 100 m in with the
  operator driving, spoofed GNSS fix at 50 m, link lost, hold, return. Lit, dark
  and smoke. Reports median and 95th-percentile error, drift as % of distance,
  how often the safety rule allowed a return, return error when forced back, wall
  contacts, spoof rejection. See `results/summary.md`.
- CI: pytest + bench smoke + `colcon build` in `ros:jazzy`.

## 7. Known limits and failure modes

**Link state (AR-06).** Once a console heartbeat has been seen it must keep coming; a good
radio margin does not replace it. A margin below the limit counts as link loss even while
heartbeats arrive. Without any heartbeat, the margin alone decides.

**Satellite depth check.** Depth is the larger of the fused estimate and a separate wheel +
gyro position that no satellite fix can move. After a long mission its drift can keep GNSS
refused at the portal; a surveyed marker there corrects it.

**v0.1 benchmark finding (simulation):** the learned VO does not yet improve on
wheels + a calibrated gyro and makes drift worse when fused (see README, Results).
The ROS default is therefore VO off. To make VO earn its place:

1. Keep the VO independent of the propagation sensors (done: prior hidden by default).
2. Calibrate its variance on held-out data (NIS ≈ 1) and inflate for time-correlated
   error, or fuse it only through a consistency check against the gyro.
3. Higher resolution (≥ 160×120) and textured scenes (Habitat, WP3) so forward
   translation is observable; add wheel-slip and gyro-fault scenarios, which is
   where vision should pay off.
4. Use VO as a fault monitor first (detect slip and gyro failure), fusion second.

**v0.2 test campaign findings** (`docs/TEST_CAMPAIGN.md`): wheel scale is now a
filter state and a sky gate rejects GNSS deep underground (both fixed). Open:

- **AR-12 (new): detect wheel spin and stall** (motor current, bumper, or a range
  or depth scan that stops changing while the wheels turn) and stop trusting wheel
  distance while it lasts. In Gazebo the estimate ran 13–30 m away while the robot
  was wedged against a wall.
- **AR-14: measure motion from the laser scans** and correct the pose when the wheels
  are wrong, after a check against gyro and wheels. Done (`ariadne/scan_match.py`).
- **AR-15: notice wheel slip where the scans show no forward motion**, from the accelerometer
  (`ariadne/slip.py`). Done for sudden slip: the std grows and the robot holds. Open: grip that
  fades over several seconds, and measuring the distance in a straight tunnel.
- **AR-13 (new): return with Nav2 and a local costmap**, ideally teach-and-repeat
  on the scans recorded on the way in. The campaign's stand-in planner gets home
  in ≥ 94 % of 25 m missions but fails often beyond 50 m.

- **Simulation only so far.** The tunnels are procedural ray-cast worlds at
  64×48 px with assumed noise. Numbers say whether the design works, not how a
  real robot will perform.
- **Depth alone cannot see forward motion in a straight corridor** (aperture
  problem: correlation between depth change and dx ≈ 0.15 in our data). Forward
  translation comes from wheels and visual texture; in a featureless, smoky,
  straight tunnel with slipping wheels, drift grows.
- **Wheel slip** on rubble, mud or stairs violates the wheel model. The VO
  variance should rise, but this is not yet tested on real data.
- **Long-term drift is unbounded** without absolute fixes. The safety rule exists
  because of this: if std exceeds the threshold, the robot holds rather than
  guessing its way back.
- **Spoof gate** rejects fixes that disagree with the estimate, and the depth check rejects
  all satellite fixes more than 10 m in. Within the first 10 m a slow spoofer can still
  shift the estimate by 2–3 m, but not the heading, gyro bias or wheel scale.
- **Planar state.** Ramps and stairs are not modelled; multi-level buildings need
  a 3-D extension.

## 8. Export control and release

The open core (this repository) is a civil navigation library under Apache-2.0.
Before publishing defence-specific integrations, trained weights from military
data, or performance data from military trials, get export-control advice
(EU Dual-Use Regulation 2021/821 and national rules). Keep personal notes and
customer data out of the repository.
