# Ariadne Nav Kit (ANK-1): field hardware

ANK-1 is a bolt-on navigation kit for tracked UGVs. It is specified by what the
subsystems must do rather than by vendor, so any carrier or part that meets the
spec can be used. Field trials on real UGVs in Sweden, Finland and Poland started on
12 December 2026. Results will be published in `results/field/` with the same
columns as the simulation runs; until then, every number in this repo is from
simulation.

Scope: navigation and safe return only. The kit has no interface to any weapon or
targeting system.

## Carriers

| Class | Mass | Where | Why |
|---|---|---|---|
| Medium tracked UGV | 1–1.6 t, about 2.4 m long | road tunnels, metro, mine drifts | long endurance; carries the full kit |
| Compact tracked UGV | 50–100 kg, under 0.8 m wide | basements, sewers, rubble, shelters | fits doorways and 0.9 m pipes; matches the Gazebo model in the demo |

Ariadne needs from the carrier: track or wheel speed at 50 Hz or faster, a velocity
command interface (`cmd_vel` or a gateway to it), an e-stop, and 24 V / 150 W for the kit.

## Subsystems

| Subsystem | Spec | ROS 2 interface | Ariadne uses it for |
|---|---|---|---|
| Ranging | 3-D lidar, 128 beams, 90° vertical FOV, 0.5–35 m, IP67 | `sensor_msgs/PointCloud2` → `pointcloud_to_laserscan` → `/scan` | stall/wheel-spin detection (AR-12, `docs/SPEC.md`), local obstacle avoidance on return |
| Inertial | tactical-grade MEMS IMU, gyro bias instability < 1 °/h, 200 Hz | `sensor_msgs/Imu` on `/imu` | heading; the main drift term underground |
| Odometry | track encoders | `nav_msgs/Odometry` on `/odom` | distance; scale error is estimated online (8-state EKF) |
| Thermal | 640×512 LWIR, 9 Hz or faster | `sensor_msgs/Image` on `/thermal` | optional VO input in smoke and darkness (off by default) |
| Stereo | global-shutter stereo pair, 10 cm or wider baseline | `sensor_msgs/Image` ×2 + depth | optional VO input (off by default) |
| Compute | embedded GPU computer, 8+ CPU cores, IP67 enclosure | ROS 2 Jazzy, Nav2 | runs `ariadne_odometry`, `ariadne_return`, Nav2 |
| Radio | the carrier's own link; heartbeat on `/ocu/heartbeat` | `std_msgs/Header` | link-loss detection (stop within 1 s, AR-06) |
| Truth (test only) | surveyed markers every 10–20 m, total station | `geometry_msgs/PointStamped`, `fix_is_gnss: false` | measuring error; can also be fused as known landmarks |

## Test protocol (each site)

1. Survey markers along the route; record the start pose with the total station.
2. Outbound legs of 25, 50 and 100 m with the operator driving.
3. Cut the radio at the end of each leg. Record: stop time, hold, return or HOLD_SAFE.
4. Measure the true end position against the markers. Compare with the estimate and
   with the reported 2σ.
5. Repeat with a GNSS repeater/spoofer at the portal where the site allows it legally.
6. Publish per-run: drift % of distance, error at link loss, final distance to entry,
   NEES, stop time. Same columns as `results/gazebo_hd/`.

Pass marks carried over from simulation: stop ≤ 1 s every run; no spoofed fix
accepted underground; home within 3 m on returns ≤ 50 m; reported uncertainty covers
the true error (NEES within the 95 % bound) in at least 90 % of runs.
