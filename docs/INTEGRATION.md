# Integrating Ariadne

Ariadne runs as two ROS 2 nodes: `ariadne_odometry` (pose, covariance, `map→odom`)
and `ariadne_return` (link-loss supervisor). A robot stack needs wheel or track
odometry on `/odom`, a gyro on `/imu` and a `cmd_vel` interface. Topic names are in
`ros2/ariadne_ros/config/ariadne.yaml`.

| Robot stack | What to run | Notes |
|---|---|---|
| Mission planner already owns link loss | `ariadne_odometry` only | Point the planner's pose input at `/ariadne_odometry/pose_world` |
| Teleoperated UGV (operator console) | `ariadne_odometry` + `ariadne_return` | Console publishes a heartbeat on `/ocu/heartbeat`; `allow_return` maps to the operator's pre-mission choice. With it off, the robot only stops and holds |

The worked example below is TREC-SAR, a civil search and
rescue stack in Gazebo with Nav2. The patch is in `integrations/trec-sar/`.

## TREC-SAR: how to run it

```bash
# in trec-sar, with ariadne-localization.patch applied
colcon build --symlink-install
ros2 launch trecsar_bringup bringup.launch.py localization:=ariadne \
    vo_checkpoint:=/path/to/ariadne/runs/vo.pt
```

What `localization:=ariadne` does:

1. Turns on the RGB-D camera in the URDF (`depth:=true`) and bridges `/camera/depth_image`.
2. Starts `ariadne_odometry` with the world offset set to the spawn point, so its
   `~/pose_world` is in TREC-SAR's world frame. It publishes the `map→odom` TF in
   place of the ground-truth localiser.
3. Points the mission manager's `pose_topic` at `/ariadne_odometry/pose_world`.
4. Leaves `link_sim` and the simulated detector on the true pose: they model the
   world, not the robot's belief.
5. Does **not** start `ariadne_return`: TREC-SAR's mission manager already owns
   link-loss behaviour.

Default `localization:=ground_truth` keeps the old behaviour, so existing CI is
unaffected.

Failure modes to watch in the Gazebo run: TF conflict if the ground-truth
localiser is also running; VO trained on procedural tunnels meeting Gazebo
textures (expect a larger VO variance, so the EKF leans on wheels); NIS gate
rejecting everything after a large initial-pose error.
