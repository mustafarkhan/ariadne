# Where Ariadne fits in the existing projects

Ariadne is the navigation layer the TREC family was missing. Each project below
was checked for where a GNSS-free position and a safe link-loss return would
replace a shortcut or fill a gap.

| Project | Fit | What changes | Status |
|---|---|---|---|
| **TREC-SAR** (civil search and rescue, Gazebo + Nav2) | Strong | Replaces the ground-truth localiser with Ariadne; adds an RGB-D camera; mission manager reads Ariadne's pose | Branch `feature/ariadne-gnss-free-localization`, patch in `integrations/trec-sar/`. TREC-SAR's own tests: 89 passed, 4 skipped |
| **TREC-EOD** (defence variant, brief stage) | Strong | Ariadne covers the brief's link-loss rule R-07 (stop within 1 s, hold, never continue blind) and the GNSS-free position need; `ariadne_return` is the R-07 node | Repo has README only; Ariadne goes in when the stack is scaffolded |
| **eod-ugv-teleoperation** (React console + FastAPI robot brain) | Medium | Its command watchdog already stops on lost commands. Ariadne adds the position, the std readout and an operator "return to entry" button; the console can show the breadcrumb route | Not started (needs a ROS 2 bridge or a small WebSocket adapter) |
| **KAUHA** (wheel loader autonomy) | Weak | Open-pit work has GNSS; Ariadne's EKF could act as the dead-reckoning fallback for the safety position (SR-07) in a tunnel or under a roof | Not planned; mentioned for completeness |
| **Kestrel**, **edge-situational-awareness** (airborne) | None | Different domain (air, outdoors); Ariadne is ground and underground | — |

## TREC-SAR: how to run it

```bash
# in trec-sar, on the integration branch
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

## TREC-EOD: proposed layout

```
trec-eod/
  ros2_ws/src/
    trec_eod_bringup/      # includes ariadne.launch.py with return:=true
    ariadne_ros/           # vendored or as a dependency
```

Mission setting `allow_return` maps to the operator's pre-mission choice. With it
off, Ariadne gives exactly the R-07 behaviour.
