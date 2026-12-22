# Gazebo and Nav2 on an Apple Silicon Mac

Runs natively, without Docker or Homebrew. Checked on an M2 with 8 GB of memory and macOS 27.2.1 (2026-12-22).
ROS 2 Jazzy, Nav2 1.3 and Gazebo Harmonic come from [RoboStack](https://robostack.github.io/) through
[pixi](https://pixi.sh); about 4 GB on disk. Do not put the folder on an iCloud-synced Desktop.

```bash
# from a clone of this repository, with pixi installed
cd sim/gazebo_e2e/macos && pixi install && pixi shell
cd ../../.. && colcon --log-base /tmp/ariadne_log build --base-paths ros2 --build-base /tmp/ariadne_build --install-base /tmp/ariadne_ws
source /tmp/ariadne_ws/setup.zsh      # setup.bash in bash

export GZ_IP=127.0.0.1 GZ_RELAY=127.0.0.1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
E2E_NAV2=1 bash sim/gazebo_e2e/run_e2e.sh /tmp/e2e/run1 7 service_tunnel 30
```

`E2E_NAV2=1` starts the Nav2 servers in `nav2.launch.py`; without it the stand-in driver is used. nav2_msgs
is part of the environment, so `nav2_msgs_min` is not needed.

`E2E_SCAN_MATCHING=false` switches the laser correction off, to compare. To test a change on the same sensor data,
record `/odom /imu /scan /truth` with `ros2 bag record` and use `scripts/replay_bag.py`.

## Known messages

- `Exception sending a multicast message: No route to host`: the Mac refused multicast, so Gazebo's programs
  cannot find each other and topics look empty. The three variables above make them talk over loopback.
- `Unable to load Ogre Plugin [.../OGRE-Next]. Rendering will not be possible`: harmless here. The laser
  scanner, which needs rendering, returned correct distances.
- `Control loop missed its desired rate of 20 Hz`: appears on this Mac at 12 to 28 Hz. Run one mission at a time.
