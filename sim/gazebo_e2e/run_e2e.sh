#!/usr/bin/env bash
# Full-stack end-to-end run: Gazebo Harmonic (headless) + ros_gz_bridge + ariadne_odometry +
# ariadne_return + test nodes. Run inside a ROS 2 Jazzy image with Gazebo (osrf/ros:jazzy-desktop-full)
# after building ros2/ariadne_ros and a nav2_msgs package.
#   run_e2e.sh <out_dir> <seed> <env> <outbound_m> [max_std_m]
# E2E_NAV2=1 drives home with the real Nav2 stack (nav2.launch.py) instead of the stand-in driver.
# E2E_SCAN_MATCHING=false uses the scanner for stall detection only.
# E2E_BAR=12 blocks the robot 12 m in with a low bar the laser cannot see, for E2E_BAR_S=10 s: its wheels
# spin in place. In a straight tunnel (sewer_pipe) only the accelerometer can notice.
# E2E_SLIP_DETECTION=false turns that check off.
# On a Mac: a RoboStack ros-jazzy environment, see docs/MACOS.md.
# The laser scanner is on by default: stall detection and the stand-in driver need it. E2E_LIDAR= turns it off.
set -u
OUT=$1; SEED=$2; ENV=$3; OUTBOUND=$4; MAXSTD=${5:-3.0}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
export ROS_DOMAIN_ID=$(( (SEED % 200) + 10 ))
export GZ_PARTITION="e2e_${SEED}_$$"
PIDS=""
tree() { echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }
cleanup() {  # only what this run started; list the children first, they lose their parent when it dies
  all=""; for p in $PIDS; do all="$all $(tree "$p")"; done
  kill $all 2>/dev/null; sleep 3; kill -9 $all 2>/dev/null
}
trap cleanup EXIT
HEADLESS="--headless-rendering"
[ "$(uname)" = Darwin ] && HEADLESS=""  # EGL is Linux only; macOS renders with Metal
export PYTHONPATH=$REPO:${PYTHONPATH:-}
VIDEO_ARGS=""; GZ_ARGS=""; CAM_BRIDGE=""
if [ -n "${E2E_FRAMES:-}" ]; then
  VIDEO_ARGS="--video"; GZ_ARGS="$HEADLESS"; export LIBGL_ALWAYS_SOFTWARE=1
  CAM_BRIDGE="/cam_onboard@sensor_msgs/msg/Image[gz.msgs.Image /cam_chase@sensor_msgs/msg/Image[gz.msgs.Image"
  if [ -n "${E2E_HD:-}" ]; then
    VIDEO_ARGS="$VIDEO_ARGS --hd --cam-hz $(python3 -c "print(round(1.0/${E2E_FRAME_DT:-0.4}, 2))")"
    CAM_BRIDGE="$CAM_BRIDGE /cam_hero@sensor_msgs/msg/Image[gz.msgs.Image"
    [ -n "${E2E_SHOWCASE:-}" ] && VIDEO_ARGS="$VIDEO_ARGS --showcase"
  fi
  [ -n "${E2E_GZ_CAMS:-}" ] && CAM_BRIDGE=""  # E2E_NODES reads the cameras from Gazebo itself
fi
SCAN_TOPIC='""'
if [ -n "${E2E_LIDAR-1}" ]; then
  VIDEO_ARGS="$VIDEO_ARGS --lidar"; GZ_ARGS="$HEADLESS"; export LIBGL_ALWAYS_SOFTWARE=1
  CAM_BRIDGE="$CAM_BRIDGE /scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"; SCAN_TOPIC=/scan
fi
FIX_TOPIC='""'; [ -n "${E2E_SPOOF:-}" ] && FIX_TOPIC=/ariadne/fix
python3 "$HERE/make_world.py" --seed "$SEED" --env "$ENV" --length $(python3 -c "print($OUTBOUND*1.5+20)") --out "$OUT" --bar "${E2E_BAR:-0}" $VIDEO_ARGS
PUBLISH_TF=false; NAV_BRIDGE=""
if [ -n "${E2E_NAV2:-}" ]; then
  PUBLISH_TF=true  # Ariadne supplies map -> odom, the wheel odometry odom -> base_footprint
  NAV_BRIDGE="/model/ugv/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /model/ugv/tf:=/tf"
fi
gz sim -s -r $GZ_ARGS "$OUT/world.sdf" > "$OUT/gz.log" 2>&1 &
PIDS="$PIDS $!"
sleep 5
ros2 run ros_gz_bridge parameter_bridge \
  /cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
  /odom@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /truth@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /imu@sensor_msgs/msg/Imu[gz.msgs.IMU \
  /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock $CAM_BRIDGE $NAV_BRIDGE > "$OUT/bridge.log" 2>&1 &
PIDS="$PIDS $!"
cat > "$OUT/params.yaml" <<YAML
ariadne_odometry:
  ros__parameters:
    use_sim_time: true
    wheel_odom_topic: /odom
    imu_topic: /imu
    rgb_topic: ""
    depth_topic: ""
    thermal_topic: ""
    fix_topic: $FIX_TOPIC
    scan_topic: $SCAN_TOPIC
    scan_matching: ${E2E_SCAN_MATCHING:-true}
    slip_detection: ${E2E_SLIP_DETECTION:-true}
    vo_checkpoint: ""
    publish_tf: $PUBLISH_TF
    world_offset_x: 1.0
YAML
ros2 run ariadne_ros odometry --ros-args -r __node:=ariadne_odometry --params-file "$OUT/params.yaml" > "$OUT/odometry.log" 2>&1 &
PIDS="$PIDS $!"
ros2 run ariadne_ros link_return --ros-args -r __node:=ariadne_return -p use_sim_time:=true \
  -p hold_s:=10.0 -p max_position_std_m:=$MAXSTD -p allow_return:=true > "$OUT/return.log" 2>&1 &
PIDS="$PIDS $!"
# the lidar sits 0.12 m ahead of and 0.49 m above base_link; the frame name is ros_gz_bridge's
ros2 run tf2_ros static_transform_publisher --x 0.12 --z 0.59 --frame-id base_footprint \
  --child-frame-id ugv/base_link/lidar > "$OUT/laser_tf.log" 2>&1 &
PIDS="$PIDS $!"
if [ -n "${E2E_NAV2:-}" ]; then
  ros2 launch "$HERE/nav2.launch.py" > "$OUT/nav2.log" 2>&1 &
  PIDS="$PIDS $!"
fi
WALL=${E2E_TIMEOUT:-600}
timeout $((WALL + 300)) python3 "${E2E_NODES:-$HERE/e2e_nodes.py}" "$OUT" "$OUTBOUND" $WALL > "$OUT/e2e.log" 2>&1
cat "$OUT/result.json" 2>/dev/null || { echo "no result"; tail -20 "$OUT/e2e.log"; }
