#!/usr/bin/env bash
# Full-stack end-to-end run: Gazebo Harmonic (headless) + ros_gz_bridge + ariadne_odometry +
# ariadne_return + test nodes. Run inside a ROS 2 Jazzy image with Gazebo (osrf/ros:jazzy-desktop-full)
# after building ros2/ariadne_ros and a nav2_msgs package.
#   run_e2e.sh <out_dir> <seed> <env> <outbound_m> [max_std_m]
# The laser scanner is on by default: stall detection and the stand-in driver need it. E2E_LIDAR= turns it off.
set -u
OUT=$1; SEED=$2; ENV=$3; OUTBOUND=$4; MAXSTD=${5:-3.0}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
export ROS_DOMAIN_ID=$(( (SEED % 200) + 10 ))
export GZ_PARTITION="e2e_${SEED}_$$"
pkill -f "ariadne_ros/lib/ariadne_ros" 2>/dev/null; pkill -f parameter_bridge 2>/dev/null; pkill -f e2e_nodes 2>/dev/null
pkill -f "gz sim" 2>/dev/null
sleep 1
export PYTHONPATH=$REPO:${PYTHONPATH:-}
VIDEO_ARGS=""; GZ_ARGS=""; CAM_BRIDGE=""
if [ -n "${E2E_FRAMES:-}" ]; then
  VIDEO_ARGS="--video"; GZ_ARGS="--headless-rendering"; export LIBGL_ALWAYS_SOFTWARE=1
  CAM_BRIDGE="/cam_onboard@sensor_msgs/msg/Image[gz.msgs.Image /cam_chase@sensor_msgs/msg/Image[gz.msgs.Image"
  if [ -n "${E2E_HD:-}" ]; then
    VIDEO_ARGS="$VIDEO_ARGS --hd --cam-hz $(python3 -c "print(round(1.0/${E2E_FRAME_DT:-0.4}, 2))")"
    CAM_BRIDGE="$CAM_BRIDGE /cam_hero@sensor_msgs/msg/Image[gz.msgs.Image"
  fi
fi
SCAN_TOPIC='""'
if [ -n "${E2E_LIDAR-1}" ]; then
  VIDEO_ARGS="$VIDEO_ARGS --lidar"; GZ_ARGS="--headless-rendering"; export LIBGL_ALWAYS_SOFTWARE=1
  CAM_BRIDGE="$CAM_BRIDGE /scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"; SCAN_TOPIC=/scan
fi
FIX_TOPIC='""'; [ -n "${E2E_SPOOF:-}" ] && FIX_TOPIC=/ariadne/fix
python3 "$HERE/make_world.py" --seed "$SEED" --env "$ENV" --length $(python3 -c "print($OUTBOUND*1.5+20)") --out "$OUT" $VIDEO_ARGS
gz sim -s -r $GZ_ARGS "$OUT/world.sdf" > "$OUT/gz.log" 2>&1 &
GZ=$!
sleep 5
ros2 run ros_gz_bridge parameter_bridge \
  /cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
  /odom@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /truth@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /imu@sensor_msgs/msg/Imu[gz.msgs.IMU \
  /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock $CAM_BRIDGE > "$OUT/bridge.log" 2>&1 &
BR=$!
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
    vo_checkpoint: ""
    publish_tf: false
    world_offset_x: 1.0
YAML
ros2 run ariadne_ros odometry --ros-args -r __node:=ariadne_odometry --params-file "$OUT/params.yaml" > "$OUT/odometry.log" 2>&1 &
OD=$!
ros2 run ariadne_ros link_return --ros-args -r __node:=ariadne_return -p use_sim_time:=true \
  -p hold_s:=10.0 -p max_position_std_m:=$MAXSTD -p allow_return:=true > "$OUT/return.log" 2>&1 &
RT=$!
WALL=${E2E_TIMEOUT:-600}
timeout $((WALL + 300)) python3 "$HERE/e2e_nodes.py" "$OUT" "$OUTBOUND" $WALL > "$OUT/e2e.log" 2>&1
cleanup() {
  pkill -f "ariadne_ros/lib/ariadne_ros" 2>/dev/null; pkill -f parameter_bridge 2>/dev/null
  pkill -f e2e_nodes 2>/dev/null; pkill -f "gz sim" 2>/dev/null; sleep 2
}
cleanup
cat "$OUT/result.json" 2>/dev/null || { echo "no result"; tail -20 "$OUT/e2e.log"; }
