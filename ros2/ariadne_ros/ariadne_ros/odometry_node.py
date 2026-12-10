"""Ariadne odometry node: wheels + gyro prediction, learned-VO updates, gated absolute fixes.

Subscribes
  wheel_odom_topic  nav_msgs/Odometry       wheel odometry (only twist.linear.x is used)
  imu_topic         sensor_msgs/Imu         angular_velocity.z
  rgb_topic         sensor_msgs/Image       optional ("" disables)
  depth_topic       sensor_msgs/Image       optional, 32FC1 metres or 16UC1 mm
  thermal_topic     sensor_msgs/Image       optional, L16 Kelvin/resolution or mono8
  fix_topic         geometry_msgs/PointStamped  optional absolute x, y in the map frame
                    (surveyed marker, GNSS already projected); chi-square gated
Publishes
  ~/odometry        nav_msgs/Odometry       map-frame pose + 6x6 covariance (REP-105)
  ~/pose_world      geometry_msgs/PoseStamped  same pose shifted by (world_offset_x, _y), for
                    stacks that work in a world frame (TREC-SAR's mission manager)
  ~/position_std    std_msgs/Float32        1-sigma position radius, metres
  ~/health          std_msgs/String         JSON: modalities seen, VO rate, rejected fixes
  TF map -> odom    if publish_tf (replaces SLAM / ground-truth localisation)

Standstill (|v| and |w| below thresholds for standstill_s) triggers a gyro-bias update.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import TransformBroadcaster

from ariadne.fusion import FusionConfig, PlanarEKF
from ariadne.plausibility import SkyGate
from ariadne.stall import StallDetector

from .image_utils import image_to_array, to_vo_input


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class AriadneOdometry(Node):
    def __init__(self):
        super().__init__("ariadne_odometry")
        p = self.declare_parameter
        p("wheel_odom_topic", "/odom")
        p("imu_topic", "/imu")
        p("rgb_topic", "/camera/image")
        p("depth_topic", "")
        p("thermal_topic", "/thermal/image")
        p("fix_topic", "/ariadne/fix")
        p("vo_checkpoint", "")
        p("vo_rate_hz", 5.0)
        p("vo_cov_scale", 1.0)
        p("map_frame", "map")
        p("odom_frame", "odom")
        p("base_frame", "base_footprint")
        p("publish_tf", True)
        p("world_offset_x", 0.0)
        p("world_offset_y", 0.0)
        p("fix_sigma", 0.5)
        p("fix_is_gnss", True)  # false for surveyed markers, which are valid at any depth
        p("gnss_max_depth_m", 10.0)  # satellite fixes deeper than this are physically impossible
        p("standstill_speed", 0.01)
        p("standstill_rate", 0.01)
        p("thermal_min_k", 253.0)
        p("thermal_max_k", 333.0)
        p("scan_topic", "")  # optional 2-D range scan: enables wheel-spin / stall detection
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.ekf = PlanarEKF(FusionConfig())
        self.vo = None
        ck = g("vo_checkpoint")
        if ck:
            from ariadne.vo.infer import VOEstimator

            self.vo = VOEstimator(ck, cov_scale=g("vo_cov_scale"))
            self.get_logger().info(f"VO model loaded from {ck}")
        else:
            self.get_logger().warn("no vo_checkpoint: running wheels + gyro only")

        self.frames: dict[str, np.ndarray] = {}
        self.prev_frames: dict[str, np.ndarray] | None = None
        self.vo_acc = np.zeros(2)  # (gyro dyaw, wheel dist) since the last VO frame
        self.last_imu_t = None
        self.wheel_v = 0.0
        self.odom_pose = None  # latest wheel-odom pose (for the map->odom transform)
        self.still_since = None
        self.rejected = 0
        self.sky = SkyGate(self.get_parameter("gnss_max_depth_m").value)
        self.sky.set_entry(self.ekf.pose[:2])  # where the node starts = the portal
        self.vo_count = 0
        self.t0 = time.monotonic()
        self.thermal_range = (g("thermal_min_k"), g("thermal_max_k"))

        self.create_subscription(Odometry, g("wheel_odom_topic"), self.on_wheel, 20)
        self.create_subscription(Imu, g("imu_topic"), self.on_imu, qos_profile_sensor_data)
        self.stall = StallDetector()
        self.stall_dist = 0.0  # wheel distance claimed during the current stall
        if g("scan_topic"):
            self.create_subscription(LaserScan, g("scan_topic"), self.on_scan, qos_profile_sensor_data)
        for kind in ("rgb", "depth", "thermal"):
            topic = g(f"{kind}_topic")
            if topic:
                self.create_subscription(Image, topic, lambda m, k=kind: self.on_image(k, m), qos_profile_sensor_data)
        if g("fix_topic"):
            self.create_subscription(PointStamped, g("fix_topic"), self.on_fix, 10)

        self.pub_odom = self.create_publisher(Odometry, "~/odometry", 10)
        self.pub_world = self.create_publisher(PoseStamped, "~/pose_world", 10)
        self.pub_std = self.create_publisher(Float32, "~/position_std", 10)
        self.pub_health = self.create_publisher(String, "~/health", 1)
        self.tf = TransformBroadcaster(self) if g("publish_tf") else None
        self.create_timer(1.0 / g("vo_rate_hz"), self.vo_tick)
        self.create_timer(0.05, self.publish)
        self.create_timer(1.0, self.publish_health)

    # ---------------------------------------------------------------- inputs
    def on_wheel(self, msg: Odometry):
        self.wheel_v = msg.twist.twist.linear.x
        p = msg.pose.pose
        self.odom_pose = (p.position.x, p.position.y, _yaw(p.orientation))

    def on_imu(self, msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        w = msg.angular_velocity.z
        if self.last_imu_t is not None:
            dt = t - self.last_imu_t
            if 0 < dt < 0.5:
                dist = self.wheel_v * dt
                self.stall.add_wheel(dist)
                if self.stall.stalled:
                    # wheels are spinning without moving the robot: do not integrate them,
                    # but admit that up to half of the claimed distance may be real motion we
                    # cannot see. The std grows with the distance claimed during the stall, so a
                    # long or mistaken stall drives the supervisor to HOLD_SAFE instead of
                    # letting a frozen estimate steer the robot.
                    self.ekf.predict(0.0, w, dt)
                    d0 = self.stall_dist
                    self.stall_dist += abs(dist)
                    add = (0.5 * self.stall_dist) ** 2 - (0.5 * d0) ** 2
                    self.ekf.P[0, 0] += add
                    self.ekf.P[1, 1] += add
                    dist = 0.0
                else:
                    self.stall_dist = 0.0
                    self.ekf.predict(dist, w, dt)
                self.vo_acc += (w * dt, dist)
                still = abs(self.wheel_v) < self.get_parameter("standstill_speed").value and abs(w) < \
                    self.get_parameter("standstill_rate").value
                self.still_since = (self.still_since or t) if still else None
                if self.still_since is not None and t - self.still_since > 1.0:
                    self.ekf.update_standstill(w, dt)
        self.last_imu_t = t

    def on_scan(self, msg: LaserScan):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        r = np.asarray(msg.ranges, float)
        a = msg.angle_min + msg.angle_increment * np.arange(len(r))
        r[(r < msg.range_min) | (r > msg.range_max)] = np.inf
        was = self.stall.stalled
        now = self.stall.update_scan(t, r, a)
        if now and not was:
            self.get_logger().warn("wheel spin / stall detected: ignoring wheel odometry until the robot moves again")
        elif was and not now:
            self.get_logger().info("stall cleared")

    def on_image(self, kind: str, msg: Image):
        try:
            arr = image_to_array(msg.encoding, msg.height, msg.width, msg.step, msg.data, bool(msg.is_bigendian))
            self.frames[kind] = to_vo_input(kind, arr, thermal_range_k=self.thermal_range)
        except ValueError as e:
            self.get_logger().warn(f"{kind}: {e}", throttle_duration_sec=10.0)

    def on_fix(self, msg: PointStamped):
        s = self.get_parameter("fix_sigma").value
        if self.get_parameter("fix_is_gnss").value and not self.sky.allow_gnss(self.ekf.pose[:2]):
            self.rejected += 1
            self.get_logger().warn("GNSS fix while deep underground: repeater or spoofer, ignored",
                                   throttle_duration_sec=5.0)
            return
        r = self.ekf.update_position(np.array([msg.point.x, msg.point.y]), np.eye(2) * s * s)
        if not r.accepted:
            self.rejected += 1
            self.get_logger().warn(f"absolute fix rejected (NIS {r.nis:.1f}): jammed, spoofed or wrong marker?")

    # ---------------------------------------------------------------- VO
    def vo_tick(self):
        if self.vo is None or not self.frames:
            self.ekf.clone()
            self.vo_acc[:] = 0
            return
        cur = dict(self.frames)
        if self.prev_frames is not None:
            common = set(cur) & set(self.prev_frames)
            if common:
                prior = np.array([self.vo_acc[0], self.vo_acc[1], 1.0, 1.0])
                delta, cov = self.vo.step({k: self.prev_frames[k] for k in common}, {k: cur[k] for k in common}, prior)
                r = self.ekf.update_vo(delta, cov)
                self.vo_count += int(r.accepted)
        self.ekf.clone()
        self.prev_frames = cur
        self.vo_acc[:] = 0

    # ---------------------------------------------------------------- outputs
    def publish(self):
        now = self.get_clock().now().to_msg()
        x, y, th = self.ekf.pose
        P = self.ekf.pose_cov
        o = Odometry()
        o.header.stamp, o.header.frame_id = now, self.get_parameter("map_frame").value
        o.child_frame_id = self.get_parameter("base_frame").value
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        cov = np.zeros((6, 6))
        idx = [0, 1, 5]
        for i, a in enumerate(idx):
            for j, b in enumerate(idx):
                cov[a, b] = P[i, j]
        cov[2, 2] = cov[3, 3] = cov[4, 4] = 1e6  # z, roll, pitch not estimated
        o.pose.covariance = cov.flatten().tolist()
        o.twist.twist.linear.x = float(self.wheel_v)
        self.pub_odom.publish(o)
        w = PoseStamped()
        w.header.stamp, w.header.frame_id = now, "world"
        w.pose.position.x = float(x + self.get_parameter("world_offset_x").value)
        w.pose.position.y = float(y + self.get_parameter("world_offset_y").value)
        w.pose.orientation = o.pose.pose.orientation
        self.pub_world.publish(w)
        self.pub_std.publish(Float32(data=float(self.ekf.position_std)))
        if self.tf is not None and self.odom_pose is not None:
            ox, oy, oyaw = self.odom_pose
            yaw = th - oyaw
            c, s = math.cos(yaw), math.sin(yaw)
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = self.get_parameter("map_frame").value
            t.child_frame_id = self.get_parameter("odom_frame").value
            t.transform.translation.x = float(x - (c * ox - s * oy))
            t.transform.translation.y = float(y - (s * ox + c * oy))
            t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.tf.sendTransform(t)

    def publish_health(self):
        el = max(1e-3, time.monotonic() - self.t0)
        self.pub_health.publish(String(data=json.dumps({
            "modalities": sorted(self.frames),
            "vo_updates_per_s": round(self.vo_count / el, 2),
            "position_std_m": round(self.ekf.position_std, 3),
            "distance_m": round(self.ekf.distance, 1),
            "rejected_fixes": self.rejected,
            "stalled": self.stall.stalled,
            "stall_events": self.stall.events,
            "gyro_bias_rad_s": round(float(self.ekf.x[3]), 5),
        })))


def main():
    rclpy.init()
    n = AriadneOdometry()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()
