"""Ariadne odometry node: wheels + gyro prediction, learned-VO updates, gated absolute fixes.

Subscribes
  wheel_odom_topic  nav_msgs/Odometry       wheel odometry: twist.linear.x, and twist.angular.z if the
                    gyro goes quiet; must be published at standstill too
  imu_topic         sensor_msgs/Imu         angular_velocity.z; linear_acceleration.x and
                    angular_velocity.y for slip detection. The IMU must be aligned with the base frame
  rgb_topic         sensor_msgs/Image       optional ("" disables)
  depth_topic       sensor_msgs/Image       optional, 32FC1 metres or 16UC1 mm
  thermal_topic     sensor_msgs/Image       optional, L16 Kelvin/resolution or mono8
  fix_topic         geometry_msgs/PointStamped  optional absolute x, y in the map frame
                    (surveyed marker, GNSS already projected); chi-square gated
  scan_topic        sensor_msgs/LaserScan   optional ("" disables): wheel-spin detection, and scan
                    matching if scan_matching is true. Matching needs the TF base_frame -> scan frame
Publishes
  ~/odometry        nav_msgs/Odometry       map-frame pose + 6x6 covariance (REP-105)
  ~/pose_world      geometry_msgs/PoseStamped  same pose shifted by (world_offset_x, _y), for
                    stacks that work in a world frame (TREC-SAR's mission manager)
  ~/position_std    std_msgs/Float32        1-sigma position radius, metres
  ~/health          std_msgs/String         JSON: modalities seen, VO rate, rejected fixes
  TF map -> odom    if publish_tf (replaces SLAM / ground-truth localisation)

All decisions (sensor timeouts, standstill, stall, fix checks) are in ariadne.odometry, which has
no ROS dependency and is unit-tested. Nothing is published until wheel odometry has been seen.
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
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from ariadne.odometry import OdometryConfig, OdometryCore
from ariadne.scan_match import scan_to_points
from ariadne.vo.pairing import FramePairer

from .image_utils import image_to_array, to_vo_input
from .scan_utils import to_base_frame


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
        p("standstill_rate", 0.03)  # largest mean gyro reading at rest still taken for bias
        p("wheel_timeout_s", 0.5)
        p("imu_timeout_s", 0.3)
        p("thermal_min_k", 253.0)
        p("thermal_max_k", 333.0)
        p("scan_topic", "")  # optional 2-D range scan: enables wheel-spin / stall detection
        p("scan_matching", True)  # also correct the pose from the walls seen in the scan
        p("slip_detection", True)  # compare the IMU accelerometer with the wheels
        p("unverified_sigma_share", 0.0)  # see OdometryConfig: above 0 holds sooner in straight tunnels
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.core = OdometryCore(OdometryConfig(
            wheel_timeout_s=g("wheel_timeout_s"), imu_timeout_s=g("imu_timeout_s"),
            standstill_speed=g("standstill_speed"), standstill_rate=g("standstill_rate"),
            gnss_max_depth_m=g("gnss_max_depth_m"),
            unverified_sigma_share=g("unverified_sigma_share")))
        self.slip_detection = g("slip_detection")
        self.ekf = self.core.ekf
        self.vo = None
        ck = g("vo_checkpoint")
        if ck:
            from ariadne.vo.infer import VOEstimator

            self.vo = VOEstimator(ck, cov_scale=g("vo_cov_scale"))
            self.get_logger().info(f"VO model loaded from {ck}")
        else:
            self.get_logger().warn("no vo_checkpoint: running wheels + gyro only")

        self.frames = FramePairer()
        self.odom_pose = None  # latest wheel-odom pose (for the map->odom transform)
        self.vo_count = 0
        self.t0 = time.monotonic()
        self.thermal_range = (g("thermal_min_k"), g("thermal_max_k"))

        self.create_subscription(Odometry, g("wheel_odom_topic"), self.on_wheel, 20)
        self.create_subscription(Imu, g("imu_topic"), self.on_imu, qos_profile_sensor_data)
        self.scan_mount = None  # (translation, quaternion) of the scanner on the robot, from TF
        self.tf_buffer = None
        if g("scan_topic"):
            if g("scan_matching"):
                self.tf_buffer = Buffer()
                self.tf_listener = TransformListener(self.tf_buffer, self)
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
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_wheel(self, msg: Odometry):
        self.core.on_wheel(self.now(), msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        p = msg.pose.pose
        self.odom_pose = (p.position.x, p.position.y, _yaw(p.orientation))

    def on_imu(self, msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # REP-145: a covariance starting with -1 means the sensor does not provide this quantity
        accel = msg.linear_acceleration.x if (
            self.slip_detection and msg.linear_acceleration_covariance[0] >= 0) else None
        was = self.core.slip.slipping
        self.core.on_imu(self.now(), t, msg.angular_velocity.z, accel, msg.angular_velocity.y)
        if self.core.slip.slipping and not was:
            self.get_logger().warn("wheels slip: position uncertainty grows until grip returns or a scan confirms them")

    def on_scan(self, msg: LaserScan):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        r = np.asarray(msg.ranges, float)
        a = msg.angle_min + msg.angle_increment * np.arange(len(r))
        r[(r < msg.range_min) | (r > msg.range_max)] = np.inf
        was = self.core.stall.stalled
        now = self.core.on_scan(t, r, a, self.scan_points(msg.header.frame_id, r, a))
        if now and not was:
            self.get_logger().warn("wheel spin / stall detected: ignoring wheel odometry until the robot moves again")
        elif was and not now:
            self.get_logger().info("stall cleared")

    def scan_points(self, frame: str, ranges, angles):
        """The scan in the robot's base frame, or None while the scanner's mounting is unknown."""
        if self.tf_buffer is None:
            return None
        if self.scan_mount is None:
            base = self.get_parameter("base_frame").value
            try:
                tr = self.tf_buffer.lookup_transform(base, frame, Time()).transform
            except TransformException as e:
                self.get_logger().warn(f"no scan matching, scanner mounting unknown: {e}", throttle_duration_sec=10.0)
                return None
            q = tr.rotation
            self.scan_mount = ((tr.translation.x, tr.translation.y, tr.translation.z), (q.x, q.y, q.z, q.w))
            self.get_logger().info(f"scan matching on: {frame} is at x {tr.translation.x:.2f}, "
                                   f"y {tr.translation.y:.2f} m in {base}")
        return to_base_frame(scan_to_points(ranges, angles), *self.scan_mount)

    def on_image(self, kind: str, msg: Image):
        try:
            arr = image_to_array(msg.encoding, msg.height, msg.width, msg.step, msg.data, bool(msg.is_bigendian))
            self.frames.add(kind, to_vo_input(kind, arr, thermal_range_k=self.thermal_range))
        except ValueError as e:
            self.get_logger().warn(f"{kind}: {e}", throttle_duration_sec=10.0)

    def on_fix(self, msg: PointStamped):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        r, why = self.core.on_fix((msg.point.x, msg.point.y), g("fix_sigma"), g("fix_is_gnss"))
        if not r.accepted:
            self.get_logger().warn(f"absolute fix ignored: {why}", throttle_duration_sec=5.0)

    # ---------------------------------------------------------------- VO
    def vo_tick(self):
        if self.vo is None:
            self.ekf.clone()
            self.core.vo_acc[:] = 0
            return
        pair = self.frames.take()
        if pair is None:
            return  # no new image: the interval stays open until one arrives
        prev, cur = pair
        if cur:
            prior = np.array([self.core.vo_acc[0], self.core.vo_acc[1], 1.0, 1.0])
            delta, cov = self.vo.step(prev, cur, prior)
            self.vo_count += int(self.ekf.update_vo(delta, cov).accepted)
        self.ekf.clone()
        self.core.vo_acc[:] = 0

    # ---------------------------------------------------------------- outputs
    def publish(self):
        self.core.tick(self.now())
        if not self.core.ready:
            self.get_logger().warn("waiting for wheel odometry", throttle_duration_sec=5.0)
            return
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
        o.twist.twist.linear.x = float(self.core.wheel_v)
        o.twist.twist.angular.z = float(self.core.yaw_rate)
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
            "wheels_ok": self.core.wheels_ok(self.now()),
            "imu_ok": self.core.imu_ok(self.now()),
            "modalities": self.frames.active,
            "vo_updates_per_s": round(self.vo_count / el, 2),
            "position_std_m": round(self.ekf.position_std, 3),
            "distance_m": round(self.ekf.distance, 1),
            "rejected_fixes": self.core.rejected,
            "stalled": self.core.stall.stalled,
            "stall_events": self.core.stall.events,
            "slipping": self.core.slip.slipping,
            "unverified_m": round(self.core.unverified_m, 1),
            "slip_events": self.core.slip.events,
            "scan_updates": self.core.scan_updates,
            "scan_slips": self.core.scan_slips,
            "scan_rejected": self.core.scan_rejected,
            "scan_note": self.core.scan_note,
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
