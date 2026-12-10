"""Ariadne link-loss supervisor: stop, hold, and (optionally) drive back along breadcrumbs.

For teleoperated robots (TREC-EOD, eod-ugv-teleoperation). On a robot whose mission
planner already owns link loss (TREC-SAR's mission manager plans link-loss windows),
run only the odometry node, not this one.

Link is "up" while either arrives in time:
  heartbeat_topic    std_msgs/Header  from the operator console (any rate >= 2 Hz)
  link_margin_topic  std_msgs/Float32 radio margin in dB, up while >= min_margin_db
Inputs
  /ariadne/odometry       pose + covariance from the odometry node
Outputs
  cmd_vel_topic      geometry_msgs/Twist   zero velocity while STOPPING / HOLDING / HOLD_SAFE
  navigate_to_pose   nav2_msgs/action/NavigateToPose  breadcrumb waypoints while RETURNING
  ~/mode             std_msgs/String  NOMINAL | STOPPING | HOLDING | RETURNING | HOLD_SAFE (+ reason)
  ~/route            nav_msgs/Path    the return route, for the console / RViz
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Float32, Header, String

from ariadne.breadcrumbs import Breadcrumbs
from ariadne.linkloss import LinkLossConfig, LinkLossSupervisor, Mode


class AriadneReturn(Node):
    def __init__(self):
        super().__init__("ariadne_return")
        p = self.declare_parameter
        p("heartbeat_topic", "/ocu/heartbeat")
        p("link_margin_topic", "/link/margin_db")
        p("min_margin_db", 3.0)
        p("cmd_vel_topic", "/cmd_vel")
        p("odometry_topic", "/ariadne_odometry/odometry")
        p("hold_s", 30.0)
        p("allow_return", True)
        p("max_position_std_m", 2.0)
        p("crumb_spacing_m", 1.0)
        p("waypoint_step", 5)  # send every n-th crumb to Nav2
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.sup = LinkLossSupervisor(LinkLossConfig(hold_s=g("hold_s"), allow_return=g("allow_return"),
                                                     max_position_std_m=g("max_position_std_m")))
        self.crumbs = Breadcrumbs(spacing_m=g("crumb_spacing_m"))
        self.pose = None
        self.std = 0.0
        self.speed = 0.0
        self.route: list[np.ndarray] = []
        self.goal_handle = None
        self.goal_i = None
        self.route_k = 0
        self._goal_pending = False
        self.mode = Mode.NOMINAL

        self.create_subscription(Header, g("heartbeat_topic"), lambda m: self.sup.heartbeat(self.now()), 10)
        self.create_subscription(Float32, g("link_margin_topic"), self.on_margin, 10)
        self.create_subscription(Odometry, g("odometry_topic"), self.on_odom, 10)
        self.pub_cmd = self.create_publisher(Twist, g("cmd_vel_topic"), 10)
        self.pub_mode = self.create_publisher(String, "~/mode", 10)
        self.pub_route = self.create_publisher(Path, "~/route", 1)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(0.1, self.tick)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_margin(self, msg: Float32):
        if msg.data >= self.get_parameter("min_margin_db").value:
            self.sup.heartbeat(self.now())

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        yaw = math.atan2(2 * p.orientation.w * p.orientation.z, 1 - 2 * p.orientation.z**2)
        self.pose = np.array([p.position.x, p.position.y, yaw])
        c = np.array(msg.pose.covariance).reshape(6, 6)[:2, :2]
        self.std = float(math.sqrt(max(np.linalg.eigvalsh(c).max(), 0.0)))
        self.speed = msg.twist.twist.linear.x
        if self.mode == Mode.NOMINAL:
            self.crumbs.add(self.pose)

    def tick(self):
        if self.pose is None:
            return
        entry = self.crumbs.entry
        d_entry = math.dist(self.pose[:2], entry) if entry is not None else None
        cmd = self.sup.step(self.now(), self.speed, self.std, d_entry)
        if cmd.mode != self.mode:
            self.get_logger().warn(f"{self.mode.value} -> {cmd.mode.value}: {cmd.reason}")
            if cmd.mode == Mode.RETURNING:
                self.route = self.crumbs.return_route(self.pose[:2])
                self.goal_i = None
                self.route_k = 0
                self.publish_route()
            if self.mode == Mode.RETURNING and self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
                self.goal_handle = None
        self.mode = cmd.mode
        self.pub_mode.publish(String(data=f"{cmd.mode.value}: {cmd.reason}"))
        if cmd.stop:
            self.pub_cmd.publish(Twist())
        elif cmd.follow_route:
            self.follow()

    def follow(self):
        if not self.route:
            return
        step = max(1, self.get_parameter("waypoint_step").value)
        last = len(self.route) - 1
        # progress along the route only moves forward: skip waypoints already within 2 m
        k = self.route_k
        while k < last and math.dist(self.route[k], self.pose[:2]) <= 2.0:
            k = min(last, k + step)
        self.route_k = k
        if self.goal_i == k and self.goal_handle is not None:
            return  # that goal is still being driven
        if self.goal_i == k and self.goal_handle is None and self._goal_pending:
            return  # sent, not yet accepted
        self.goal_i = k
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(self.route[k][0]), float(self.route[k][1])
        ps.pose.orientation.w = 1.0
        goal.pose = ps
        if self.nav.server_is_ready():
            self._goal_pending = True
            self.nav.send_goal_async(goal).add_done_callback(self._accepted)

    def _accepted(self, fut):
        self._goal_pending = False
        gh = fut.result()
        self.goal_handle = gh if gh.accepted else None
        if self.goal_handle is not None:
            gh.get_result_async().add_done_callback(lambda _f, g=gh: self._finished(g))

    def _finished(self, gh):
        # goal done (reached, aborted or preempted): let follow() send the next or re-send this one
        if self.goal_handle is gh:
            self.goal_handle = None

    def publish_route(self):
        path = Path()
        path.header.frame_id = "map"
        path.header.stamp = self.get_clock().now().to_msg()
        for xy in self.route:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(xy[0]), float(xy[1])
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_route.publish(path)


def main():
    rclpy.init()
    n = AriadneReturn()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()
