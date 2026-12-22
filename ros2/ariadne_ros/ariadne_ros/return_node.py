"""Ariadne link-loss supervisor: stop, hold, and (optionally) drive back along breadcrumbs.

For teleoperated robots (TREC-EOD, eod-ugv-teleoperation). On a robot whose mission
planner already owns link loss (TREC-SAR's mission manager plans link-loss windows),
run only the odometry node, not this one.

Link state (rules in ariadne.linkloss):
  heartbeat_topic    std_msgs/Header  from the operator console, 5 Hz or faster. Once seen, the
                     link is lost when it stops
  link_margin_topic  std_msgs/Float32 radio margin in dB; below min_margin_db the link is lost.
                     Keeps the link up by itself only if no heartbeat was ever seen
Inputs
  odometry_topic     nav_msgs/Odometry  pose + covariance from the odometry node. If it goes quiet the
                     robot is still stopped on link loss, but never driven back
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
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Float32, Header, String

from ariadne.breadcrumbs import Breadcrumbs
from ariadne.linkloss import LinkLossConfig, LinkLossSupervisor, Mode
from ariadne.returning import ReturnDriver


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
        p("odometry_timeout_s", 1.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.sup = LinkLossSupervisor(LinkLossConfig(hold_s=g("hold_s"), allow_return=g("allow_return"),
                                                     max_position_std_m=g("max_position_std_m")))
        self.crumbs = Breadcrumbs(spacing_m=g("crumb_spacing_m"))
        self.driver = ReturnDriver(step=g("waypoint_step"))
        self.pose = None
        self.std = math.inf  # unknown until odometry says otherwise
        self.speed = math.inf
        self.t_odom = -math.inf
        self.frame = "map"
        self.goal_handle = None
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
        self.sup.margin(self.now(), msg.data >= self.get_parameter("min_margin_db").value)

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        yaw = math.atan2(2 * p.orientation.w * p.orientation.z, 1 - 2 * p.orientation.z**2)
        self.pose = np.array([p.position.x, p.position.y, yaw])
        c = np.array(msg.pose.covariance).reshape(6, 6)[:2, :2]
        ok = np.isfinite(c).all() and np.isfinite(self.pose).all()
        self.std = float(math.sqrt(max(np.linalg.eigvalsh(c).max(), 0.0))) if ok else math.inf
        # turning on the spot is not standstill either: count the speed of a point 0.2 m off the centre
        self.speed = max(abs(msg.twist.twist.linear.x), 0.2 * abs(msg.twist.twist.angular.z))
        self.t_odom = self.now()
        self.frame = msg.header.frame_id or "map"
        if not ok:
            return
        if self.mode == Mode.NOMINAL:
            self.crumbs.add(self.pose)

    def tick(self):
        t = self.now()
        fresh = self.pose is not None and t - self.t_odom <= self.get_parameter("odometry_timeout_s").value
        # without odometry neither standstill nor position is known: keep commanding zero, never return
        speed, std = (self.speed, self.std) if fresh else (math.inf, math.inf)
        entry = self.crumbs.entry
        d_entry = math.dist(self.pose[:2], entry) if fresh and entry is not None else None
        cmd = self.sup.step(t, speed, std, d_entry)
        if cmd.mode == Mode.RETURNING and self.driver.active and self.driver.failed:
            cmd = self.sup.abort_return("return route blocked: navigation keeps failing") or cmd
        if cmd.mode != self.mode:
            self.get_logger().warn(f"{self.mode.value} -> {cmd.mode.value}: {cmd.reason}")
            if cmd.mode == Mode.RETURNING:
                self.driver.start(self.crumbs.return_route(self.pose[:2]))
                self.publish_route()
            elif self.mode == Mode.RETURNING:
                self.end_return()
        self.mode = cmd.mode
        self.pub_mode.publish(String(data=f"{cmd.mode.value}: {cmd.reason}"))
        if cmd.stop:
            self.pub_cmd.publish(Twist())
        elif cmd.follow_route:
            self.follow(t)

    def end_return(self):
        """Left RETURNING for any reason: nothing may keep driving the robot."""
        self.crumbs.rejoin(self.driver.remaining(self.pose), self.pose)
        self.driver.stop()
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None

    def follow(self, t: float):
        if not self.nav.server_is_ready():
            self.get_logger().warn("no navigate_to_pose server: cannot return", throttle_duration_sec=5.0)
            return
        w = self.driver.update(self.pose, t)
        if w is None:
            return
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = self.frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = w.x, w.y
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(w.yaw / 2), math.cos(w.yaw / 2)
        goal.pose = ps
        self.nav.send_goal_async(goal).add_done_callback(lambda f, seq=w.seq: self._accepted(f, seq))

    def _accepted(self, fut, seq: int):
        gh = fut.result()
        if self.driver.on_accepted(seq, gh.accepted, self.now()):
            self.goal_handle = gh
            gh.get_result_async().add_done_callback(lambda f, s=seq: self._finished(f, s))
        elif gh.accepted:
            gh.cancel_goal_async()  # accepted after the return was stopped or the goal replaced

    def _finished(self, fut, seq: int):
        self.driver.on_result(seq, fut.result().status == GoalStatus.STATUS_SUCCEEDED, self.now())

    def publish_route(self):
        path = Path()
        path.header.frame_id = self.frame
        path.header.stamp = self.get_clock().now().to_msg()
        for xy in self.driver.route:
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
