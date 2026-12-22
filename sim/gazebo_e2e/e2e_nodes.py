"""End-to-end test nodes for the Gazebo run.

operator   drives the robot in along the tunnel centreline on ground truth (a human with a camera),
           sends the 10 Hz heartbeat, then goes silent at --outbound metres (the link is lost).
nav        a minimal NavigateToPose server standing in for Nav2 (pure pursuit on Ariadne's own
           map-frame odometry; it never sees ground truth).
recorder   logs truth, estimate, mode and cmd_vel; when the mission ends writes result.json with
           the pass/fail checks.
"""
import json, math, os, subprocess, sys, time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Header, String


SPAWN_X = 1.0  # robot spawn x in the world. /truth (OdometryPublisher, odom_frame=world) is already in the
# world frame; Ariadne's map frame starts at the spawn, so map = world - SPAWN_X.
STOP = {"flag": False}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Operator(Node):
    def __init__(self, tunnel, outbound, calib_s=12.0):
        super().__init__("e2e_operator", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        c = np.array(tunnel["centerline"])
        # densify the centreline to 0.5 m so the driver follows bends instead of cutting them
        seg = [np.linspace(c[i], c[i + 1], max(2, int(np.linalg.norm(c[i + 1] - c[i]) / 0.5)), endpoint=False)
               for i in range(len(c) - 1)]
        self.c = np.vstack(seg + [c[-1:]])
        self.outbound, self.calib_s = outbound, calib_s
        self.truth = None
        self.start_xy = None
        self.travelled = 0.0
        self.last_xy = None
        self.t0 = None
        self.k = 1
        self.done = False
        self.bar_s = float(os.environ.get("E2E_BAR_S", 10)) if float(os.environ.get("E2E_BAR") or 0) else None
        self.create_subscription(Odometry, "/truth", self.on_truth, 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_hb = self.create_publisher(Header, "/ocu/heartbeat", 10)
        self.create_timer(0.1, self.tick)

    def on_truth(self, m):
        p = m.pose.pose
        xy = np.array([p.position.x, p.position.y])  # world frame
        if self.last_xy is not None:
            self.travelled += float(np.linalg.norm(xy - self.last_xy))
        self.last_xy = xy
        self.truth = np.array([xy[0], xy[1], yaw_of(p.orientation)])

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.truth is None or now == 0:
            return
        if self.done:
            return  # link lost: silence. No heartbeat, no commands.
        self.pub_hb.publish(Header(stamp=self.get_clock().now().to_msg(), frame_id="ocu"))
        if self.t0 is None:
            self.t0 = now
        if now - self.t0 < self.calib_s:  # stand still at the portal: gyro bias calibration
            self.pub_cmd.publish(Twist())
            return
        prog = getattr(self, "prog", (now, self.travelled))
        if self.travelled - prog[1] > 0.5:
            self.prog = (now, self.travelled)
        elif not hasattr(self, "prog"):
            self.prog = prog
        if self.bar_s is not None and now - self.prog[0] > self.bar_s:
            self.bar_s = None
            self.get_logger().warn(f"bar removed at {self.travelled:.1f} m (t={now:.1f})")
            subprocess.Popen(["gz", "service", "-s", "/world/tunnel/remove", "--reqtype", "gz.msgs.Entity", "--reptype",
                              "gz.msgs.Boolean", "--timeout", "3000", "--req", 'name: "bar" type: MODEL'])
        stuck = now - self.prog[0] > 30.0  # the operator got wedged: cut the link here anyway
        if self.travelled >= self.outbound or stuck:
            self.get_logger().warn(f"LINK LOST at {self.travelled:.1f} m (t={now:.1f})")
            self.done = True
            self.link_lost_t = now
            return
        while self.k < len(self.c) - 1 and np.linalg.norm(self.c[self.k] - self.truth[:2]) < 1.2:
            self.k += 1
        d = self.c[self.k] - self.truth[:2]
        b = math.atan2(d[1], d[0]) - self.truth[2]
        b = math.atan2(math.sin(b), math.cos(b))
        t = Twist()
        t.angular.z = float(np.clip(2.0 * b, -0.8, 0.8))
        t.linear.x = 0.0 if abs(b) > 0.8 else 0.6 * math.cos(b)
        self.pub_cmd.publish(t)


def gap_drive(ranges, angles, b):
    """Scan-based local planner (follow-the-gap): head for the free direction nearest the goal
    bearing b, keep off the walls, slow down near obstacles, back off when nose-to-wall.
    Returns (v, w). Stands in for Nav2's local controller and costmap."""
    r = np.where(np.isfinite(ranges), ranges, 12.0)
    a = angles
    x, y = r * np.cos(a), r * np.sin(a)
    # footprint check: anything inside the robot's swept corridor (half width 0.42 m) just ahead
    corridor = (np.abs(y) < 0.42) & (x > 0)
    front = x[corridor].min() if corridor.any() else 12.0
    if front < 0.55:  # nose to the wall: back off and turn towards the more open side
        left_open = r[(a > 0.3) & (a < 1.6)].mean() > r[(a < -0.3) & (a > -1.6)].mean()
        return -0.15, 0.5 if left_open else -0.5
    if abs(b) > 1.2:
        return 0.0, 0.7 if b > 0 else -0.7
    cand = np.linspace(-1.2, 1.2, 25)
    clear = np.array([r[np.abs(a - th) < 0.22].min() for th in cand])
    ok = clear > 1.3
    if not ok.any():
        th = cand[int(np.argmax(clear))]
    else:
        th = cand[ok][int(np.argmin(np.abs(cand[ok] - b) - 0.02 * np.minimum(clear[ok], 6)))]
    left = r[(a > 0.6) & (a < 2.0)].min()
    right = r[(a < -0.6) & (a > -2.0)].min()
    w = 1.8 * th + float(np.clip(0.25 * (1.0 / max(right, 0.2) - 1.0 / max(left, 0.2)), -0.5, 0.5))
    v = 0.5 * float(np.clip((front - 0.55) / 1.2, 0.0, 1.0)) * max(0.0, math.cos(th))
    return v, float(np.clip(w, -0.8, 0.8))


class NavStandIn(Node):
    def __init__(self):
        super().__init__("e2e_nav", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pose = None
        self.scan = None
        self.create_subscription(Odometry, "/ariadne_odometry/odometry", self.on_odom, 10)
        from sensor_msgs.msg import LaserScan
        from rclpy.qos import qos_profile_sensor_data
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.active = None
        ActionServer(self, NavigateToPose, "navigate_to_pose", self.execute,
                     goal_callback=self.on_goal, cancel_callback=lambda g: CancelResponse.ACCEPT)

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = np.array([p.position.x, p.position.y, yaw_of(p.orientation)])

    def on_scan(self, m):
        r = np.asarray(m.ranges, float)
        r[(r < m.range_min) | (r > m.range_max)] = np.inf
        self.scan = (r, m.angle_min + m.angle_increment * np.arange(len(r)))

    def on_goal(self, g):
        return GoalResponse.ACCEPT

    def execute(self, gh):
        my = object()
        self.active = my
        g = gh.request.pose.pose.position
        goal = np.array([g.x, g.y])
        while rclpy.ok():
            if gh.is_cancel_requested:
                gh.canceled()
                return NavigateToPose.Result()
            if self.active is not my:  # preempted by a newer goal
                gh.abort()
                return NavigateToPose.Result()
            if self.pose is not None:
                d = goal - self.pose[:2]
                if np.linalg.norm(d) < 0.7:
                    break
                b = math.atan2(d[1], d[0]) - self.pose[2]
                b = math.atan2(math.sin(b), math.cos(b))
                t = Twist()
                if self.scan is not None:
                    t.linear.x, t.angular.z = gap_drive(self.scan[0], self.scan[1], b)
                else:
                    t.angular.z = float(np.clip(1.5 * b, -0.6, 0.6))
                    t.linear.x = 0.0 if abs(b) > 1.2 else 0.5 * math.cos(b)
                self.pub.publish(t)
            time.sleep(0.05)
        gh.succeed()
        return NavigateToPose.Result()


class Spoofer(Node):
    """GNSS for the demo: real fixes near the portal (1 Hz), then a jamming/spoofing attack once the
    robot is underground: one fix jumped 40 m sideways, then a slow walk-off (0.3 m/s) like a
    meaconing attack. Fixes are in Ariadne's map frame (world minus the spawn offset)."""

    def __init__(self, out):
        super().__init__("e2e_spoofer", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.out = out
        self.truth = None
        self.events = []
        self.travel = 0.0
        self.last = None
        self.walk_t0 = None
        self.jumped = False
        self.rng = np.random.default_rng(1)
        self.create_subscription(Odometry, "/truth", self.on_truth, 10)
        self.pub = self.create_publisher(PointStamped, "/ariadne/fix", 10)
        self.create_timer(1.0, self.tick)

    def on_truth(self, m):
        p = m.pose.pose.position
        xy = np.array([p.x - SPAWN_X, p.y])  # world -> Ariadne's map frame
        if self.last is not None:
            self.travel += float(np.linalg.norm(xy - self.last))
        self.last = xy
        self.truth = xy

    def tick(self):
        if self.truth is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        kind, fix = None, None
        if self.travel < 4.0:
            kind, fix = "gnss", self.truth + self.rng.normal(0, 0.4, 2)
        elif self.travel >= 15.0 and not self.jumped:
            self.jumped = True
            kind, fix = "spoof_jump", self.truth + np.array([0.0, 40.0])
        elif 8.0 <= self.travel < 30.0:
            self.walk_t0 = self.walk_t0 or t
            kind, fix = "spoof_walk", self.truth + np.array([0.0, 0.3 * (t - self.walk_t0)])
        if kind:
            m = PointStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "map"
            m.point.x, m.point.y = float(fix[0]), float(fix[1])
            self.pub.publish(m)
            self.events.append([round(t, 2), kind, float(fix[0]) + SPAWN_X, float(fix[1])])
            json.dump(self.events, open(f"{self.out}/spoof_events.json", "w"))


class FrameRecorder(Node):
    """Saves the camera images (for the demo video) every E2E_FRAME_DT s of sim time (default 0.4)."""

    def __init__(self, out):
        super().__init__("e2e_frames", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.out = out
        self.last = {}
        self.dt = float(os.environ.get("E2E_FRAME_DT", "0.4"))
        for cam in ("cam_onboard", "cam_chase", "cam_hero"):
            os.makedirs(f"{out}/frames/{cam}", exist_ok=True)
            self.create_subscription(Image, f"/{cam}", lambda m, c=cam: self.on_img(c, m), 2)

    def on_img(self, cam, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if t - self.last.get(cam, -1.0) < self.dt * 0.97:
            return
        self.last[cam] = t
        from PIL import Image as PI
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        PI.fromarray(a).save(f"{self.out}/frames/{cam}/{t:09.2f}.jpg", quality=88)


class Recorder(Node):
    def __init__(self, out, timeout_s):
        super().__init__("e2e_recorder", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.out, self.timeout_s = out, timeout_s
        self.rows, self.modes = [], []
        self.truth = self.est = None
        self.std = float("nan")
        self.mode = ""
        self.finished = False
        self.create_subscription(Odometry, "/truth", lambda m: setattr(self, "truth", m), 10)
        self.create_subscription(Odometry, "/ariadne_odometry/odometry", lambda m: setattr(self, "est", m), 10)
        self.create_subscription(Float32, "/ariadne_odometry/position_std", lambda m: setattr(self, "std", m.data), 10)
        self.create_subscription(String, "/ariadne_return/mode", self.on_mode, 10)
        self.health = []
        self.create_subscription(String, "/ariadne_odometry/health", self.on_health, 10)
        self.create_timer(0.2, self.tick)
        self.wall_t0 = time.time()

    def on_health(self, m):
        t = self.get_clock().now().nanoseconds * 1e-9
        self.health.append([round(t, 2), m.data])

    def on_mode(self, m):
        mode = m.data.split(":")[0]
        if mode != self.mode:
            t = self.get_clock().now().nanoseconds * 1e-9
            self.modes.append((round(t, 2), m.data))
            self.get_logger().warn(f"mode at t={t:.1f}: {m.data}")
            self.mode = mode

    def tick(self):
        if self.truth is None or self.est is None or self.finished:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        tp, ep = self.truth.pose.pose, self.est.pose.pose
        self.rows.append([round(t, 2), tp.position.x, tp.position.y, ep.position.x + SPAWN_X, ep.position.y,
                          self.truth.twist.twist.linear.x, self.std, self.mode])
        if self.mode in ("hold_safe", "HOLD_SAFE") or time.time() - self.wall_t0 > self.timeout_s:
            self.finish()

    def finish(self):
        self.finished = True
        R = np.array([r[:7] for r in self.rows], float)
        res = {"modes": self.modes, "samples": len(R)}
        # the last one: the nodes also start up in STOPPING, before the first heartbeat arrives
        lost = next((t for t, m in reversed(self.modes) if m.lower().startswith("stopping")), None)
        if lost is not None:
            after = R[R[:, 0] >= lost]
            still = after[np.abs(after[:, 5]) < 0.02]
            res["link_lost_t"] = lost
            res["stop_time_s"] = float(still[0, 0] - lost) if len(still) else None
            at = after[0]
            res["error_at_link_loss_m"] = float(math.hypot(at[1] - at[3], at[2] - at[4]))
            res["std_at_link_loss_m"] = float(at[6])
            res["outbound_m"] = float(math.hypot(at[1] - 1.0, at[2]))
        end = R[-1]
        res["final_dist_to_entry_m"] = float(math.hypot(end[1] - 1.0, end[2]))
        res["final_error_m"] = float(math.hypot(end[1] - end[3], end[2] - end[4]))
        res["returned"] = any(m.lower().startswith("returning") for _, m in self.modes)
        res["reached"] = any("reached" in m for _, m in self.modes)
        res["checks"] = {
            "R-07 stop within 1 s": res.get("stop_time_s") is not None and res["stop_time_s"] <= 1.0,
            "holds before acting": any(m.lower().startswith("holding") for _, m in self.modes),
            "home within 3 m (if it returned)": (not res["returned"]) or res["final_dist_to_entry_m"] <= 3.0,
        }
        json.dump(res, open(f"{self.out}/result.json", "w"), indent=1)
        json.dump(self.health, open(f"{self.out}/health.json", "w"))
        np.savetxt(f"{self.out}/track.csv", R, delimiter=",", header="t,tx,ty,ex,ey,v,std", fmt="%.3f")
        self.get_logger().warn("RESULT " + json.dumps(res["checks"]))
        STOP["flag"] = True


def main():
    out, outbound, timeout_s = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    tunnel = json.load(open(f"{out}/tunnel.json"))
    rclpy.init()
    ex = MultiThreadedExecutor(num_threads=4)
    nodes = [Operator(tunnel, outbound), Recorder(out, timeout_s)]
    if not os.environ.get("E2E_NAV2"):  # otherwise the real Nav2 serves navigate_to_pose
        nodes.append(NavStandIn())
    if os.environ.get("E2E_SPOOF"):
        nodes.append(Spoofer(out))
    if os.environ.get("E2E_FRAMES"):
        nodes.append(FrameRecorder(out))
    for n in nodes:
        ex.add_node(n)
    while rclpy.ok() and not STOP["flag"]:
        ex.spin_once(timeout_sec=0.1)
    ex.shutdown(timeout_sec=1.0)
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
