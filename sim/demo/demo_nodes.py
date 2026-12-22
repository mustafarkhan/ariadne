"""Operator, radio, GNSS attacker, recorder and web console for the live demo.

    python3 demo_nodes.py <run_dir> <timeout_s>        (started by demo.sh through run_e2e.sh)

The robot software under test is not in here: ariadne_odometry, ariadne_return and Nav2 run as their own
nodes and see only sensor topics. This process plays the outside world. It reads /truth for two things only:
to steer as a human operator would by eye, and to score the result.

Console: http://127.0.0.1:8765. DEMO_SCRIPT (JSON) presses the buttons at set points for repeatable runs:
    [{"at_m": 8, "do": "spoof_on"}, {"at_m": 30, "do": "cut"}, {"in_mode": "RETURNING", "after_s": 20, "do": "restore"}]
Every run writes demo.jsonl (what the console showed, for the replay page) next to result.json and track.csv.
"""
import json
import math
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32, Header, String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gazebo_e2e"))
from e2e_nodes import SPAWN_X, STOP, Operator, Recorder, yaw_of  # noqa: E402

ACTIONS = ("cut", "restore", "spoof_on", "spoof_off", "drive_in", "hold", "finish")
SIM = [Parameter("use_sim_time", value=True)]


class DemoOperator(Operator):
    """Drives in along the tunnel until told otherwise. `link` is the radio: down means the robot gets neither
    heartbeat nor commands from here, whatever the operator does."""

    def __init__(self, tunnel):
        super().__init__(tunnel, outbound=math.inf)
        self.link, self.auto = True, True
        self.manual = (0.0, 0.0, -math.inf)

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.truth is None or now == 0 or not self.link:
            return
        v, w, until = self.manual
        self.pub_hb.publish(Header(stamp=self.get_clock().now().to_msg(), frame_id="ocu"))
        self.t0 = self.t0 or now
        if now - self.t0 < self.calib_s or not self.auto and now > until:
            self.pub_cmd.publish(Twist())  # at the portal: stand still while the gyro bias is measured
            return
        t = Twist()
        if now <= until:
            t.linear.x, t.angular.z = v, w
        else:
            while self.k < len(self.c) - 1 and np.linalg.norm(self.c[self.k] - self.truth[:2]) < 1.2:
                self.k += 1
            d = self.c[self.k] - self.truth[:2]
            b = math.atan2(d[1], d[0]) - self.truth[2]
            b = math.atan2(math.sin(b), math.cos(b))
            t.angular.z = float(np.clip(2.0 * b, -0.8, 0.8))
            t.linear.x = 0.0 if abs(b) > 0.8 else 0.6 * math.cos(b)
        self.pub_cmd.publish(t)


class DemoRecorder(Recorder):
    """The scoring recorder, but it only ends the run when told to: HOLD_SAFE is part of the demo."""

    def tick(self):
        if self.truth is None or self.est is None or self.finished:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        tp, ep = self.truth.pose.pose, self.est.pose.pose
        self.rows.append([round(t, 2), tp.position.x, tp.position.y, ep.position.x + SPAWN_X, ep.position.y,
                          self.truth.twist.twist.linear.x, self.std, self.mode])
        if time.time() - self.wall_t0 > self.timeout_s:
            self.finish()


class Demo(Node):
    """Radio and GNSS attacks on request, and one state record (5 Hz) for the console and the replay."""

    TOPICS = {"/odom": Odometry, "/imu": Imu, "/scan": LaserScan, "/ariadne_odometry/odometry": Odometry,
              "/ariadne_return/mode": String, "/cmd_vel": Twist, "/ocu/heartbeat": Header, "/ariadne/fix": PointStamped}

    def __init__(self, out, op, rec, script, limit):
        super().__init__("demo_console", parameter_overrides=SIM)
        self.out, self.op, self.rec, self.script, self.limit = out, op, rec, list(script), limit
        self.log = open(f"{out}/demo.jsonl", "w")
        self.viewers, self.jpeg, self.events = [], {}, []
        self.lock = threading.Lock()
        self.spoof, self.spoof_t0, self.jumped, self.spoof_xy = False, 0.0, False, None
        self.fakes, self.rej0 = 0, None  # false fixes sent; refusals counted before the first of them
        self.scan, self.plan, self.route, self.cost, self.odom = None, None, None, None, None
        self.new = set()
        self.health = {}
        self.mode, self.reason, self.t_mode = "", "", 0.0
        self.counts = dict.fromkeys(self.TOPICS, 0)
        self.rates, self.rate_t = {}, None
        self.rng = np.random.default_rng(1)
        self.end_t = None
        for name, typ in self.TOPICS.items():
            self.create_subscription(typ, name, lambda m, n=name: self.on_any(n, m), qos_profile_sensor_data)
        self.create_subscription(String, "/ariadne_odometry/health", lambda m: setattr(self, "health", json.loads(m.data)), 5)
        self.create_subscription(Path, "/plan", lambda m: self.on_path("plan", m), 5)
        self.create_subscription(Path, "/ariadne_return/route", lambda m: self.on_path("route", m), 5)
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", self.on_cost, 1)
        self.pub_fix = self.create_publisher(PointStamped, "/ariadne/fix", 10)
        self.create_timer(0.2, self.tick)
        self.create_timer(1.0, self.gnss)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ what the console shows
    def on_any(self, name, m):
        self.counts[name] += 1
        if name == "/scan":
            r = np.asarray(m.ranges, float)
            r = np.where(np.isfinite(r) & (r >= m.range_min) & (r <= m.range_max), r, 0.0)[::2]
            self.scan = (r * 100).astype(int).tolist()
            self.new.add("scan")
        elif name == "/odom":
            self.odom = m
        elif name == "/ariadne_return/mode":
            mode, _, why = m.data.partition(": ")
            if mode != self.mode:
                if self.mode:
                    self.event("mode", f"{mode}: {why}")
                self.t_mode = self.now()
            self.mode, self.reason = mode, why

    def on_path(self, key, m):
        p = [[round(q.pose.position.x, 2), round(q.pose.position.y, 2)] for q in m.poses]
        setattr(self, key, p[::8] + p[-1:] if key == "plan" else p)
        self.new.add(key)

    def on_cost(self, m):
        """Nav2's local costmap, halved in size, as one digit per cell, placed in the map frame."""
        e, o = self.rec.est, self.odom
        if e is None or o is None:
            return
        g = np.asarray(m.data, np.int16).reshape(m.info.height, m.info.width)
        h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
        g = g[:h, :w].reshape(h // 2, 2, w // 2, 2).max((1, 3))
        q = np.where(g >= 99, 3, np.where(g > 50, 2, np.where(g > 0, 1, 0)))
        ep, op = e.pose.pose, o.pose.pose
        a = yaw_of(ep.orientation) - yaw_of(op.orientation)
        dx, dy = m.info.origin.position.x - op.position.x, m.info.origin.position.y - op.position.y
        self.cost = {"x": round(ep.position.x + dx * math.cos(a) - dy * math.sin(a), 2),
                     "y": round(ep.position.y + dx * math.sin(a) + dy * math.cos(a), 2), "a": round(a, 3),
                     "n": w // 2, "res": round(m.info.resolution * 2, 3), "d": "".join(map(str, q.ravel()))}
        self.new.add("cost")

    def event(self, kind, text):
        self.events.append([round(self.now(), 1), kind, text])

    # ------------------------------------------------------------ buttons
    def act(self, what):
        if what not in ACTIONS:
            return False
        op = self.op
        if what == "cut" and op.link:
            op.link = False
            self.event("link", "Radio link cut")
        elif what == "restore" and not op.link:
            op.auto, op.link = False, True  # the operator takes over from standstill
            self.event("link", "Radio link restored")
        elif what == "spoof_on" and not self.spoof:
            self.spoof, self.spoof_t0, self.jumped = True, self.now(), False
            self.event("gnss", "Fake GNSS signal on")
        elif what == "spoof_off" and self.spoof:
            self.spoof, self.spoof_xy = False, None
            self.event("gnss", "Fake GNSS signal off")
        elif what in ("drive_in", "hold"):
            op.auto = what == "drive_in"
        elif what == "finish":
            self.end_t = self.now() + 1.0
        return True

    def drive(self, v, w):
        v, w = float(np.clip(v, -0.4, 0.6)), float(np.clip(w, -0.8, 0.8))
        self.op.auto = False
        self.op.manual = (v, w, self.now() + 0.6)  # dead-man: stops when the key is released

    def gnss(self):
        """Real fixes at the portal; once spoofing is on, one 40 m jump and then a slow walk-off (0.3 m/s)."""
        if self.op.truth is None:
            return
        here = self.op.truth[:2] - [SPAWN_X, 0.0]
        if self.spoof:
            fix = here + [0.0, 0.3 * (self.now() - self.spoof_t0) if self.jumped else 40.0]
            self.jumped = True
            self.fakes += 1
            if self.rej0 is None:
                self.rej0 = self.health.get("rejected_fixes", 0)
            self.spoof_xy = [round(float(v), 1) for v in fix]
        elif self.op.travelled < 4.0 and self.op.link:
            fix = here + self.rng.normal(0, 0.4, 2)
        else:
            return
        m = PointStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        m.point.x, m.point.y = float(fix[0]), float(fix[1])
        self.pub_fix.publish(m)

    def run_script(self, t):
        if not self.script:
            return
        s = self.script[0]
        if self.op.travelled >= s.get("at_m", 0) and ("in_mode" not in s or (
                self.mode == s["in_mode"] and t - self.t_mode >= s.get("after_s", 0))):
            self.script.pop(0)
            self.act(s["do"])

    def tick(self):
        t, e, tr = self.now(), self.rec.est, self.op.truth
        if e is None or tr is None:
            return
        self.run_script(t)
        if self.end_t and t > self.end_t and not self.rec.finished:
            self.log.close()
            self.rec.finish()
            return
        if self.log.closed:
            return
        if self.rate_t is None or t - self.rate_t >= 2.0:
            if self.rate_t is not None:
                self.rates = {k: round(v / (t - self.rate_t), 1) for k, v in self.counts.items()}
            self.counts, self.rate_t = dict.fromkeys(self.TOPICS, 0), t
        p, c = e.pose.pose, e.pose.covariance
        r = {"t": round(t, 2), "mode": self.mode, "why": self.reason, "link": self.op.link, "spoof": self.spoof,
             "auto": self.op.auto, "limit": self.limit,
             "est": [round(p.position.x, 3), round(p.position.y, 3), round(yaw_of(p.orientation), 3)],
             "cov": [round(c[0], 4), round(c[1], 4), round(c[7], 4)], "std": round(float(self.rec.std), 3),
             "true": [round(float(tr[0]) - SPAWN_X, 3), round(float(tr[1]), 3), round(float(tr[2]), 3)],
             "v": round(self.rec.truth.twist.twist.linear.x, 2), "sent": self.fakes,
             "rej": self.health.get("rejected_fixes", 0) - (self.rej0 or 0) if self.fakes else 0,
             "dist": self.health.get("distance_m", 0), "scans": self.health.get("scan_updates", 0),
             "stalled": self.health.get("stalled", False), "fake": self.spoof_xy, "hz": self.rates}
        for k in ("scan", "plan", "route", "cost"):
            if k in self.new:
                r[k] = getattr(self, k)
        self.new.clear()
        ev, self.events = self.events, []
        if ev:
            r["ev"] = ev
        s = json.dumps(r, separators=(",", ":"))
        self.log.write(s + "\n")
        with self.lock:
            for q in self.viewers:
                if q.qsize() < 50:
                    q.put(s)


class Cameras:
    """Latest JPEG of each camera for the console; every frame to disk if E2E_FRAMES is set.

    Reads the pictures from Gazebo's own transport. Through ROS most of the 6 MB HD pictures got lost on a busy
    computer, and they took time away from the robot's own messages. Nothing on the robot uses these cameras."""

    def __init__(self, out, demo):
        from gz.msgs10.image_pb2 import Image
        from gz.transport13 import Node as GzNode
        self.gz = GzNode()
        self.out, self.demo, self.save = out, demo, os.environ.get("E2E_FRAMES") == "1"
        self.jobs = queue.Queue(maxsize=60)
        self.dropped = 0
        for cam in ("cam_onboard", "cam_chase", "cam_hero"):
            if self.save:
                os.makedirs(f"{out}/frames/{cam}", exist_ok=True)
            self.gz.subscribe(Image, f"/{cam}", lambda m, c=cam: self.on_img(c, m))
        for _ in range(3):
            threading.Thread(target=self.work, daemon=True).start()

    def on_img(self, cam, m):
        try:
            self.jobs.put_nowait((cam, m))
        except queue.Full:
            self.dropped += 1

    def work(self):
        import io

        from PIL import Image as PI
        while True:
            cam, m = self.jobs.get()
            im = PI.fromarray(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3))
            if self.save:
                t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
                p = f"{self.out}/frames/{cam}/{t:09.2f}"
                im.save(p + ".part", "JPEG", quality=90)
                os.replace(p + ".part", p + ".jpg")  # never a half-written picture, even if the run ends now
            if self.demo.viewers:
                b = io.BytesIO()
                im.resize((960, 540), PI.BILINEAR).save(b, "JPEG", quality=75)
                self.demo.jpeg[cam] = (time.monotonic(), b.getvalue())


def serve(demo, port):
    FILES = {"/": ("console.html", "text/html"), "/console.js": ("console.js", "text/javascript"),
             "/console.css": ("console.css", "text/css")}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def local(self):  # only this computer, and only this page: other web sites cannot press the buttons
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host in (f"127.0.0.1:{port}", f"localhost:{port}") and origin in (None, f"http://{host}")

        def head(self, typ, code=200):
            self.send_response(code)
            self.send_header("Content-Type", typ)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_GET(self):
            if not self.local():
                return self.send_error(403)
            try:
                if self.path in FILES:
                    name, typ = FILES[self.path]
                    self.head(typ + "; charset=utf-8")
                    self.wfile.write(open(os.path.join(HERE, name), "rb").read())
                elif self.path == "/events":
                    self.stream()
                elif self.path.startswith("/cam/") and self.path[5:] in ("cam_onboard", "cam_chase", "cam_hero"):
                    self.camera(self.path[5:])
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def stream(self):
            self.head("text/event-stream")
            q = queue.Queue()
            with demo.lock:
                demo.viewers.append(q)
            try:
                while True:
                    try:
                        self.wfile.write(f"data: {q.get(timeout=5)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": waiting\n\n")
                    self.wfile.flush()
            finally:
                with demo.lock:
                    demo.viewers.remove(q)

        def camera(self, cam):
            self.head("multipart/x-mixed-replace; boundary=f")
            last = 0
            while True:
                t, b = demo.jpeg.get(cam, (0, b""))
                if t > last:
                    last = t
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(b), b))
                time.sleep(0.03)

        def do_POST(self):
            if not self.local():
                return self.send_error(403)
            try:
                d = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 1000)) or b"{}")
                if self.path == "/drive":
                    demo.drive(float(d["v"]), float(d["w"]))
                    ok = True
                else:
                    ok = self.path == "/do" and demo.act(d.get("do"))
            except (ValueError, KeyError, TypeError, AttributeError):
                ok = False
            self.head("application/json", 200 if ok else 400)
            self.wfile.write(b"{}")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"console: http://127.0.0.1:{port}", flush=True)


def main():
    out, timeout_s = sys.argv[1], float(sys.argv[-1])
    tunnel = json.load(open(f"{out}/tunnel.json"))
    script = json.loads(os.environ.get("DEMO_SCRIPT") or "[]")
    rclpy.init()
    op, rec = DemoOperator(tunnel), DemoRecorder(out, timeout_s)
    demo = Demo(out, op, rec, script, float(os.environ.get("DEMO_LIMIT", "3.0")))
    cams = Cameras(out, demo)
    if os.environ.get("DEMO_PORT") != "0":
        serve(demo, int(os.environ.get("DEMO_PORT", "8765")))
    ex = MultiThreadedExecutor(num_threads=4)
    for n in (op, rec, demo):
        ex.add_node(n)
    while rclpy.ok() and not STOP["flag"]:
        ex.spin_once(timeout_sec=0.1)
    for _ in range(50):  # let the camera threads write what they still hold
        if cams.jobs.empty():
            break
        time.sleep(0.1)
    print(f"camera frames dropped: {cams.dropped}", flush=True)
    os._exit(0)  # result.json is written; the web server and camera threads have nothing to save


if __name__ == "__main__":
    main()
