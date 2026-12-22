"""Replay recorded /odom, /imu, /scan and /truth through the odometry core and score it against the truth.

Same sensor data, different settings: this separates the effect of a change from run-to-run variation.
Record with ``ros2 bag record /odom /imu /scan /truth``; needs a sourced ROS 2 environment.

    python scripts/replay_bag.py <bag_dir>... [--off] [--set key_dist_m=0.5 min_information=0.01]
"""
import argparse
import math

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message

from ariadne import se2
from ariadne.odometry import OdometryConfig, OdometryCore
from ariadne.scan_match import ScanMatchConfig, scan_to_points

LASER_X = 0.12  # m ahead of the base, as in sim/gazebo_e2e/make_world.py


def read(path):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=path), ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    out = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        m = deserialize_message(data, types[topic])
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if topic == "/imu":
            out.append((topic, s, (m.angular_velocity.z, m.linear_acceleration.x, m.angular_velocity.y)))
        elif topic == "/scan":
            r = np.asarray(m.ranges, float)
            r[(r < m.range_min) | (r > m.range_max)] = np.inf
            out.append((topic, s, (r, m.angle_min + m.angle_increment * np.arange(len(r)))))
        else:
            p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
            out.append((topic, s, (np.array([p.x, p.y, yaw]), v.linear.x, v.angular.z)))
    return out


def replay(msgs, cfg, matching, scan=True):
    """Rows of time, distance driven, x and y error, yaw error, std, NEES."""
    core, now, start, truth, driven, rows = OdometryCore(cfg, matching=matching), 0.0, None, None, 0.0, []
    for topic, s, d in msgs:
        now = max(now, s)
        if topic == "/odom":
            core.on_wheel(now, d[1], d[2])
        elif topic == "/imu":
            core.on_imu(now, s, *d)
        elif topic == "/scan":
            r, a = d
            core.on_scan(s, r, a, scan_to_points(r, a) + [LASER_X, 0.0] if scan else None)
        else:
            start = d[0] if start is None else start
            rel = se2.between(start, d[0])
            driven += 0.0 if truth is None else math.dist(rel[:2], truth[:2])
            truth = rel
            e = core.ekf.pose - rel
            nees = float(e[:2] @ np.linalg.solve(core.ekf.P[:2, :2], e[:2]))
            rows.append((s, driven, e[0], e[1], float(se2.wrap(e[2])), core.ekf.position_std, nees))
    return np.array(rows), core


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--off", action="store_true", help="scan for stall detection only")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    cfg, matching = OdometryConfig(), ScanMatchConfig()
    for kv in a.set:
        k, v = kv.split("=")
        setattr(cfg if hasattr(cfg, k) else matching, k, type(getattr(cfg if hasattr(cfg, k) else matching, k))(float(v)))
    for b in a.bags:
        rows, core = replay(read(b), cfg, matching, not a.off)
        err = np.hypot(rows[:, 2], rows[:, 3])
        far = int(np.argmax(rows[:, 1] >= rows[-1, 1] / 2))
        print(f"{b.rstrip('/').split('/')[-1]:14s} halfway {err[far]:.2f} m, end {err[-1]:.2f} m, worst {err.max():.2f} m, "
              f"yaw {math.degrees(np.abs(rows[:, 4]).max()):.1f} deg, std {rows[far, 5]:.2f}, "
              f"NEES above 5.99 for {100 * np.mean(rows[:, 6] > 5.99):.0f} % | "
              f"{core.slip.events} wheel slips felt, {core.scan_updates} updates, {core.scan_slips} slips, {core.scan_rejected} rejected")


if __name__ == "__main__":
    main()
