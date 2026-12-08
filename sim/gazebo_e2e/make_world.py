"""Write a Gazebo Harmonic world: a procedural tunnel (same generator as the benchmark) and a
small tracked-UGV stand-in (diff drive, noisy gyro, ground-truth odometry for scoring only).

    python3 make_world.py --seed 7 --env service_tunnel --length 70 --out /tmp/e2e
"""
import argparse, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ariadne.bench.environments import ENVIRONMENTS  # noqa: E402
from ariadne.render.world import make_tunnel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--env", default="service_tunnel")
ap.add_argument("--length", type=float, default=70.0)
ap.add_argument("--out", default="/tmp/e2e")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

w = make_tunnel(a.seed, length_m=a.length, **ENVIRONMENTS[a.env].world)
# put the portal at the origin, tunnel heading +x, so map and world frames share a yaw
c0 = w.centerline[0]
h = math.atan2(*(w.centerline[1] - c0)[::-1])
R = np.array([[math.cos(-h), -math.sin(-h)], [math.sin(-h), math.cos(-h)]])
tf = lambda p: (R @ (np.asarray(p) - c0).T).T  # noqa: E731
walls = np.hstack([tf(w.walls[:, :2]), tf(w.walls[:, 2:])])
centre = tf(w.centerline)

boxes = []
for i, (x1, y1, x2, y2) in enumerate(walls):
    L = math.hypot(x2 - x1, y2 - y1) + 0.25
    yaw = math.atan2(y2 - y1, x2 - x1)
    boxes.append(f"""
    <model name="wall_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 1.25 0 0 {yaw:.4f}</pose>
      <link name="l"><collision name="c"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry></collision>
      <visual name="v"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry></visual></link></model>""")

robot = """
    <model name="ugv"><pose>1.0 0 0.12 0 0 0</pose>
      <link name="base_link"><inertial><mass>40</mass><inertia><ixx>1.5</ixx><iyy>2.0</iyy><izz>2.5</izz></inertia></inertial>
        <collision name="c"><geometry><box><size>0.7 0.5 0.2</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.7 0.5 0.2</size></box></geometry></visual>
        <sensor name="imu" type="imu"><always_on>1</always_on><update_rate>50</update_rate><topic>imu</topic>
          <imu><angular_velocity><z><noise type="gaussian"><mean>0</mean><stddev>0.003</stddev>
            <bias_mean>0.0015</bias_mean><bias_stddev>0.0005</bias_stddev></noise></z></angular_velocity></imu></sensor>
      </link>
      <link name="left"><pose>0 0.3 -0.02 -1.5707 0 0</pose><inertial><mass>2</mass><inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.02</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>0.1</radius><length>0.08</length></cylinder></geometry></collision></link>
      <link name="right"><pose>0 -0.3 -0.02 -1.5707 0 0</pose><inertial><mass>2</mass><inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.02</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>0.1</radius><length>0.08</length></cylinder></geometry></collision></link>
      <link name="caster_f"><pose>0.3 0 -0.07 0 0 0</pose><inertial><mass>0.5</mass><inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>
        <collision name="c"><geometry><sphere><radius>0.05</radius></sphere></geometry><surface><friction><ode><mu>0.01</mu><mu2>0.01</mu2></ode></friction></surface></collision></link>
      <link name="caster_b"><pose>-0.3 0 -0.07 0 0 0</pose><inertial><mass>0.5</mass><inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>
        <collision name="c"><geometry><sphere><radius>0.05</radius></sphere></geometry><surface><friction><ode><mu>0.01</mu><mu2>0.01</mu2></ode></friction></surface></collision></link>
      <joint name="jl" type="revolute"><parent>base_link</parent><child>left</child><axis><xyz>0 0 1</xyz></axis></joint>
      <joint name="jr" type="revolute"><parent>base_link</parent><child>right</child><axis><xyz>0 0 1</xyz></axis></joint>
      <joint name="jcf" type="ball"><parent>base_link</parent><child>caster_f</child></joint>
      <joint name="jcb" type="ball"><parent>base_link</parent><child>caster_b</child></joint>
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>jl</left_joint><right_joint>jr</right_joint><wheel_separation>0.6</wheel_separation>
        <wheel_radius>0.102</wheel_radius><topic>cmd_vel</topic><odom_topic>odom</odom_topic>
        <frame_id>odom</frame_id><child_frame_id>base_footprint</child_frame_id><odom_publish_frequency>50</odom_publish_frequency>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_topic>truth</odom_topic><odom_frame>world</odom_frame><robot_base_frame>ugv</robot_base_frame>
        <dimensions>2</dimensions><odom_publish_frequency>20</odom_publish_frequency>
      </plugin>
    </model>"""
# note: wheel_radius 0.102 vs true 0.100 = 2 % scale error, like worn tracks

sdf = f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="tunnel">
  <physics name="p" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <model name="ground"><static>true</static><link name="l"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry>
    <surface><friction><ode><mu>0.9</mu><mu2>0.9</mu2></ode></friction></surface></collision></link></model>
  {''.join(boxes)}
  {robot}
</world></sdf>"""
open(os.path.join(a.out, "world.sdf"), "w").write(sdf)
json.dump({"centerline": centre.tolist(), "width": w.width, "seed": a.seed, "env": a.env, "spawn": [1.0, 0.0, 0.0]},
          open(os.path.join(a.out, "tunnel.json"), "w"))
print(f"wrote {a.out}/world.sdf: {len(boxes)} wall boxes, width {w.width:.2f} m")
