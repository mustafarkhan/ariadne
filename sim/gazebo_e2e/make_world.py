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
ap.add_argument("--video", action="store_true", help="materials, lights, props and two cameras for the demo video")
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

LOOK = {  # wall rgb, floor rgb, ambient, light spacing (0 = dark: headlights only)
    "service_tunnel": ((0.62, 0.62, 0.6), (0.35, 0.35, 0.35), 0.35, 8.0),
    "sewer_pipe": ((0.42, 0.38, 0.30), (0.22, 0.2, 0.15), 0.05, 0.0),
    "pipeline_culvert": ((0.45, 0.47, 0.5), (0.3, 0.3, 0.32), 0.05, 0.0),
    "mine_collapse": ((0.45, 0.33, 0.22), (0.3, 0.22, 0.15), 0.04, 0.0),
    "flooded_metro": ((0.55, 0.55, 0.52), (0.25, 0.25, 0.25), 0.05, 0.0),
    "reactor_building": ((0.7, 0.72, 0.68), (0.4, 0.42, 0.4), 0.06, 0.0),
    "earthquake_rubble": ((0.5, 0.48, 0.45), (0.35, 0.33, 0.3), 0.06, 0.0),
    "road_tunnel_fire": ((0.5, 0.5, 0.5), (0.2, 0.2, 0.2), 0.03, 0.0),
}
wall_rgb, floor_rgb, ambient, light_step = LOOK.get(a.env, LOOK["service_tunnel"])
mat = lambda rgb: (f"<material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse>"  # noqa: E731
                   "<specular>0.05 0.05 0.05 1</specular></material>") if a.video else ""
rng = np.random.default_rng(a.seed)
boxes = []
for i, (x1, y1, x2, y2) in enumerate(walls):
    L = math.hypot(x2 - x1, y2 - y1) + 0.25
    yaw = math.atan2(y2 - y1, x2 - x1)
    f_ = rng.uniform(0.85, 1.1)
    shade = [min(1, max(0, v * f_)) for v in wall_rgb]
    boxes.append(f"""
    <model name="wall_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 1.25 0 0 {yaw:.4f}</pose>
      <link name="l"><collision name="c"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry></collision>
      <visual name="v"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry>{mat(shade)}</visual></link></model>""")

props = []
if a.video:
    cl = centre
    seglen = np.linalg.norm(np.diff(cl, axis=0), axis=1)
    s_acc = np.r_[0, np.cumsum(seglen)]
    def at(sm, off):
        i = min(int(np.searchsorted(s_acc, sm)) - 1, len(cl) - 2); i = max(i, 0)
        t = (sm - s_acc[i]) / max(seglen[i], 1e-6)
        p = cl[i] + t * (cl[i + 1] - cl[i]); d = (cl[i + 1] - cl[i]) / max(seglen[i], 1e-6)
        n = np.array([-d[1], d[0]])
        return p + off * n, math.atan2(d[1], d[0])
    # ceiling
    for i in range(len(cl) - 1):
        (x1, y1), (x2, y2) = cl[i], cl[i + 1]
        L = math.hypot(x2 - x1, y2 - y1) + 0.3
        props.append(f"""<model name="roof_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 2.55 0 0 {math.atan2(y2-y1, x2-x1):.4f}</pose>
          <link name="l"><visual name="v"><geometry><box><size>{L:.2f} {w.width + 0.8:.2f} 0.1</size></box></geometry>{mat([c * 0.7 for c in wall_rgb])}</visual></link></model>""")
    total = s_acc[-1]
    if light_step:
        for k, sm in enumerate(np.arange(2, total, light_step)):
            (px, py), _ = at(sm, 0)
            props.append(f"""<light type="point" name="lamp_{k}"><pose>{px:.2f} {py:.2f} 2.3 0 0 0</pose><diffuse>1 0.95 0.85 1</diffuse>
              <specular>0.1 0.1 0.1 1</specular><attenuation><range>12</range><constant>0.3</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation><cast_shadows>false</cast_shadows></light>""")
    half = w.width / 2
    if a.env in ("reactor_building", "earthquake_rubble", "mine_collapse"):  # debris along the walls
        for k, sm in enumerate(np.arange(4, total, 1.7)):
            side = rng.choice([-1, 1]); sz = rng.uniform(0.15, 0.45, 3)
            (px, py), hd = at(sm, side * (half - 0.25 - sz[1] / 2))
            col = [0.35, 0.33, 0.3] if a.env != "reactor_building" else [0.55, 0.5, 0.35]
            props.append(f"""<model name="debris_{k}"><static>true</static><pose>{px:.2f} {py:.2f} {sz[2]/2:.2f} 0 0 {hd + rng.uniform(-0.6, 0.6):.2f}</pose>
              <link name="l"><visual name="v"><geometry><box><size>{sz[0]:.2f} {sz[1]:.2f} {sz[2]:.2f}</size></box></geometry>{mat(col)}</visual></link></model>""")
    if a.env == "reactor_building":  # cable trays and pipes on the walls
        for k, sm in enumerate(np.arange(0, total, 3.0)):
            (px, py), hd = at(sm + 1.5, half - 0.2)
            props.append(f"""<model name="pipe_{k}"><static>true</static><pose>{px:.2f} {py:.2f} 1.9 0 1.5708 {hd:.2f}</pose>
              <link name="l"><visual name="v"><geometry><cylinder><radius>0.08</radius><length>3.1</length></cylinder></geometry>{mat([0.8, 0.75, 0.2])}</visual></link></model>""")
    if a.env == "flooded_metro":  # standing water, and rails
        for i in range(len(cl) - 1):
            (x1, y1), (x2, y2) = cl[i], cl[i + 1]
            L = math.hypot(x2 - x1, y2 - y1) + 0.3
            props.append(f"""<model name="water_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 0.06 0 0 {math.atan2(y2-y1, x2-x1):.4f}</pose>
              <link name="l"><visual name="v"><geometry><box><size>{L:.2f} {w.width:.2f} 0.04</size></box></geometry>
              <material><ambient>0.1 0.25 0.35 1</ambient><diffuse>0.15 0.35 0.5 1</diffuse><specular>0.6 0.6 0.6 1</specular></material><transparency>0.35</transparency></visual></link></model>""")

robot = """
    <model name="ugv"><pose>1.0 0 0.12 0 0 0</pose>
      <link name="base_link"><inertial><mass>40</mass><inertia><ixx>1.5</ixx><iyy>2.0</iyy><izz>2.5</izz></inertia></inertial>
        <collision name="c"><geometry><box><size>0.7 0.5 0.2</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.7 0.5 0.2</size></box></geometry>
          <material><ambient>0.2 0.3 0.15 1</ambient><diffuse>0.25 0.35 0.18 1</diffuse></material></visual>
        <visual name="track_l"><pose>0 0.3 -0.02 0 0 0</pose><geometry><box><size>0.8 0.12 0.22</size></box></geometry>
          <material><ambient>0.05 0.05 0.05 1</ambient><diffuse>0.08 0.08 0.08 1</diffuse></material></visual>
        <visual name="track_r"><pose>0 -0.3 -0.02 0 0 0</pose><geometry><box><size>0.8 0.12 0.22</size></box></geometry>
          <material><ambient>0.05 0.05 0.05 1</ambient><diffuse>0.08 0.08 0.08 1</diffuse></material></visual>
        <visual name="mast"><pose>0.15 0 0.3 0 0 0</pose><geometry><cylinder><radius>0.03</radius><length>0.4</length></cylinder></geometry></visual>
        <visual name="head"><pose>0.2 0 0.5 0 0 0</pose><geometry><box><size>0.12 0.25 0.1</size></box></geometry>
          <material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.2 0.2 0.2 1</diffuse></material></visual>
        VIDEO_EXTRAS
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

extras = ""
if a.video:
    extras = """<light type="spot" name="headlight"><pose>0.35 0 0.45 0 0.15 0</pose><diffuse>1 1 0.95 1</diffuse><specular>0.2 0.2 0.2 1</specular>
          <attenuation><range>25</range><constant>0.2</constant><linear>0.04</linear><quadratic>0.004</quadratic></attenuation>
          <direction>1 0 -0.12</direction><spot><inner_angle>0.5</inner_angle><outer_angle>1.1</outer_angle><falloff>1</falloff></spot><cast_shadows>false</cast_shadows></light>
        <light type="point" name="worklight"><pose>-0.8 0 1.2 0 0 0</pose><diffuse>0.6 0.6 0.6 1</diffuse><attenuation><range>4</range><constant>0.5</constant><linear>0.3</linear><quadratic>0.1</quadratic></attenuation><cast_shadows>false</cast_shadows></light>
        <sensor name="cam_onboard" type="camera"><pose>0.26 0 0.5 0 0.05 0</pose><always_on>1</always_on><update_rate>5</update_rate><topic>cam_onboard</topic>
          <camera><horizontal_fov>1.3</horizontal_fov><image><width>640</width><height>360</height></image><clip><near>0.1</near><far>60</far></clip></camera></sensor>
        <sensor name="cam_chase" type="camera"><pose>-1.7 0 1.25 0 0.3 0</pose><always_on>1</always_on><update_rate>5</update_rate><topic>cam_chase</topic>
          <camera><horizontal_fov>1.4</horizontal_fov><image><width>640</width><height>360</height></image><clip><near>0.1</near><far>60</far></clip></camera></sensor>"""
robot = robot.replace("VIDEO_EXTRAS", extras)
scene = ""
if a.video:
    scene = f"""<scene><ambient>{ambient} {ambient} {ambient} 1</ambient><background>0 0 0 1</background><shadows>false</shadows><grid>false</grid></scene>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>"""
floor_mat = mat(floor_rgb)

sdf = f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="tunnel">
  <physics name="p" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  {scene}
  <model name="ground"><static>true</static><link name="l"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry>
    <surface><friction><ode><mu>0.9</mu><mu2>0.9</mu2></ode></friction></surface></collision>
    <visual name="v"><geometry><plane><normal>0 0 1</normal><size>2000 2000</size></plane></geometry>{floor_mat}</visual></link></model>
  {''.join(boxes)}
  {''.join(props)}
  {robot}
</world></sdf>"""
open(os.path.join(a.out, "world.sdf"), "w").write(sdf)
json.dump({"centerline": centre.tolist(), "width": w.width, "seed": a.seed, "env": a.env, "spawn": [1.0, 0.0, 0.0]},
          open(os.path.join(a.out, "tunnel.json"), "w"))
print(f"wrote {a.out}/world.sdf: {len(boxes)} wall boxes, width {w.width:.2f} m")
