"""Write a Gazebo Harmonic world: a procedural tunnel (same generator as the benchmark) and a
small tracked-UGV stand-in (diff drive, noisy gyro, ground-truth odometry for scoring only).

    python3 make_world.py --seed 7 --env service_tunnel --length 70 --out /tmp/e2e
"""
import argparse, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ariadne.bench.environments import ENVIRONMENTS  # noqa: E402
from ariadne.render.world import make_tunnel  # noqa: E402
sys.path.insert(0, os.path.dirname(__file__))
from textures import make_textures, pbr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--env", default="service_tunnel")
ap.add_argument("--length", type=float, default=70.0)
ap.add_argument("--out", default="/tmp/e2e")
ap.add_argument("--lidar", action="store_true", help="2-D laser scanner on the robot (/scan)")
ap.add_argument("--bar", type=float, default=0.0,
                help="low bar across the floor this many metres in: the wheels spin against it, the laser sees over it")
ap.add_argument("--video", action="store_true", help="materials, lights, props and cameras for the demo video")
ap.add_argument("--hd", action="store_true", help="with --video: PBR concrete textures, 1280x720 cameras, hero camera")
ap.add_argument("--cam-hz", type=float, default=5.0, help="camera update rate")
ap.add_argument("--showcase", action="store_true", help="with --hd: lamp housings, cable trays, headlight shadows, "
                "1080p chase camera. Looks only: nothing is added at the laser's height or to the collision model")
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
if a.showcase:
    ambient = min(ambient, 0.10)
mat = lambda rgb: (f"<material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse>"  # noqa: E731
                   "<specular>0.05 0.05 0.05 1</specular></material>") if a.video else ""
rng = np.random.default_rng(a.seed)
TEX = None
if a.video and a.hd:
    TEX = make_textures(os.path.join(os.path.abspath(a.out), "tex"), a.seed, wall_rgb, floor_rgb,
                        wet=a.env in ("flooded_metro", "sewer_pipe"), soot=0.5 if a.env == "road_tunnel_fire" else 0.0)
PIECE = 2.5
def tiled(L, size_yz, tex, along="x"):
    """Visual elements splitting a long box into ~PIECE m pieces so the texture is not stretched."""
    k = max(1, int(round(L / PIECE))); pl = L / k
    return "".join(f"""<visual name="t{j}"><pose>{-L/2 + pl*(j+0.5):.3f} 0 0 0 0 0</pose><geometry><box><size>{pl+0.002:.3f} {size_yz[0]:.3f} {size_yz[1]:.3f}</size></box></geometry>{pbr(tex)}</visual>"""
                   for j in range(k))
boxes = []
for i, (x1, y1, x2, y2) in enumerate(walls):
    L = math.hypot(x2 - x1, y2 - y1) + 0.25
    yaw = math.atan2(y2 - y1, x2 - x1)
    f_ = rng.uniform(0.85, 1.1)
    shade = [min(1, max(0, v * f_)) for v in wall_rgb]
    boxes.append(f"""
    <model name="wall_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 1.25 0 0 {yaw:.4f}</pose>
      <link name="l"><collision name="c"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry></collision>
      {tiled(L, (0.25, 2.5), TEX["wall"]) if TEX else f'<visual name="v"><geometry><box><size>{L:.3f} 0.25 2.5</size></box></geometry>{mat(shade)}</visual>'}</link></model>""")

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
          <link name="l">{tiled(L, (w.width + 0.8, 0.1), TEX["ceil"]) if TEX else f'<visual name="v"><geometry><box><size>{L:.2f} {w.width + 0.8:.2f} 0.1</size></box></geometry>{mat([c * 0.7 for c in wall_rgb])}</visual>'}</link></model>""")
        if TEX:  # textured floor strip (the ground plane stays for collision)
            props.append(f"""<model name="floor_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 0.001 0 0 {math.atan2(y2-y1, x2-x1):.4f}</pose>
          <link name="l">{tiled(L, (w.width + 0.8, 0.002), TEX["floor"])}</link></model>""")
    total = s_acc[-1]
    if light_step:
        for k, sm in enumerate(np.arange(2, total, light_step)):
            (px, py), _ = at(sm, 0)
            props.append(f"""<light type="point" name="lamp_{k}"><pose>{px:.2f} {py:.2f} 2.3 0 0 0</pose><diffuse>1 0.95 0.85 1</diffuse>
              <specular>0.1 0.1 0.1 1</specular><attenuation><range>12</range><constant>0.3</constant><linear>0.08</linear><quadratic>0.01</quadratic></attenuation><cast_shadows>false</cast_shadows></light>""")
    half = w.width / 2
    if a.showcase:
        for i in range(len(cl) - 1):  # a round patch under each joint closes the gaps on the outside of bends
            x, y = cl[i + 1]
            props.append(f"""<model name="joint_{i}"><static>true</static><pose>{x:.3f} {y:.3f} -0.001 0 0 {math.atan2(*(cl[i+1]-cl[i])[::-1]):.4f}</pose>
          <link name="l"><visual name="v"><geometry><box><size>{w.width:.2f} {w.width + 0.8:.2f} 0.002</size></box></geometry>{pbr(TEX["floor"])}</visual></link></model>""")
        if light_step:
            for k, sm in enumerate(np.arange(2, total, light_step)):  # housings for the lamps above
                (px, py), hd = at(sm, 0)
                props.append(f"""<model name="housing_{k}"><static>true</static><pose>{px:.2f} {py:.2f} 2.45 0 0 {hd:.2f}</pose><link name="l">
              <visual name="b"><geometry><box><size>1.3 0.2 0.08</size></box></geometry>{mat([0.3, 0.31, 0.32])}</visual>
              <visual name="t"><pose>0 0 -0.05 0 0 0</pose><geometry><box><size>1.2 0.12 0.03</size></box></geometry><material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><emissive>1 0.96 0.86 1</emissive></material></visual></link></model>""")
        if a.env in ("service_tunnel", "flooded_metro"):  # cable trays, well above the laser (0.6 m)
            for side, zs in ((1, (1.75, 1.95)), (-1, (1.85,))):
                for k, sm in enumerate(np.arange(0.5, total - 1, 1.0)):
                    (px, py), hd = at(sm + 0.5, side * (half - 0.22))
                    for q, z in enumerate(zs):
                        col = [0.13, 0.14, 0.15] if q == 0 else [0.5, 0.2, 0.1]
                        props.append(f"""<model name="tray_{side}_{k}_{q}"><static>true</static><pose>{px:.2f} {py:.2f} {z} 0 1.5708 {hd:.3f}</pose>
              <link name="l"><visual name="v"><geometry><cylinder><radius>{0.045 if q == 0 else 0.03}</radius><length>1.06</length></cylinder></geometry>{mat(col)}</visual></link></model>""")
    if a.env in ("reactor_building", "earthquake_rubble", "mine_collapse"):  # debris along the walls
        for k, sm in enumerate(np.arange(4, total, 1.7)):
            side = rng.choice([-1, 1]); sz = rng.uniform(0.15, 0.45, 3)
            (px, py), hd = at(sm, side * (half - 0.25 - sz[1] / 2))
            col = [0.35, 0.33, 0.3] if a.env != "reactor_building" else [0.55, 0.5, 0.35]
            props.append(f"""<model name="debris_{k}"><static>true</static><pose>{px:.2f} {py:.2f} {sz[2]/2:.2f} 0 0 {hd + rng.uniform(-0.6, 0.6):.2f}</pose>
              <link name="l"><visual name="v"><geometry><box><size>{sz[0]:.2f} {sz[1]:.2f} {sz[2]:.2f}</size></box></geometry>{pbr(TEX["wall"], 0.95, 0.0, [c / max(wall_rgb) * 0.8 for c in col]) if TEX else mat(col)}</visual></link></model>""")
    if a.env == "reactor_building":  # cable trays and pipes on the walls
        for k, sm in enumerate(np.arange(0, total, 3.0)):
            (px, py), hd = at(sm + 1.5, half - 0.2)
            props.append(f"""<model name="pipe_{k}"><static>true</static><pose>{px:.2f} {py:.2f} 1.9 0 1.5708 {hd:.2f}</pose>
              <link name="l"><visual name="v"><geometry><cylinder><radius>0.08</radius><length>3.1</length></cylinder></geometry>{mat([0.8, 0.75, 0.2])}</visual></link></model>""")
    if a.env == "flooded_metro":  # standing water, and rails
        for i in range(len(cl) - 1):
            (x1, y1), (x2, y2) = cl[i], cl[i + 1]
            L = math.hypot(x2 - x1, y2 - y1) + (0.0 if a.showcase else 0.3)  # overlaps show as bright bands
            props.append(f"""<model name="water_{i}"><static>true</static><pose>{(x1+x2)/2:.3f} {(y1+y2)/2:.3f} 0.06 0 0 {math.atan2(y2-y1, x2-x1):.4f}</pose>
              <link name="l"><visual name="v"><geometry><box><size>{L:.2f} {w.width:.2f} 0.04</size></box></geometry>
              <material><ambient>0.1 0.25 0.35 1</ambient><diffuse>0.15 0.35 0.5 1</diffuse><specular>0.6 0.6 0.6 1</specular></material><transparency>0.35</transparency></visual></link></model>""")

robot = """
    <model name="ugv"><pose>1.0 0 0.12 0 0 0</pose>
      <link name="base_link"><inertial><mass>40</mass><inertia><ixx>1.5</ixx><iyy>2.0</iyy><izz>2.5</izz></inertia></inertial>
        <collision name="c"><geometry><box><size>0.7 0.5 0.2</size></box></geometry></collision>
ROBOT_VISUALS
        VIDEO_EXTRAS
        <sensor name="imu" type="imu"><always_on>1</always_on><update_rate>250</update_rate><topic>imu</topic>
          <imu><angular_velocity><z><noise type="gaussian"><mean>0</mean><stddev>0.0067</stddev>
            <bias_mean>0.0015</bias_mean><bias_stddev>0.0005</bias_stddev></noise></z>
            <y><noise type="gaussian"><mean>0</mean><stddev>0.0067</stddev><bias_mean>0.0015</bias_mean><bias_stddev>0.0005</bias_stddev></noise></y></angular_velocity>
            <linear_acceleration><x><noise type="gaussian"><mean>0</mean><stddev>0.45</stddev><bias_mean>0.05</bias_mean><bias_stddev>0.02</bias_stddev></noise></x></linear_acceleration></imu></sensor>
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

def _m(rgb, rough=0.6, metal=0.1, emissive=None):
    e = f"<emissive>{emissive[0]} {emissive[1]} {emissive[2]} 1</emissive>" if emissive else ""
    return (f"<material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse>"
            f"<specular>0.3 0.3 0.3 1</specular>{e}<pbr><metal><roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr></material>")
def _v(name, pose, geom, m):
    return f'<visual name="{name}"><pose>{pose}</pose><geometry>{geom}</geometry>{m}</visual>'
OLIVE, DARK, STEEL, RUBBER = (0.27, 0.31, 0.2), (0.08, 0.08, 0.09), (0.45, 0.46, 0.48), (0.04, 0.04, 0.04)
parts = [
    _v("hull", "0 0 0.02 0 0 0", "<box><size>0.72 0.44 0.18</size></box>", _m(OLIVE, 0.55, 0.2)),
    _v("glacis", "0.36 0 0.03 0 0.6 0", "<box><size>0.12 0.44 0.12</size></box>", _m(OLIVE, 0.55, 0.2)),
    _v("deck", "-0.05 0 0.125 0 0 0", "<box><size>0.5 0.36 0.03</size></box>", _m(DARK, 0.4, 0.5)),
    _v("payload", "-0.12 0 0.18 0 0 0", "<box><size>0.26 0.3 0.09</size></box>", _m((0.2, 0.22, 0.17), 0.6, 0.2)),
    _v("mast", "0.12 0 0.3 0 0 0", "<cylinder><radius>0.025</radius><length>0.32</length></cylinder>", _m(STEEL, 0.3, 0.8)),
    _v("lidar_base", "0.12 0 0.46 0 0 0", "<cylinder><radius>0.055</radius><length>0.03</length></cylinder>", _m(DARK, 0.3, 0.6)),
    _v("lidar_ring", "0.12 0 0.485 0 0 0", "<cylinder><radius>0.052</radius><length>0.02</length></cylinder>", _m((0.1, 0.12, 0.14), 0.1, 0.2, emissive=(0.0, 0.25, 0.35))),
    _v("lidar_cap", "0.12 0 0.505 0 0 0", "<cylinder><radius>0.055</radius><length>0.02</length></cylinder>", _m(DARK, 0.3, 0.6)),
    _v("stereo", "0.3 0 0.16 0 0 0", "<box><size>0.05 0.22 0.05</size></box>", _m(DARK, 0.3, 0.4)),
    _v("lens_l", "0.326 0.07 0.16 0 1.5708 0", "<cylinder><radius>0.014</radius><length>0.01</length></cylinder>", _m((0.02, 0.03, 0.05), 0.05, 0.9)),
    _v("lens_r", "0.326 -0.07 0.16 0 1.5708 0", "<cylinder><radius>0.014</radius><length>0.01</length></cylinder>", _m((0.02, 0.03, 0.05), 0.05, 0.9)),
    _v("thermal", "0.32 0 0.2 0 0 0", "<box><size>0.04 0.06 0.04</size></box>", _m((0.15, 0.12, 0.05), 0.4, 0.4)),
    _v("lamp_l", "0.37 0.17 0.06 0 1.5708 0", "<cylinder><radius>0.03</radius><length>0.02</length></cylinder>", _m((0.9, 0.9, 0.8), 0.1, 0.0, emissive=(1, 1, 0.9))),
    _v("lamp_r", "0.37 -0.17 0.06 0 1.5708 0", "<cylinder><radius>0.03</radius><length>0.02</length></cylinder>", _m((0.9, 0.9, 0.8), 0.1, 0.0, emissive=(1, 1, 0.9))),
    _v("beacon", "-0.25 0.12 0.2 0 0 0", "<cylinder><radius>0.025</radius><length>0.05</length></cylinder>", _m((1, 0.55, 0.05), 0.2, 0.0, emissive=(1, 0.5, 0.0))),
    _v("antenna", "-0.28 -0.14 0.35 0 0 0", "<cylinder><radius>0.006</radius><length>0.42</length></cylinder>", _m(DARK, 0.5, 0.2)),
]
for side, y in (("l", 0.29), ("r", -0.29)):
    parts.append(_v(f"track_{side}", f"0 {y} -0.02 0 0 0", "<box><size>0.66 0.13 0.2</size></box>", _m(RUBBER, 0.95, 0.0)))
    for j, x in enumerate((-0.33, 0.33)):
        parts.append(_v(f"sprocket_{side}{j}", f"{x} {y} -0.02 1.5708 0 0", "<cylinder><radius>0.1</radius><length>0.13</length></cylinder>", _m(RUBBER, 0.95, 0.0)))
        parts.append(_v(f"hub_{side}{j}", f"{x} {y + (0.066 if y > 0 else -0.066)} -0.02 1.5708 0 0", "<cylinder><radius>0.05</radius><length>0.01</length></cylinder>", _m(STEEL, 0.3, 0.8)))
    for j in range(11):  # tread grousers along the top and outside
        parts.append(_v(f"grouser_{side}{j}", f"{-0.3 + j * 0.06:.2f} {y} 0.085 0 0 0", "<box><size>0.02 0.135 0.012</size></box>", _m((0.07, 0.07, 0.07), 0.9, 0.0)))
    parts.append(_v(f"skirt_{side}", f"0 {y + (0.075 if y > 0 else -0.075)} 0.05 0 0 0", "<box><size>0.6 0.008 0.09</size></box>", _m(OLIVE, 0.55, 0.2)))
HD_ROBOT = "\n        ".join(parts)
SIMPLE_ROBOT = '        <visual name="v"><geometry><box><size>0.7 0.5 0.2</size></box></geometry>\n          <material><ambient>0.2 0.3 0.15 1</ambient><diffuse>0.25 0.35 0.18 1</diffuse></material></visual>\n        <visual name="track_l"><pose>0 0.3 -0.02 0 0 0</pose><geometry><box><size>0.8 0.12 0.22</size></box></geometry>\n          <material><ambient>0.05 0.05 0.05 1</ambient><diffuse>0.08 0.08 0.08 1</diffuse></material></visual>\n        <visual name="track_r"><pose>0 -0.3 -0.02 0 0 0</pose><geometry><box><size>0.8 0.12 0.22</size></box></geometry>\n          <material><ambient>0.05 0.05 0.05 1</ambient><diffuse>0.08 0.08 0.08 1</diffuse></material></visual>\n        <visual name="mast"><pose>0.15 0 0.3 0 0 0</pose><geometry><cylinder><radius>0.03</radius><length>0.4</length></cylinder></geometry></visual>\n        <visual name="head"><pose>0.2 0 0.5 0 0 0</pose><geometry><box><size>0.12 0.25 0.1</size></box></geometry>\n          <material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.2 0.2 0.2 1</diffuse></material></visual>\n'

W_, H_ = (1280, 720) if a.hd else (640, 360)
def _cam(name, pose, fov, W_=W_, H_=H_):
    return (f'<sensor name="{name}" type="camera"><pose>{pose}</pose><always_on>1</always_on><update_rate>{a.cam_hz}</update_rate><topic>{name}</topic>'
            f'<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{W_}</width><height>{H_}</height></image><clip><near>0.05</near><far>60</far></clip></camera></sensor>')
CAMS = _cam("cam_onboard", "0.36 0 0.24 0 0.04 0", 1.3) + _cam("cam_chase", "-1.9 0.35 1.15 0 0.3 -0.12", 1.25,
                                                                      *((1920, 1080) if a.showcase else (W_, H_)))
if a.hd:  # low front three-quarter hero shot looking back at the robot
    CAMS += _cam("cam_hero", "1.6 0.75 0.45 0 0.08 -2.72", 1.0)

extras = ""
if a.video:
    extras = """<light type="spot" name="headlight"><pose>0.35 0 0.45 0 0.15 0</pose><diffuse>1 1 0.95 1</diffuse><specular>0.2 0.2 0.2 1</specular>
          <attenuation><range>25</range><constant>0.2</constant><linear>0.04</linear><quadratic>0.004</quadratic></attenuation>
          <direction>1 0 -0.12</direction><spot><inner_angle>0.5</inner_angle><outer_angle>1.1</outer_angle><falloff>1</falloff></spot><cast_shadows>SHADOWS</cast_shadows></light>
        <light type="point" name="worklight"><pose>-0.8 0 1.2 0 0 0</pose><diffuse>0.6 0.6 0.6 1</diffuse><attenuation><range>4</range><constant>0.5</constant><linear>0.3</linear><quadratic>0.1</quadratic></attenuation><cast_shadows>false</cast_shadows></light>
        CAMERAS"""
    extras = extras.replace("CAMERAS", CAMS).replace("SHADOWS", "true" if a.showcase else "false")
if a.lidar:
    extras += """<sensor name="lidar" type="gpu_lidar"><pose>0.12 0 0.49 0 0 0</pose><topic>scan</topic><update_rate>10</update_rate>
          <always_on>1</always_on><lidar><scan><horizontal><samples>360</samples><resolution>1</resolution>
          <min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
          <range><min>0.3</min><max>12</max><resolution>0.01</resolution></range>
          <noise type="gaussian"><mean>0</mean><stddev>0.01</stddev></noise></lidar></sensor>"""
robot = robot.replace("VIDEO_EXTRAS", extras).replace("ROBOT_VISUALS", HD_ROBOT if (a.video and a.hd) else SIMPLE_ROBOT)
scene = ""
if a.lidar and not a.video:
    scene = """<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>"""
if a.video:
    scene = f"""<scene><ambient>{ambient} {ambient} {ambient} 1</ambient><background>0 0 0 1</background><shadows>{"true" if a.showcase else "false"}</shadows><grid>false</grid></scene>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>"""
floor_mat = mat([c * 0.15 for c in floor_rgb] if a.showcase else floor_rgb)
bar = ""
if a.bar:
    left = a.bar
    for p, q in zip(centre[:-1], centre[1:]):
        L = float(np.linalg.norm(q - p))
        if left <= L:
            break
        left -= L
    x, y = p + (q - p) * min(1.0, left / L)
    bar = f"""<model name="bar"><static>true</static><pose>{x:.3f} {y:.3f} 0.07 0 0 {math.atan2(*(q - p)[::-1]):.4f}</pose><link name="l">
    <collision name="c"><geometry><box><size>0.1 {w.width:.2f} 0.14</size></box></geometry></collision>
    <visual name="v"><geometry><box><size>0.1 {w.width:.2f} 0.14</size></box></geometry></visual></link></model>"""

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
  {bar}
  {robot}
</world></sdf>"""
open(os.path.join(a.out, "world.sdf"), "w").write(sdf)
json.dump({"centerline": centre.tolist(), "width": w.width, "seed": a.seed, "env": a.env, "spawn": [1.0, 0.0, 0.0]},
          open(os.path.join(a.out, "tunnel.json"), "w"))
print(f"wrote {a.out}/world.sdf: {len(boxes)} wall boxes, width {w.width:.2f} m")
