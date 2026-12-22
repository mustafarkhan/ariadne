"""The Nav2 servers the return trip needs: planner, controller, recoveries, behaviour tree,
velocity smoother and collision monitor. Velocity goes controller -> smoother -> collision monitor -> /cmd_vel."""
import os

from launch import LaunchDescription
from launch_ros.actions import Node

PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nav2_params.yaml")
SERVERS = [
    ("nav2_controller", "controller_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_velocity_smoother", "velocity_smoother", [("cmd_vel", "cmd_vel_nav")]),
    ("nav2_collision_monitor", "collision_monitor", []),
    ("nav2_bt_navigator", "bt_navigator", []),
]


def generate_launch_description():
    sim = {"use_sim_time": True}
    nodes = [Node(package=p, executable=n, name=n, output="screen", parameters=[PARAMS, sim], remappings=r)
             for p, n, r in SERVERS]
    nodes.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                      name="lifecycle_manager_navigation", output="screen",
                      parameters=[sim, {"autostart": True, "bond_timeout": 10.0, "node_names": [n for _, n, _ in SERVERS]}]))
    return LaunchDescription(nodes)
