"""Ariadne odometry (+ optional link-loss return).

ros2 launch ariadne_ros ariadne.launch.py vo_checkpoint:=/path/vo.pt return:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("ariadne_ros"), "config", "ariadne.yaml")
    sim = {"use_sim_time": LaunchConfiguration("use_sim_time")}
    return LaunchDescription([
        DeclareLaunchArgument("vo_checkpoint", default_value=""),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("return", default_value="false", description="run the link-loss return supervisor"),
        DeclareLaunchArgument("world_offset_x", default_value="0.0"),
        DeclareLaunchArgument("world_offset_y", default_value="0.0"),
        Node(package="ariadne_ros", executable="odometry", name="ariadne_odometry", output="screen",
             parameters=[cfg, sim, {"vo_checkpoint": LaunchConfiguration("vo_checkpoint"),
                                    "world_offset_x": LaunchConfiguration("world_offset_x"),
                                    "world_offset_y": LaunchConfiguration("world_offset_y")}]),
        Node(package="ariadne_ros", executable="link_return", name="ariadne_return", output="screen",
             parameters=[cfg, sim], condition=IfCondition(LaunchConfiguration("return"))),
    ])
