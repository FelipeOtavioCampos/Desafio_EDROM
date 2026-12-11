"""Sobe o Gazebo com o mundo do desafio, a ponte ROS 2 e a cadeia de visão.

ros2 launch edrom_visao sim.launch.py weights_path:=/caminho/weights.pt rqt:=true

Para mover o robô (outro terminal):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
Se o Gazebo já estiver aberto à parte, use gz:=false.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, TextSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("edrom_visao")
    mundo_padrao = os.path.join(share, "worlds", "campo_edrom.sdf")

    pesos = LaunchConfiguration("weights_path")
    mundo = LaunchConfiguration("world")
    rqt = LaunchConfiguration("rqt")
    gz = LaunchConfiguration("gz")

    gz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": [TextSubstitution(text="-r "), mundo]}.items(),
        condition=IfCondition(gz))

    return LaunchDescription([
        DeclareLaunchArgument("weights_path", default_value=""),
        DeclareLaunchArgument("world", default_value=mundo_padrao),
        DeclareLaunchArgument("rqt", default_value="false"),
        DeclareLaunchArgument("gz", default_value="true", description="inicia o Gazebo"),

        gz_launch,

        # '[' = Gazebo -> ROS ;  ']' = ROS -> Gazebo. Confira os nomes com `gz topic -l`.
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             arguments=[
                 "/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                 "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                 "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
             ]),
        Node(package="edrom_visao", executable="detector_node", output="screen",
             parameters=[{"weights_path": pesos}]),
        Node(package="edrom_visao", executable="segmentation_node", output="screen"),
        # Valores do mundo: câmera a 0,40 m (cabeça do humanoide), inclinada 0,15 rad (8,6°), 640x480, FOV 1,047 rad.
        Node(package="edrom_visao", executable="distance_node", output="screen",
             parameters=[{"ball_diameter_m": 0.14,
                          "robot_height_m": 0.45,   # altura do humanoide (antenas não contam)
                          "camera_height_m": 0.40,
                          "camera_pitch_deg": 8.594,
                          "fallback_width": 640,
                          "fallback_height": 480,
                          "fallback_hfov_deg": 60.0}]),
        Node(package="rqt_image_view", executable="rqt_image_view",
             arguments=["/segmentation/image"], condition=IfCondition(rqt)),
    ])
