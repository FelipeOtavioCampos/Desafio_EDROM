"""Sobe a cadeia completa usando um VÍDEO como câmera (sem Gazebo).

ros2 launch edrom_visao video_pipeline.launch.py \
    video_path:=/caminho/video-teste.mp4 weights_path:=/caminho/weights.pt \
    rotate_deg:=180 width:=640 rqt:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    video = LaunchConfiguration("video_path")
    pesos = LaunchConfiguration("weights_path")
    loop = LaunchConfiguration("loop")
    rotate = LaunchConfiguration("rotate_deg")
    width = LaunchConfiguration("width")
    hfov = LaunchConfiguration("hfov_deg")
    rqt = LaunchConfiguration("rqt")

    return LaunchDescription([
        DeclareLaunchArgument("video_path", default_value=""),
        DeclareLaunchArgument("weights_path", default_value=""),
        DeclareLaunchArgument("loop", default_value="true"),
        DeclareLaunchArgument("rotate_deg", default_value="0",
                              description="gira o vídeo: 0, 90, 180 ou 270"),
        DeclareLaunchArgument("width", default_value="0",
                              description="largura de saída em px (0 = original)"),
        DeclareLaunchArgument("hfov_deg", default_value="60.0",
                              description="campo de visão horizontal estimado"),
        DeclareLaunchArgument("rqt", default_value="false",
                              description="abre o rqt_image_view"),

        Node(package="edrom_visao", executable="video_publisher_node", output="screen",
             parameters=[{"video_path": video,
                          "loop": ParameterValue(loop, value_type=bool),
                          "rotate_deg": ParameterValue(rotate, value_type=int),
                          "width": ParameterValue(width, value_type=int),
                          "hfov_deg": ParameterValue(hfov, value_type=float)}]),
        Node(package="edrom_visao", executable="detector_node", output="screen",
             parameters=[{"weights_path": pesos}]),
        Node(package="edrom_visao", executable="segmentation_node", output="screen"),
        Node(package="edrom_visao", executable="distance_node", output="screen"),
        Node(package="rqt_image_view", executable="rqt_image_view",
             arguments=["/segmentation/image"], condition=IfCondition(rqt)),
    ])
