# edrom_visao

Pacote ROS 2 (ament_python) do Desafio EDROM - Visão: detecção (RF-DETR),
segmentação (HSV) e medição de distância.

## Instalação
```bash
cd ~/ros2_ws/src && unzip /caminho/edrom_visao.zip
cd ~/Documentos/"Desafio Individual" && source .venv_ros/bin/activate   # venv com rfdetr
source /opt/ros/jazzy/setup.bash
pip install "setuptools<80"          # exigência do colcon
cd ~/ros2_ws
colcon build --packages-select edrom_visao --symlink-install
source install/setup.bash
```
IMPORTANTE: compile com o venv ATIVO. O `ros2 run` usa o Python do shebang do
script, e é assim que ele enxerga rfdetr/torch.

## Teste com vídeo (sem Gazebo)
```bash
ros2 launch edrom_visao video_pipeline.launch.py \
  video_path:=/caminho/video-teste.mp4 weights_path:=/caminho/weights.pt rotate_deg:=180 rqt:=true
```

## Tópicos
| Tópico | Tipo | Quem publica |
|---|---|---|
| /camera/image_raw | sensor_msgs/Image | video_publisher_node ou Gazebo |
| /camera/camera_info | sensor_msgs/CameraInfo | idem |
| /detections | vision_msgs/Detection2DArray | detector_node |
| /segmentation/image | sensor_msgs/Image | segmentation_node |
| /segmentation/lines_mask | sensor_msgs/Image (mono8) | segmentation_node |
| /distances | std_msgs/String (JSON) | distance_node |
| /ball_distance | std_msgs/Float32 | distance_node |

## Depuração
```bash
ros2 topic hz /camera/image_raw
ros2 topic echo /distances
ros2 param set /distance_node ball_diameter_m 0.22
```

## Simulação (Gazebo Harmonic)
```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-teleop-twist-keyboard
ros2 launch edrom_visao sim.launch.py weights_path:=/caminho/weights.pt rqt:=true
ros2 run teleop_twist_keyboard teleop_twist_keyboard      # outro terminal: mover o robô
```
Mundo: `worlds/campo_edrom.sdf` (campo 9x6 m, traves, bola de 14 cm, robô humanoide de 0,45 m com câmera a 0,40 m,
inclinada 8,6°). Comandos de velocidade em `/cmd_vel`; imagem em `/camera/image_raw`.
Se a imagem não chegar ao ROS, confira os nomes com `gz topic -l`.
