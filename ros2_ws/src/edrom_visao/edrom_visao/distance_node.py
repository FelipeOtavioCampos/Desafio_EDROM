"""
distance_node: estima a distância (e o ângulo) até cada objeto detectado.

Assina:   /detections          (vision_msgs/Detection2DArray)
          /camera/camera_info  (sensor_msgs/CameraInfo) -> fx, fy, cx, cy
Publica:  /distances      (std_msgs/String, JSON com uma entrada por objeto)
          /ball_distance  (std_msgs/Float32, distância até a bola mais próxima, em metros)

Métodos:
  - "size":   pinhole, Z = f * tamanho_real / tamanho_em_pixels (bola pelo diâmetro,
              robô pela altura da caixa). É a profundidade ao longo do eixo da câmera.
  - "ground": usa a borda inferior da caixa e a altura/inclinação da câmera
              (só ativo se camera_height_m > 0). É a distância horizontal no chão.
"""
import json

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float32, String
from vision_msgs.msg import Detection2DArray

from edrom_visao import vision_core as vc


class DistanceNode(Node):
    def __init__(self):
        super().__init__("distance_node")
        self.declare_parameter("detections_topic", "/detections")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        self.declare_parameter("ball_diameter_m", 0.14)   # AJUSTE para a sua bola
        self.declare_parameter("robot_height_m", 0.50)    # AJUSTE para o seu robô
        self.declare_parameter("camera_height_m", 0.0)    # 0 = método "ground" desligado
        self.declare_parameter("camera_pitch_deg", 0.0)   # >0 = inclinada para baixo
        # Reserva caso o tópico camera_info não exista (>0 ativa): resolução e FOV da câmera
        self.declare_parameter("fallback_width", 0)
        self.declare_parameter("fallback_height", 0)
        self.declare_parameter("fallback_hfov_deg", 60.0)

        g = self.get_parameter
        self.ball_d = float(g("ball_diameter_m").value)
        self.robot_h = float(g("robot_height_m").value)
        self.cam_h = float(g("camera_height_m").value)
        self.pitch = float(g("camera_pitch_deg").value)
        self.K = None                                     # (fx, fy, cx, cy)
        fw, fh = int(g("fallback_width").value), int(g("fallback_height").value)
        if fw > 0 and fh > 0:
            f = vc.focal_de_fov(fw, float(g("fallback_hfov_deg").value))
            self.K = (f, f, fw / 2.0, fh / 2.0)
            self.get_logger().info(f"Intrínsecos de reserva: fx={f:.1f} ({fw}x{fh})")

        self.create_subscription(CameraInfo, g("camera_info_topic").value, self.on_info, 10)
        self.create_subscription(Detection2DArray, g("detections_topic").value, self.on_dets, 10)
        self.pub_all = self.create_publisher(String, "/distances", 10)
        self.pub_ball = self.create_publisher(Float32, "/ball_distance", 10)

    def on_info(self, msg):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_dets(self, msg):
        if self.K is None:
            self.get_logger().warn("Aguardando camera_info...", throttle_duration_sec=5.0)
            return
        fx, fy, cx, cy = self.K
        itens, bolas = [], []

        for d in msg.detections:
            if not d.results:
                continue
            nome = d.results[0].hypothesis.class_id
            u, v = vc.get_bbox_center(d.bbox)
            w, h = d.bbox.size_x, d.bbox.size_y

            por_tamanho = None
            if nome == "ball":
                por_tamanho = vc.dist_por_tamanho(fx, self.ball_d, (w + h) / 2.0)
            elif nome == "robot":
                por_tamanho = vc.dist_por_tamanho(fy, self.robot_h, h)
            no_chao = vc.dist_por_chao(v + h / 2.0, fy, cy, self.cam_h, self.pitch)

            item = {
                "class": nome,
                "score": round(float(d.results[0].hypothesis.score), 3),
                "bearing_deg": round(vc.azimute_deg(u, fx, cx), 2),
                "dist_size_m": None if por_tamanho is None else round(por_tamanho, 3),
                "dist_ground_m": None if no_chao is None else round(no_chao, 3),
            }
            itens.append(item)
            if nome == "ball":
                melhor = por_tamanho if por_tamanho is not None else no_chao
                if melhor is not None:
                    bolas.append(melhor)

        s = String()
        s.data = json.dumps(itens)
        self.pub_all.publish(s)
        if bolas:
            f = Float32()
            f.data = float(min(bolas))
            self.pub_ball.publish(f)
            self.get_logger().info(f"Bola a {f.data:.2f} m", throttle_duration_sec=1.0)


def main(args=None):
    rclpy.init(args=args)
    node = DistanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
