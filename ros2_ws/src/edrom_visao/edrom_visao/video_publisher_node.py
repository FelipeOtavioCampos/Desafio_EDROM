"""
video_publisher_node: lê um vídeo e o publica como se fosse uma câmera.

Publica:  /camera/image_raw   (sensor_msgs/Image, bgr8)
          /camera/camera_info (sensor_msgs/CameraInfo, parâmetros intrínsecos)
Serve para testar toda a cadeia (detecção -> segmentação -> distância) sem o Gazebo.
"""
import math

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from edrom_visao import vision_core as vc


class VideoPublisherNode(Node):
    def __init__(self):
        super().__init__("video_publisher_node")
        self.declare_parameter("video_path", "")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("info_topic", "/camera/camera_info")
        self.declare_parameter("frame_id", "camera_optical_frame")
        self.declare_parameter("fps", 0.0)          # 0 = usa o FPS do vídeo
        self.declare_parameter("loop", True)
        self.declare_parameter("rotate_deg", 0)     # 0, 90, 180 ou 270 (horário)
        self.declare_parameter("width", 0)          # 0 = tamanho original
        self.declare_parameter("hfov_deg", 60.0)    # campo de visão estimado da câmera

        caminho = self.get_parameter("video_path").value
        if not caminho:
            raise RuntimeError("Informe o parâmetro video_path.")
        self.cap = cv2.VideoCapture(caminho)
        if not self.cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir o vídeo: {caminho}")

        fps = float(self.get_parameter("fps").value) or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.loop = bool(self.get_parameter("loop").value)
        self.rotate = int(self.get_parameter("rotate_deg").value)
        self.width_out = int(self.get_parameter("width").value)
        self.hfov = float(self.get_parameter("hfov_deg").value)
        self.frame_id = self.get_parameter("frame_id").value

        self.pub_img = self.create_publisher(Image, self.get_parameter("image_topic").value, 10)
        self.pub_info = self.create_publisher(CameraInfo, self.get_parameter("info_topic").value, 10)
        self.timer = self.create_timer(1.0 / fps, self.tick)
        self.get_logger().info(f"Publicando {caminho} a {fps:.1f} FPS")

    def _rotacionar(self, frame):
        rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
               270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(self.rotate)
        return cv2.rotate(frame, rot) if rot is not None else frame

    def _camera_info(self, stamp, w, h):
        f = vc.focal_de_fov(w, self.hfov)
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self.frame_id
        info.width, info.height = w, h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, w / 2.0, 0.0, 0.0, f, h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return
            self.get_logger().info("Fim do vídeo.")
            self.timer.cancel()
            return

        frame = self._rotacionar(frame)
        if self.width_out > 0 and frame.shape[1] != self.width_out:
            esc = self.width_out / frame.shape[1]
            frame = cv2.resize(frame, (self.width_out, int(round(frame.shape[0] * esc))))

        stamp = self.get_clock().now().to_msg()
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        vc.preencher_imgmsg(msg, frame, "bgr8")
        h, w = frame.shape[:2]
        self.pub_info.publish(self._camera_info(stamp, w, h))
        self.pub_img.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VideoPublisherNode()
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
