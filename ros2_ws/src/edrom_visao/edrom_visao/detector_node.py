"""
detector_node: roda o RF-DETR em cada imagem e publica as detecções.

Assina:   /camera/image_raw  (sensor_msgs/Image)
Publica:  /detections        (vision_msgs/Detection2DArray)
O header de cada detecção é o mesmo da imagem, o que permite casá-las depois.
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from edrom_visao import vision_core as vc


class DetectorNode(Node):
    def __init__(self):
        super().__init__("detector_node")
        self.declare_parameter("weights_path", "")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("detections_topic", "/detections")
        self.declare_parameter("threshold", -1.0)            # <0: limiares por classe
        self.declare_parameter("publish_line_detections", False)

        pesos = self.get_parameter("weights_path").value
        limiar = float(self.get_parameter("threshold").value)
        self.publish_lines = bool(self.get_parameter("publish_line_detections").value)

        if not pesos:
            self.get_logger().warn("weights_path vazio: o nó roda SEM modelo (sem detecções).")
        # O modelo é carregado UMA vez, aqui no construtor (nunca dentro do callback).
        self.detector = vc.Detector(pesos or None, None if limiar < 0 else limiar)

        # depth=1 + best effort: se a inferência é mais lenta que a câmera, os quadros
        # antigos são descartados em vez de acumular atraso.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, self.get_parameter("image_topic").value, self.on_image, qos)
        self.pub = self.create_publisher(Detection2DArray, self.get_parameter("detections_topic").value, 10)
        self.fps = 0.0

    def on_image(self, msg):
        try:
            frame = vc.imgmsg_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return

        t0 = time.perf_counter()
        dets = self.detector(frame)
        dt = time.perf_counter() - t0
        self.fps = (1.0 / dt) if self.fps == 0 else 0.9 * self.fps + 0.1 * (1.0 / dt)

        out = Detection2DArray()
        out.header = msg.header
        for nome, conf, (x1, y1, x2, y2) in dets:
            if nome == "line" and not self.publish_lines:
                continue
            d = Detection2D()
            d.header = msg.header
            vc.set_bbox_center(d.bbox, (x1 + x2) / 2.0, (y1 + y2) / 2.0)
            d.bbox.size_x = float(x2 - x1)
            d.bbox.size_y = float(y2 - y1)
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = nome
            h.hypothesis.score = float(conf)
            d.results.append(h)
            out.detections.append(d)
        self.pub.publish(out)
        self.get_logger().info(
            f"{len(out.detections)} detecções | inferência {dt * 1000:.0f} ms ({self.fps:.1f} FPS)",
            throttle_duration_sec=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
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
