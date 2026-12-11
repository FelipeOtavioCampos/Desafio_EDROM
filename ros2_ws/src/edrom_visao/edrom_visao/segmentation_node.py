"""
segmentation_node: segmenta linhas (HSV) e objetos (dentro das caixas) e desenha tudo.

Assina:   /camera/image_raw e /detections (sincronizados pelo timestamp)
Publica:  /segmentation/image       (bgr8, caixas + máscaras sobrepostas)
          /segmentation/lines_mask  (mono8, máscara binária das linhas)
"""
import time

import message_filters
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from edrom_visao import vision_core as vc


class SegmentationNode(Node):
    def __init__(self):
        super().__init__("segmentation_node")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("detections_topic", "/detections")
        self.declare_parameter("queue_size", 60)
        self.declare_parameter("slop", 0.03)     # tolerância (s) para casar imagem e detecção

        qos_img = QoSProfile(depth=int(self.get_parameter("queue_size").value),
                             reliability=ReliabilityPolicy.BEST_EFFORT)
        qos_det = QoSProfile(depth=10)
        sub_img = message_filters.Subscriber(
            self, Image, self.get_parameter("image_topic").value, qos_profile=qos_img)
        sub_det = message_filters.Subscriber(
            self, Detection2DArray, self.get_parameter("detections_topic").value, qos_profile=qos_det)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [sub_img, sub_det],
            queue_size=int(self.get_parameter("queue_size").value),
            slop=float(self.get_parameter("slop").value))
        self.sync.registerCallback(self.on_pair)

        self.pub_img = self.create_publisher(Image, "/segmentation/image", 10)
        self.pub_mask = self.create_publisher(Image, "/segmentation/lines_mask", 10)
        self.fps = 0.0

    @staticmethod
    def _para_tuplas(det_array):
        """Detection2DArray -> lista de (classe, confiança, (x1, y1, x2, y2))."""
        saida = []
        for d in det_array.detections:
            if not d.results:
                continue
            cx, cy = vc.get_bbox_center(d.bbox)
            w, h = d.bbox.size_x, d.bbox.size_y
            hip = d.results[0].hypothesis
            saida.append((hip.class_id, float(hip.score),
                          (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)))
        return saida

    def on_pair(self, img_msg, det_msg):
        t0 = time.perf_counter()
        try:
            frame = vc.imgmsg_to_bgr(img_msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return

        mask_l, retas, objetos, mascaras = vc.segmentar_frame(frame, self._para_tuplas(det_msg))
        dt = time.perf_counter() - t0
        self.fps = (1.0 / dt) if self.fps == 0 else 0.9 * self.fps + 0.1 * (1.0 / dt)
        vis = vc.desenhar(frame, mask_l, retas, objetos, mascaras, self.fps)

        out = Image()
        out.header = img_msg.header
        self.pub_img.publish(vc.preencher_imgmsg(out, vis, "bgr8"))
        m = Image()
        m.header = img_msg.header
        self.pub_mask.publish(vc.preencher_imgmsg(m, mask_l, "mono8"))


def main(args=None):
    rclpy.init(args=args)
    node = SegmentationNode()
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
