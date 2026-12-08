import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray


class YoloDetector(Node):

    def __init__(self):
        super().__init__('yolo_detector_node')

        self.publisher = self.create_publisher(
            Detection2DArray,
            '/detections',
            10
        )

        self.timer = self.create_timer(
            1.0,
            self.publish_detections
        )

        self.get_logger().info(
            'TMR | Nodo YOLO iniciado correctamente'
        )

    def publish_detections(self):
        msg = Detection2DArray()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'front_camera'

        self.publisher.publish(msg)

        self.get_logger().info(
            'Publicando detecciones de prueba'
        )


def main(args=None):
    rclpy.init(args=args)

    node = YoloDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
