import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TmrStatus(Node):

    def __init__(self):
        super().__init__('tmr_status')

        self.publisher = self.create_publisher(
            String,
            'tmr/status',
            10
        )

        self.timer = self.create_timer(
            1.0,
            self.publish_status
        )

        self.get_logger().info('Sistema TMR iniciado')

    def publish_status(self):
        msg = String()
        msg.data = 'TMR: sistema ROS 2 activo'
        self.publisher.publish(msg)
        self.get_logger().info(msg.data)


def main(args=None):
    rclpy.init(args=args)
    node = TmrStatus()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
