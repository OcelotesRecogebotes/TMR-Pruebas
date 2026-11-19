
import json
import math
import socket
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class WifiReceiver(Node):

    def __init__(self):
        super().__init__('wifi_teleop_receiver')

        self.publisher = self.create_publisher(
            Twist, '/cmd_vel_manual', 10
        )

        self.sock = socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM
        )
        self.sock.bind(('0.0.0.0', 5005))
        self.sock.setblocking(False)

        self.last_packet = None
        self.command = Twist()
        self.timeout = 0.3

        self.timer = self.create_timer(
            0.05, self.update
        )

        self.get_logger().info(
            'Receptor PS4 iniciado en UDP 5005'
        )

    def update(self):
        while True:
            try:
                data, address = self.sock.recvfrom(1024)
            except BlockingIOError:
                break

            try:
                msg = json.loads(data.decode('utf-8'))

                linear = float(msg['linear'])
                angular = float(msg['angular'])
                enabled = msg['enabled']

                if type(enabled) is not bool:
                    continue

                if not (
                    math.isfinite(linear)
                    and math.isfinite(angular)
                ):
                    continue

                self.command = Twist()

                if enabled:
                    self.command.linear.x = max(
                        -0.20, min(0.20, linear)
                    )
                    self.command.angular.z = max(
                        -0.50, min(0.50, angular)
                    )

                self.last_packet = time.monotonic()

            except (ValueError, KeyError, TypeError,
                    UnicodeDecodeError):
                continue

        output = Twist()

        if self.last_packet is not None:
            if time.monotonic() - self.last_packet < self.timeout:
                output = self.command

        self.publisher.publish(output)

    def destroy_node(self):
        self.sock.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WifiReceiver()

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