
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32, String


class TmrBase(Node):

    def __init__(self):
        super().__init__('tmr_base_controller')

        # Parametros del robot
        self.declare_parameter('track_center_distance', 0.41)
        self.declare_parameter('max_track_speed', 0.50)
        self.declare_parameter('max_acceleration', 0.30)
        self.declare_parameter('command_timeout', 0.50)

        self.track_distance = float(
            self.get_parameter('track_center_distance').value
        )
        self.max_speed = float(
            self.get_parameter('max_track_speed').value
        )
        self.max_acceleration = float(
            self.get_parameter('max_acceleration').value
        )
        self.command_timeout = float(
            self.get_parameter('command_timeout').value
        )

        if min(
            self.track_distance,
            self.max_speed,
            self.max_acceleration,
            self.command_timeout
        ) <= 0:
            raise ValueError('Los parametros deben ser positivos')

        self.left_speed = 0.0
        self.right_speed = 0.0
        self.left_target = 0.0
        self.right_target = 0.0

        self.last_command_time = None
        self.timeout_active = False
        self.last_update = time.monotonic()

        self.left_pub = self.create_publisher(
            Float32, '/tmr/base/left_track/cmd_speed', 10
        )
        self.right_pub = self.create_publisher(
            Float32, '/tmr/base/right_track/cmd_speed', 10
        )
        self.preview_pub = self.create_publisher(
            String, '/tmr/base/command_preview', 10
        )

        self.subscription = self.create_subscription(
            Twist, '/cmd_vel', self.command_callback, 10
        )

        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            'Controlador TMR con seguridad iniciado'
        )

    def limit_speed(self, speed):
        return max(-self.max_speed, min(self.max_speed, speed))

    def command_callback(self, msg):
        v = msg.linear.x
        w = msg.angular.z

        if not (math.isfinite(v) and math.isfinite(w)):
            self.get_logger().warn('Comando no valido')
            self.left_target = 0.0
            self.right_target = 0.0
            return

        left = v - w * self.track_distance / 2.0
        right = v + w * self.track_distance / 2.0

        self.left_target = self.limit_speed(left)
        self.right_target = self.limit_speed(right)

        self.last_command_time = time.monotonic()
        self.timeout_active = False

    def approach(self, current, target, dt):
        max_change = self.max_acceleration * dt
        difference = target - current

        difference = max(
            -max_change, min(max_change, difference)
        )

        return current + difference

    def control_loop(self):
        now = time.monotonic()
        dt = max(0.0, min(now - self.last_update, 0.1))
        self.last_update = now

        timed_out = (
            self.last_command_time is None
            or now - self.last_command_time > self.command_timeout
        )

        if timed_out:
            self.left_target = 0.0
            self.right_target = 0.0

            if (self.last_command_time is not None
                    and not self.timeout_active):
                self.get_logger().warn(
                    'Watchdog: comando perdido'
                )
                self.timeout_active = True

        self.left_speed = self.approach(
            self.left_speed, self.left_target, dt
        )
        self.right_speed = self.approach(
            self.right_speed, self.right_target, dt
        )

        left_msg = Float32()
        left_msg.data = float(self.left_speed)

        right_msg = Float32()
        right_msg.data = float(self.right_speed)

        self.left_pub.publish(left_msg)
        self.right_pub.publish(right_msg)

        preview = String()
        preview.data = (
            f'Izquierda: {self.left_speed:.3f} m/s | '
            f'Derecha: {self.right_speed:.3f} m/s'
        )
        self.preview_pub.publish(preview)


def main(args=None):
    rclpy.init(args=args)
    node = TmrBase()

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
