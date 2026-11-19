
import time
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class ControlManager(Node):

    def __init__(self):
        super().__init__('tmr_control_manager')

        # ==================================
        # PARAMETROS
        # ==================================

        self.declare_parameter(
            'timeout',
            0.35
        )

        self.declare_parameter(
            'max_linear',
            0.35
        )

        self.declare_parameter(
            'max_angular',
            0.80
        )

        self.timeout = float(
            self.get_parameter('timeout').value
        )

        self.max_linear = float(
            self.get_parameter('max_linear').value
        )

        self.max_angular = float(
            self.get_parameter('max_angular').value
        )

        if min(
            self.timeout,
            self.max_linear,
            self.max_angular
        ) <= 0:
            raise ValueError(
                'Parametros de control invalidos'
            )

        # ==================================
        # ESTADO
        # ==================================

        self.last_command = None
        self.command = Twist()

        # ==================================
        # SUSCRIPCION MANUAL
        # ==================================

        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel_manual',
            self.manual_callback,
            10
        )

        # ==================================
        # SALIDA HACIA TMR_BASE
        # ==================================

        self.publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Publicacion a 20 Hz
        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info(
            'Control Manager TMR iniciado '
            '- MODO MANUAL'
        )

    # ======================================
    # RECIBIR COMANDO DEL PS4
    # ======================================

    def manual_callback(self, msg):
        v = msg.linear.x
        w = msg.angular.z

        if not (
            math.isfinite(v)
            and math.isfinite(w)
        ):
            self.command = Twist()
            self.last_command = None
            return

        self.command = Twist()

        self.command.linear.x = max(
            -self.max_linear,
            min(self.max_linear, v)
        )

        self.command.angular.z = max(
            -self.max_angular,
            min(self.max_angular, w)
        )

        self.last_command = time.monotonic()

    # ======================================
    # CICLO DE CONTROL
    # ======================================

    def control_loop(self):
        output = Twist()

        if self.last_command is not None:
            elapsed = (
                time.monotonic() - self.last_command
            )

            if elapsed < self.timeout:
                output = self.command

        self.publisher.publish(output)


def main(args=None):
    rclpy.init(args=args)

    node = ControlManager()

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
