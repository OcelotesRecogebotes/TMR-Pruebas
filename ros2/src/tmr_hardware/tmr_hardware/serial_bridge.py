
import math
import time
import serial

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class SerialBridge(Node):

    def __init__(self):
        super().__init__('tmr_serial_bridge')

        self.vel_izq = 0.0
        self.vel_der = 0.0
        self.t_izq = None
        self.t_der = None

        self.esp = serial.Serial(
            '/dev/ttyUSB0',
            115200,
            timeout=0.02,
            write_timeout=0.1
        )

        time.sleep(2)
        self.esp.reset_input_buffer()

        self.create_subscription(
            Float32,
            '/tmr/base/left_track/cmd_speed',
            self.callback_izq,
            10
        )

        self.create_subscription(
            Float32,
            '/tmr/base/right_track/cmd_speed',
            self.callback_der,
            10
        )

        self.timer = self.create_timer(
            0.05,
            self.enviar_velocidades
        )

        self.get_logger().info(
            'Serial Bridge TMR iniciado'
        )

    def callback_izq(self, msg):
        if math.isfinite(msg.data):
            self.vel_izq = msg.data
            self.t_izq = time.monotonic()
        else:
            self.t_izq = None

    def callback_der(self, msg):
        if math.isfinite(msg.data):
            self.vel_der = msg.data
            self.t_der = time.monotonic()
        else:
            self.t_der = None

    def enviar_velocidades(self):
        ahora = time.monotonic()

        izq = 0.0
        der = 0.0

        if (
            self.t_izq is not None
            and self.t_der is not None
            and ahora - self.t_izq < 0.25
            and ahora - self.t_der < 0.25
        ):
            izq = max(-0.5, min(0.5, self.vel_izq))
            der = max(-0.5, min(0.5, self.vel_der))

        comando = f'M,{izq:.3f},{der:.3f}\n'

        try:
            self.esp.write(comando.encode('ascii'))

            respuesta = self.esp.readline().decode(
                errors='replace'
            ).strip()

            if respuesta:
                self.get_logger().info(respuesta)

        except (serial.SerialException, OSError) as e:
            self.get_logger().error(
                f'Error de comunicacion: {e}'
            )
            raise

    def cerrar(self):
        if self.esp.is_open:
            try:
                self.esp.write(b'M,0.000,0.000\n')
                self.esp.flush()
            except (serial.SerialException, OSError):
                pass
            self.esp.close()


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = SerialBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.cerrar()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
