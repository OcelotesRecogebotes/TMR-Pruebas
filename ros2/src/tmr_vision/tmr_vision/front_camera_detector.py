
import time
import threading
import cv2
import numpy as np
import rclpy

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rclpy.node import Node

from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose
)

from hailo_platform import (
    HEF,
    VDevice,
    HailoStreamInterface,
    ConfigureParams,
    InputVStreamParams,
    OutputVStreamParams,
    InferVStreams
)


# ==========================================
# CONFIGURACION TMR
# ==========================================

MODEL = "/tmp/yolov8s_h8l.hef"
CAMERA = "/dev/video1"

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

MODEL_SIZE = 640

CONFIDENCE_THRESHOLD = 0.30

HTTP_PORT = 8080

FRAME_ID = "front_camera"


# Clases COCO de YOLOv8
CLASSES = [
    "persona", "bicicleta", "automovil", "motocicleta",
    "avion", "autobus", "tren", "camion", "barco",
    "semaforo", "hidrante", "senal_stop",
    "parquimetro", "banco", "ave", "gato", "perro",
    "caballo", "oveja", "vaca", "elefante", "oso",
    "cebra", "jirafa", "mochila", "paraguas",
    "bolso", "corbata", "maleta", "frisbee",
    "esquis", "snowboard", "pelota", "cometa",
    "bate", "guante_beisbol", "patineta",
    "tabla_surf", "raqueta", "botella", "copa",
    "taza", "tenedor", "cuchillo", "cuchara",
    "tazon", "platano", "manzana", "sandwich",
    "naranja", "brocoli", "zanahoria", "hotdog",
    "pizza", "dona", "pastel", "silla",
    "sofa", "planta", "cama", "mesa",
    "inodoro", "television", "laptop", "mouse",
    "control_remoto", "teclado", "celular",
    "microondas", "horno", "tostadora",
    "lavabo", "refrigerador", "libro",
    "reloj", "florero", "tijeras", "oso_peluche",
    "secadora", "cepillo_dientes"
]


# ==========================================
# SERVIDOR WEB MJPEG
# ==========================================

class MJPEGServer:

    def __init__(self, node, port=8080):

        self.node = node

        class Handler(BaseHTTPRequestHandler):

            def do_GET(self):

                if self.path == "/":

                    html = """
                    <!DOCTYPE html>
                    <html>
                    <head>
                        <meta charset="UTF-8">
                        <meta name="viewport"
                              content="width=device-width, initial-scale=1">

                        <title>TMR Vision</title>

                        <style>
                            body {
                                background: #151515;
                                color: white;
                                font-family: Arial, sans-serif;
                                text-align: center;
                                margin: 0;
                                padding: 20px;
                            }

                            h1 {
                                color: #00cc66;
                            }

                            img {
                                width: 100%;
                                max-width: 1280px;
                                border: 2px solid #00cc66;
                                border-radius: 8px;
                            }

                            .status {
                                color: #aaa;
                                margin: 15px;
                            }
                        </style>
                    </head>

                    <body>

                        <h1>TMR | VISION ARTIFICIAL</h1>

                        <div class="status">
                            Camara frontal | YOLOv8s | Hailo-8L
                        </div>

                        <img src="/stream.mjpg">

                        <div class="status">
                            ROS 2 Jazzy | Front Camera
                        </div>

                    </body>
                    </html>
                    """

                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "text/html; charset=utf-8"
                    )
                    self.end_headers()

                    self.wfile.write(html.encode())
                    return

                elif self.path == "/stream.mjpg":

                    self.send_response(200)

                    self.send_header(
                        "Cache-Control",
                        "no-cache, no-store, must-revalidate"
                    )

                    self.send_header(
                        "Pragma",
                        "no-cache"
                    )

                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame"
                    )

                    self.end_headers()

                    try:

                        while True:

                            with node.jpeg_lock:
                                jpeg = node.latest_jpeg

                            if jpeg is not None:

                                self.wfile.write(b"--frame\r\n")

                                self.wfile.write(
                                    b"Content-Type: image/jpeg\r\n"
                                )

                                self.wfile.write(
                                    f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                )

                                self.wfile.write(jpeg)
                                self.wfile.write(b"\r\n")

                            time.sleep(0.05)

                    except (
                        BrokenPipeError,
                        ConnectionResetError,
                        OSError
                    ):
                        pass

                    return

                else:
                    self.send_error(404)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(
            ("0.0.0.0", port),
            Handler
        )

        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True
        )

        self.thread.start()

        self.node.get_logger().info(
            f"Visualizador disponible en puerto {port}"
        )

    def close(self):

        self.server.shutdown()
        self.server.server_close()

        self.thread.join(timeout=2)


# ==========================================
# NODO ROS 2
# ==========================================

class FrontCameraDetector(Node):

    def __init__(self):

        super().__init__("front_camera_detector")

        # ----------------------------------
        # PUBLICADOR ROS 2
        # ----------------------------------

        self.publisher = self.create_publisher(
            Detection2DArray,
            "/detections",
            10
        )

        # ----------------------------------
        # CAMARA FRONTAL
        # ----------------------------------

        self.cap = cv2.VideoCapture(
            CAMERA,
            cv2.CAP_V4L2
        )

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        self.cap.set(
            cv2.CAP_PROP_FPS,
            CAMERA_FPS
        )

        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        if not self.cap.isOpened():

            raise RuntimeError(
                "No se pudo abrir la camara frontal"
            )

        self.get_logger().info(
            "Camara frontal conectada correctamente"
        )

        # ----------------------------------
        # HAILO-8L
        # ----------------------------------

        self.hef = HEF(MODEL)

        self.device = VDevice()

        params = ConfigureParams.create_from_hef(
            self.hef,
            interface=HailoStreamInterface.PCIe
        )

        groups = self.device.configure(
            self.hef,
            params
        )

        self.network = groups[0]

        self.input_params = InputVStreamParams.make(
            self.network
        )

        self.output_params = OutputVStreamParams.make(
            self.network
        )

        self.input_name = (
            self.hef.get_input_vstream_infos()[0].name
        )

        # ----------------------------------
        # VISUALIZADOR
        # ----------------------------------

        self.latest_jpeg = None

        self.jpeg_lock = threading.Lock()

        self.visualizer = MJPEGServer(
            self,
            HTTP_PORT
        )

        # ----------------------------------
        # ESTADISTICAS
        # ----------------------------------

        self.frame_count = 0

        self.last_report = time.monotonic()

        self.inference_count = 0

        self.inference_time = 0.0

        # ----------------------------------
        # TEMPORIZADOR ROS 2
        # ----------------------------------

        self.timer = self.create_timer(
            0.10,
            self.process_frame
        )

        self.get_logger().info(
            "TMR | YOLOv8s + Hailo-8L iniciado"
        )

        self.get_logger().info(
            f"Resolucion: {CAMERA_WIDTH}x{CAMERA_HEIGHT}"
        )

        self.get_logger().info(
            f"Visualizador: http://ernestobrain.local:{HTTP_PORT}"
        )

    # ======================================
    # PREPROCESAMIENTO
    # ======================================

    def preprocess(self, frame):

        height, width = frame.shape[:2]

        scale = min(
            MODEL_SIZE / width,
            MODEL_SIZE / height
        )

        new_width = round(width * scale)

        new_height = round(height * scale)

        resized = cv2.resize(
            frame,
            (new_width, new_height)
        )

        canvas = np.full(
            (MODEL_SIZE, MODEL_SIZE, 3),
            114,
            dtype=np.uint8
        )

        offset_x = (MODEL_SIZE - new_width) // 2

        offset_y = (MODEL_SIZE - new_height) // 2

        canvas[
            offset_y:offset_y + new_height,
            offset_x:offset_x + new_width
        ] = resized

        rgb = cv2.cvtColor(
            canvas,
            cv2.COLOR_BGR2RGB
        )

        tensor = np.ascontiguousarray(
            rgb[np.newaxis, ...]
        )

        return tensor, scale, offset_x, offset_y

    # ======================================
    # INFERENCIA Y DETECCIONES
    # ======================================

    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:

            self.get_logger().warning(
                "No se pudo capturar un frame"
            )

            return

        tensor, scale, offset_x, offset_y = (
            self.preprocess(frame)
        )

        start = time.monotonic()

        try:

            with InferVStreams(
                self.network,
                self.input_params,
                self.output_params
            ) as pipeline:

                with self.network.activate():

                    result = pipeline.infer({
                        self.input_name: tensor
                    })

            detections = next(iter(result.values()))

        except Exception as error:

            self.get_logger().error(
                f"Error Hailo: {error}"
            )

            return

        inference_time = time.monotonic() - start

        # ----------------------------------
        # INTERPRETAR SALIDA HAILO NMS
        # ----------------------------------

        if isinstance(detections, np.ndarray):

            classes = detections[0]

        elif isinstance(detections, (list, tuple)):

            classes = detections

            if len(classes) == 1:
                classes = classes[0]

        else:

            self.get_logger().error(
                "Formato de salida desconocido"
            )

            return

        if len(classes) != 80:

            self.get_logger().error(
                f"Se esperaban 80 clases, recibidas: {len(classes)}"
            )

            return

        # ----------------------------------
        # MENSAJE ROS 2
        # ----------------------------------

        msg = Detection2DArray()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.header.frame_id = FRAME_ID

        # ----------------------------------
        # PROCESAR CADA CLASE
        # ----------------------------------

        for class_id, boxes in enumerate(classes):

            boxes = np.asarray(
                boxes,
                dtype=np.float32
            ).reshape(-1, 5)

            for box in boxes:

                if not np.isfinite(box).all():
                    continue

                ymin, xmin, ymax, xmax, score = (
                    map(float, box)
                )

                if score < CONFIDENCE_THRESHOLD:
                    continue

                # Convertir coordenadas a imagen original

                x1 = (
                    xmin * MODEL_SIZE - offset_x
                ) / scale

                y1 = (
                    ymin * MODEL_SIZE - offset_y
                ) / scale

                x2 = (
                    xmax * MODEL_SIZE - offset_x
                ) / scale

                y2 = (
                    ymax * MODEL_SIZE - offset_y
                ) / scale

                x1 = float(np.clip(
                    x1, 0, frame.shape[1] - 1
                ))

                x2 = float(np.clip(
                    x2, 0, frame.shape[1] - 1
                ))

                y1 = float(np.clip(
                    y1, 0, frame.shape[0] - 1
                ))

                y2 = float(np.clip(
                    y2, 0, frame.shape[0] - 1
                ))

                if x2 <= x1 or y2 <= y1:
                    continue

                # ----------------------------------
                # MENSAJE DETECTION2D
                # ----------------------------------

                detection = Detection2D()

                detection.header = msg.header

                detection.bbox.center.position.x = (
                    (x1 + x2) / 2.0
                )

                detection.bbox.center.position.y = (
                    (y1 + y2) / 2.0
                )

                detection.bbox.size_x = x2 - x1

                detection.bbox.size_y = y2 - y1

                hypothesis = ObjectHypothesisWithPose()

                if class_id < len(CLASSES):

                    class_name = CLASSES[class_id]

                else:

                    class_name = str(class_id)

                hypothesis.hypothesis.class_id = class_name

                hypothesis.hypothesis.score = score

                hypothesis.pose.pose.orientation.w = 1.0

                detection.results.append(hypothesis)

                msg.detections.append(detection)

                # ----------------------------------
                # DIBUJAR RECTANGULO
                # ----------------------------------

                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2
                )

                # Etiqueta y confianza

                label = (
                    f"{class_name} {score * 100:.1f}%"
                )

                text_y = max(
                    25,
                    int(y1) - 10
                )

                cv2.putText(
                    frame,
                    label,
                    (int(x1), text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        # ----------------------------------
        # PUBLICAR ROS 2
        # ----------------------------------

        self.publisher.publish(msg)

        # ----------------------------------
        # INFORMACION VISUAL
        # ----------------------------------

        cv2.putText(
            frame,
            "TMR | FRONT CAMERA",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Objects: {len(msg.detections)}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # ----------------------------------
        # CODIFICAR JPEG PARA EL SERVIDOR
        # ----------------------------------

        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 75]
        )

        if success:

            with self.jpeg_lock:

                self.latest_jpeg = encoded.tobytes()

        # ----------------------------------
        # ESTADISTICAS
        # ----------------------------------

        self.frame_count += 1

        self.inference_count += 1

        self.inference_time = inference_time

        now = time.monotonic()

        if now - self.last_report >= 2.0:

            fps = self.frame_count / (
                now - self.last_report
            )

            self.get_logger().info(
                f"Front camera | {fps:.2f} FPS | "
                f"{len(msg.detections)} detecciones | "
                f"Inferencia: {inference_time * 1000:.1f} ms"
            )

            self.frame_count = 0

            self.last_report = now

    # ======================================
    # CERRAR RECURSOS
    # ======================================

    def destroy_node(self):

        if hasattr(self, "timer"):
            self.timer.cancel()

        if hasattr(self, "visualizer"):

            self.visualizer.close()

        if hasattr(self, "cap") and self.cap.isOpened():

            self.cap.release()

        if hasattr(self, "device"):

            self.device.release()

        super().destroy_node()


# ==========================================
# MAIN
# ==========================================

def main(args=None):

    rclpy.init(args=args)

    node = None

    try:

        node = FrontCameraDetector()

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    except Exception as error:

        print(f"Error iniciando detector: {error}")

    finally:

        if node is not None:

            node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
