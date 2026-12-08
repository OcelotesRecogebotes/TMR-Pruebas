import cv2
import numpy as np
import rclpy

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


MODELO = "/tmp/yolov8s_h8l.hef"
IMAGEN = "/workspace/tmr_ws/imagenes_prueba/bus.jpg"

TAMANO_MODELO = 640
CONFIANZA_MINIMA = 0.30

CLASES = {
    0: "persona",
    2: "automovil",
    5: "autobus",
    7: "camion",
    39: "botella"
}


class YoloDetector(Node):

    def __init__(self):
        super().__init__("yolo_detector_node")

        self.publisher = self.create_publisher(
            Detection2DArray,
            "/detections",
            10
        )

        self.imagen = cv2.imread(IMAGEN)

        if self.imagen is None:
            raise RuntimeError(
                f"No se pudo cargar la imagen: {IMAGEN}"
            )

        self.alto, self.ancho = self.imagen.shape[:2]

        self.entrada, self.escala, self.offset_x, self.offset_y = (
            self.preparar_imagen(self.imagen)
        )

        self.hef = HEF(MODELO)

        self.dispositivo = VDevice()

        parametros = ConfigureParams.create_from_hef(
            self.hef,
            interface=HailoStreamInterface.PCIe
        )

        grupos = self.dispositivo.configure(
            self.hef,
            parametros
        )

        self.grupo = grupos[0]

        self.entrada_params = InputVStreamParams.make(
            self.grupo
        )

        self.salida_params = OutputVStreamParams.make(
            self.grupo
        )

        self.nombre_entrada = (
            self.hef.get_input_vstream_infos()[0].name
        )

        self.timer = self.create_timer(
            1.0,
            self.publish_detections
        )

        self.get_logger().info(
            "TMR | YOLOv8s + Hailo-8L inicializado"
        )

    def preparar_imagen(self, imagen):
        alto, ancho = imagen.shape[:2]

        escala = min(
            TAMANO_MODELO / ancho,
            TAMANO_MODELO / alto
        )

        nuevo_ancho = round(ancho * escala)
        nuevo_alto = round(alto * escala)

        redimensionada = cv2.resize(
            imagen,
            (nuevo_ancho, nuevo_alto)
        )

        canvas = np.full(
            (TAMANO_MODELO, TAMANO_MODELO, 3),
            114,
            dtype=np.uint8
        )

        offset_x = (TAMANO_MODELO - nuevo_ancho) // 2
        offset_y = (TAMANO_MODELO - nuevo_alto) // 2

        canvas[
            offset_y:offset_y + nuevo_alto,
            offset_x:offset_x + nuevo_ancho
        ] = redimensionada

        rgb = cv2.cvtColor(
            canvas,
            cv2.COLOR_BGR2RGB
        )

        entrada = np.ascontiguousarray(
            rgb[np.newaxis, ...]
        )

        return entrada, escala, offset_x, offset_y

    def ejecutar_inferencia(self):
        with InferVStreams(
            self.grupo,
            self.entrada_params,
            self.salida_params
        ) as pipeline:

            with self.grupo.activate():
                resultado = pipeline.infer({
                    self.nombre_entrada: self.entrada
                })

        return next(iter(resultado.values()))

    def publish_detections(self):

        try:
            datos = self.ejecutar_inferencia()

            # Hailo NMS: 80 clases con diferente numero
            # de detecciones por clase.
            if isinstance(datos, np.ndarray):
                if datos.ndim == 4:
                    clases = datos[0]
                elif datos.dtype == object and datos.ndim == 2:
                    clases = datos[0]
                elif datos.dtype == object and datos.ndim == 1:
                    clases = datos
                else:
                    raise RuntimeError(
                        f"Salida inesperada: {datos.shape}"
                    )
            elif isinstance(datos, (list, tuple)):
                clases = datos
                if len(clases) == 1 and isinstance(
                    clases[0], (list, tuple)
                ):
                    clases = clases[0]
            else:
                raise RuntimeError(
                    f"Tipo de salida inesperado: {type(datos)}"
                )

            if len(clases) != 80:
                raise RuntimeError(
                    f"Se esperaban 80 clases, recibidas: {len(clases)}"
                )

            mensaje = Detection2DArray()
            mensaje.header.stamp = (
                self.get_clock().now().to_msg()
            )
            mensaje.header.frame_id = "test_image_bus"

            for clase_id, cajas in enumerate(clases):

                cajas = np.asarray(
                    cajas,
                    dtype=np.float32
                ).reshape(-1, 5)

                for caja in cajas:

                    if not np.isfinite(caja).all():
                        continue

                    ymin, xmin, ymax, xmax, confianza = (
                        map(float, caja)
                    )

                    if confianza < CONFIANZA_MINIMA:
                        continue

                    x1 = (
                        xmin * TAMANO_MODELO - self.offset_x
                    ) / self.escala

                    y1 = (
                        ymin * TAMANO_MODELO - self.offset_y
                    ) / self.escala

                    x2 = (
                        xmax * TAMANO_MODELO - self.offset_x
                    ) / self.escala

                    y2 = (
                        ymax * TAMANO_MODELO - self.offset_y
                    ) / self.escala

                    x1 = float(np.clip(x1, 0, self.ancho - 1))
                    x2 = float(np.clip(x2, 0, self.ancho - 1))
                    y1 = float(np.clip(y1, 0, self.alto - 1))
                    y2 = float(np.clip(y2, 0, self.alto - 1))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    deteccion = Detection2D()

                    deteccion.header = mensaje.header

                    deteccion.bbox.center.position.x = (
                        (x1 + x2) / 2.0
                    )

                    deteccion.bbox.center.position.y = (
                        (y1 + y2) / 2.0
                    )

                    deteccion.bbox.size_x = x2 - x1
                    deteccion.bbox.size_y = y2 - y1

                    hipotesis = ObjectHypothesisWithPose()

                    hipotesis.hypothesis.class_id = (
                        CLASES.get(clase_id, str(clase_id))
                    )

                    hipotesis.hypothesis.score = confianza

                    hipotesis.pose.pose.orientation.w = 1.0

                    deteccion.results.append(hipotesis)

                    mensaje.detections.append(deteccion)

            self.publisher.publish(mensaje)

            self.get_logger().info(
                f"TMR | Publicadas "
                f"{len(mensaje.detections)} detecciones"
            )

        except Exception as error:
            self.get_logger().error(
                f"Error en inferencia: {error}"
            )

    def destroy_node(self):
        if hasattr(self, "dispositivo"):
            self.dispositivo.release()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = None

    try:
        node = YoloDetector()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
