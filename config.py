"""
Configuración centralizada para el sistema de conteo de vehículos.
Contiene todos los parámetros ajustables del proyecto.
"""

from typing import Tuple, List
import os

# =============================================================================
# CONFIGURACIÓN DE ARCHIVOS Y RUTAS
# =============================================================================

INPUT_VIDEO_PATH: str = "videos/video1.mp4"
OUTPUT_VIDEO_PATH: str = "output/output_video.mp4"

# Crear directorio de salida si no existe
os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)

# =============================================================================
# CONFIGURACIÓN DEL MODELO YOLO
# =============================================================================

YOLO_MODEL: str = "yolov8s.pt"

# Confianza mínima para las detecciones
CONFIDENCE_THRESHOLD: float = 0.5

# Clases de vehículos en COCO dataset
# 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_CLASSES: List[int] = [2, 3, 5, 7]

# =============================================================================
# CONFIGURACIÓN DEL SEGUIMIENTO (BYTETRACK)
# =============================================================================

TRACKER_CONFIG: str = "bytetrack.yaml"

# Máximo número de frames para mantener un track perdido
MAX_DISAPPEARED_FRAMES: int = 30

# =============================================================================
# CONFIGURACIÓN DE LA LÍNEA DE CONTEO
# =============================================================================

# Coordenadas de la línea de conteo (x1, y1, x2, y2)
LINE_START: Tuple[int, int] = (300, 700)  # Punto inicial (x, y)
LINE_END: Tuple[int, int] = (1620, 700)   # Punto final (x, y)

# Color de la línea de conteo (BGR)
LINE_COLOR: Tuple[int, int, int] = (0, 255, 0)  # Verde

# Grosor de la línea de conteo
LINE_THICKNESS: int = 3

# =============================================================================
# CONFIGURACIÓN DE VISUALIZACIÓN
# =============================================================================

# Colores para bounding boxes (BGR)
BBOX_COLOR: Tuple[int, int, int] = (255, 0, 0)  # Azul
TRACK_COLOR: Tuple[int, int, int] = (0, 255, 255)  # Amarillo
TEXT_COLOR: Tuple[int, int, int] = (255, 255, 255)  # Blanco

# Configuración de texto
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 2
FONT_TYPE: int = 0  # cv2.FONT_HERSHEY_SIMPLEX

# Grosor de bounding boxes
BBOX_THICKNESS: int = 2

# Configuración del contador
COUNTER_POSITION: Tuple[int, int] = (30, 50)  # Posición del contador en pantalla
COUNTER_FONT_SCALE: float = 1.2
COUNTER_FONT_THICKNESS: int = 3

# =============================================================================
# CONFIGURACIÓN DEL VIDEO DE SALIDA
# =============================================================================

# Codec para el video de salida
OUTPUT_CODEC: str = "mp4v"

# FPS del video de salida (0 = mismo que el input)
OUTPUT_FPS: float = 0

# Calidad del video de salida
OUTPUT_QUALITY: int = 95

# =============================================================================
# CONFIGURACIÓN DE DEBUG Y VISUALIZACIÓN
# =============================================================================

# Mostrar video en tiempo real
SHOW_VIDEO: bool = False

# Mostrar trayectorias de los objetos
SHOW_TRAJECTORIES: bool = True

# Longitud máxima de las trayectorias (número de puntos)
TRAJECTORY_LENGTH: int = 30

# Mostrar IDs de seguimiento
SHOW_TRACK_IDS: bool = True

# Mostrar información de debug en consola
DEBUG_MODE: bool = True

# Intervalo para imprimir estadísticas (en frames)
STATS_PRINT_INTERVAL: int = 100