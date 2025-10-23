"""
Utilidades para el manejo de video.
Funciones para inicializar VideoCapture y VideoWriter.
"""

import cv2
from typing import Tuple, Optional
import os


def initialize_video_capture(video_path: str) -> cv2.VideoCapture:
    """
    Inicializa y configura el objeto VideoCapture para leer el video de entrada.
    
    Args:
        video_path (str): Ruta al archivo de video de entrada.
        
    Returns:
        cv2.VideoCapture: Objeto VideoCapture configurado.
        
    Raises:
        FileNotFoundError: Si el archivo de video no existe.
        ValueError: Si no se puede abrir el video.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"El archivo de video no existe: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"No se puede abrir el video: {video_path}")
    
    return cap


def initialize_video_writer(
    output_path: str,
    frame_size: Tuple[int, int],
    fps: float,
    codec: str = "mp4v"
) -> cv2.VideoWriter:
    """
    Inicializa y configura el objeto VideoWriter para guardar el video de salida.
    
    Args:
        output_path (str): Ruta del archivo de video de salida.
        frame_size (Tuple[int, int]): Tamaño del frame (width, height).
        fps (float): Frames por segundo del video de salida.
        codec (str, optional): Codec a utilizar. Defaults to "mp4v".
        
    Returns:
        cv2.VideoWriter: Objeto VideoWriter configurado.
        
    Raises:
        ValueError: Si no se puede inicializar el VideoWriter.
    """
    # Crear directorio de salida si no existe
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Definir el codec
    fourcc = cv2.VideoWriter_fourcc(*codec)
    
    # Crear el VideoWriter
    writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    
    if not writer.isOpened():
        raise ValueError(f"No se puede inicializar el VideoWriter para: {output_path}")
    
    return writer


def get_video_properties(cap: cv2.VideoCapture) -> dict:
    """
    Obtiene las propiedades del video como FPS, dimensiones y total de frames.
    
    Args:
        cap (cv2.VideoCapture): Objeto VideoCapture.
        
    Returns:
        dict: Diccionario con las propiedades del video.
    """
    properties = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'codec': int(cap.get(cv2.CAP_PROP_FOURCC))
    }
    
    return properties


def release_video_resources(
    cap: Optional[cv2.VideoCapture] = None,
    writer: Optional[cv2.VideoWriter] = None
) -> None:
    """
    Libera los recursos de video y cierra todas las ventanas de OpenCV.
    
    Args:
        cap (Optional[cv2.VideoCapture], optional): VideoCapture a liberar.
        writer (Optional[cv2.VideoWriter], optional): VideoWriter a liberar.
    """
    if cap is not None:
        cap.release()
    
    if writer is not None:
        writer.release()
    
    cv2.destroyAllWindows()


def validate_video_file(video_path: str) -> bool:
    """
    Valida que un archivo de video sea válido y se pueda leer.
    
    Args:
        video_path (str): Ruta al archivo de video.
        
    Returns:
        bool: True si el video es válido, False en caso contrario.
    """
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return False
        
        # Intentar leer un frame para verificar que el video funciona
        ret, frame = cap.read()
        cap.release()
        
        return ret and frame is not None
    
    except Exception:
        return False


def get_video_duration(cap: cv2.VideoCapture) -> float:
    """
    Calcula la duración del video en segundos.
    
    Args:
        cap (cv2.VideoCapture): Objeto VideoCapture.
        
    Returns:
        float: Duración del video en segundos.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    
    if fps > 0:
        return frame_count / fps
    else:
        return 0.0


def resize_frame(frame, max_width: int = 1280, max_height: int = 720):
    """
    Redimensiona un frame manteniendo la proporción si excede las dimensiones máximas.
    
    Args:
        frame: Frame de OpenCV a redimensionar.
        max_width (int): Ancho máximo.
        max_height (int): Alto máximo.
        
    Returns:
        Tuple[frame, scale_factor]: Frame redimensionado y factor de escala aplicado.
    """
    height, width = frame.shape[:2]
    
    # Calcular el factor de escala
    scale_width = max_width / width
    scale_height = max_height / height
    scale_factor = min(scale_width, scale_height, 1.0)  # No agrandar, solo reducir
    
    if scale_factor < 1.0:
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        frame = cv2.resize(frame, (new_width, new_height))
    
    return frame, scale_factor
