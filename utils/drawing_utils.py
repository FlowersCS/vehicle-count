"""
Utilidades para dibujar elementos visuales en los frames.
Funciones para dibujar bounding boxes, líneas, trayectorias y contadores.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import config


def draw_bounding_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    track_id: Optional[int] = None,
    confidence: Optional[float] = None,
    class_name: Optional[str] = None,
    color: Tuple[int, int, int] = None
) -> np.ndarray:
    """
    Dibuja un bounding box en el frame con información opcional del track.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        bbox (Tuple[int, int, int, int]): Coordenadas del bounding box (x1, y1, x2, y2).
        track_id (Optional[int]): ID del track del objeto.
        confidence (Optional[float]): Confianza de la detección.
        class_name (Optional[str]): Nombre de la clase del objeto.
        color (Tuple[int, int, int], optional): Color del bounding box.
        
    Returns:
        np.ndarray: Frame con el bounding box dibujado.
    """
    if color is None:
        color = config.BBOX_COLOR
    
    x1, y1, x2, y2 = map(int, bbox)
    
    # Dibujar el rectángulo del bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BBOX_THICKNESS)
    
    # Preparar el texto a mostrar
    label_parts = []
    if track_id is not None and config.SHOW_TRACK_IDS:
        label_parts.append(f"ID: {track_id}")
    if confidence is not None:
        label_parts.append(f"{confidence:.2f}")
    if class_name is not None:
        label_parts.append(class_name)
    
    if label_parts:
        label = " | ".join(label_parts)
        
        # Calcular el tamaño del texto
        label_size = cv2.getTextSize(
            label, 
            config.FONT_TYPE, 
            config.FONT_SCALE, 
            config.FONT_THICKNESS
        )[0]
        
        # Dibujar el fondo del texto
        cv2.rectangle(
            frame,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1
        )
        
        # Dibujar el texto
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            config.FONT_TYPE,
            config.FONT_SCALE,
            config.TEXT_COLOR,
            config.FONT_THICKNESS
        )
    
    return frame


def draw_counting_line(
    frame: np.ndarray,
    start_point: Tuple[int, int],
    end_point: Tuple[int, int],
    color: Tuple[int, int, int] = None,
    thickness: int = None
) -> np.ndarray:
    """
    Dibuja la línea de conteo en el frame.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        start_point (Tuple[int, int]): Punto inicial de la línea.
        end_point (Tuple[int, int]): Punto final de la línea.
        color (Tuple[int, int, int], optional): Color de la línea.
        thickness (int, optional): Grosor de la línea.
        
    Returns:
        np.ndarray: Frame con la línea dibujada.
    """
    if color is None:
        color = config.LINE_COLOR
    if thickness is None:
        thickness = config.LINE_THICKNESS
    
    cv2.line(frame, start_point, end_point, color, thickness)
    
    # Agregar texto indicativo
    mid_point = (
        (start_point[0] + end_point[0]) // 2,
        (start_point[1] + end_point[1]) // 2
    )
    
    cv2.putText(
        frame,
        "COUNTING LINE",
        (mid_point[0] - 60, mid_point[1] - 10),
        config.FONT_TYPE,
        config.FONT_SCALE,
        color,
        config.FONT_THICKNESS
    )
    
    return frame


def draw_trajectory(
    frame: np.ndarray,
    track_history: List[Tuple[int, int]],
    color: Tuple[int, int, int] = None
) -> np.ndarray:
    """
    Dibuja la trayectoria de un objeto en el frame.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        track_history (List[Tuple[int, int]]): Lista de puntos de la trayectoria.
        color (Tuple[int, int, int], optional): Color de la trayectoria.
        
    Returns:
        np.ndarray: Frame con la trayectoria dibujada.
    """
    if color is None:
        color = config.TRACK_COLOR
    
    if len(track_history) < 2:
        return frame
    
    # Dibujar líneas entre puntos consecutivos
    for i in range(1, len(track_history)):
        cv2.line(
            frame,
            track_history[i-1],
            track_history[i],
            color,
            2
        )
    
    # Dibujar puntos en la trayectoria
    for point in track_history:
        cv2.circle(frame, point, 3, color, -1)
    
    return frame


def draw_vehicle_counter(
    frame: np.ndarray,
    count: int,
    position: Tuple[int, int] = None
) -> np.ndarray:
    """
    Dibuja el contador de vehículos en el frame.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        count (int): Número actual de vehículos contados.
        position (Tuple[int, int], optional): Posición del contador.
        
    Returns:
        np.ndarray: Frame con el contador dibujado.
    """
    if position is None:
        position = config.COUNTER_POSITION
    
    text = f"Vehicles Count: {count}"
    
    # Calcular el tamaño del texto
    text_size = cv2.getTextSize(
        text,
        config.FONT_TYPE,
        config.COUNTER_FONT_SCALE,
        config.COUNTER_FONT_THICKNESS
    )[0]
    
    # Dibujar fondo semi-transparente
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (position[0] - 10, position[1] - text_size[1] - 20),
        (position[0] + text_size[0] + 10, position[1] + 10),
        (0, 0, 0),
        -1
    )
    
    # Aplicar transparencia
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Dibujar el texto del contador
    cv2.putText(
        frame,
        text,
        position,
        config.FONT_TYPE,
        config.COUNTER_FONT_SCALE,
        (0, 255, 0),  # Verde brillante
        config.COUNTER_FONT_THICKNESS
    )
    
    return frame


def draw_statistics(
    frame: np.ndarray,
    frame_number: int,
    fps: float,
    processing_time: float,
    active_tracks: int
) -> np.ndarray:
    """
    Dibuja estadísticas de procesamiento en el frame.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        frame_number (int): Número del frame actual.
        fps (float): FPS del video.
        processing_time (float): Tiempo de procesamiento del frame en ms.
        active_tracks (int): Número de tracks activos.
        
    Returns:
        np.ndarray: Frame con las estadísticas dibujadas.
    """
    stats_text = [
        f"Frame: {frame_number}",
        f"FPS: {fps:.1f}",
        f"Process Time: {processing_time:.1f}ms",
        f"Active Tracks: {active_tracks}"
    ]
    
    # Posición inicial para las estadísticas (esquina superior derecha)
    height, width = frame.shape[:2]
    start_x = width - 250
    start_y = 30
    
    for i, text in enumerate(stats_text):
        y_position = start_y + (i * 25)
        
        # Fondo semi-transparente para cada línea
        text_size = cv2.getTextSize(text, config.FONT_TYPE, 0.5, 1)[0]
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (start_x - 5, y_position - 18),
            (start_x + text_size[0] + 5, y_position + 5),
            (0, 0, 0),
            -1
        )
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Texto
        cv2.putText(
            frame,
            text,
            (start_x, y_position),
            config.FONT_TYPE,
            0.5,
            config.TEXT_COLOR,
            1
        )
    
    return frame


def check_line_intersection(
    point1: Tuple[int, int],
    point2: Tuple[int, int],
    line_start: Tuple[int, int],
    line_end: Tuple[int, int]
) -> bool:
    """
    Verifica si el segmento formado por point1 y point2 cruza la línea de conteo.
    
    Args:
        point1 (Tuple[int, int]): Primer punto del segmento.
        point2 (Tuple[int, int]): Segundo punto del segmento.
        line_start (Tuple[int, int]): Inicio de la línea de conteo.
        line_end (Tuple[int, int]): Final de la línea de conteo.
        
    Returns:
        bool: True si hay intersección, False en caso contrario.
    """
    def ccw(A, B, C):
        """Verifica si tres puntos están en orden counterclockwise."""
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
    
    # Verifica si los segmentos AB y CD se intersectan
    A, B = point1, point2
    C, D = line_start, line_end
    
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)


def draw_detection_zone(
    frame: np.ndarray,
    zone_points: List[Tuple[int, int]],
    color: Tuple[int, int, int] = (255, 255, 0),
    alpha: float = 0.3
) -> np.ndarray:
    """
    Dibuja una zona de detección semi-transparente.
    
    Args:
        frame (np.ndarray): Frame donde dibujar.
        zone_points (List[Tuple[int, int]]): Puntos que definen la zona.
        color (Tuple[int, int, int]): Color de la zona.
        alpha (float): Transparencia de la zona.
        
    Returns:
        np.ndarray: Frame con la zona dibujada.
    """
    if len(zone_points) < 3:
        return frame
    
    # Crear una máscara para la zona
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    points_array = np.array(zone_points, dtype=np.int32)
    cv2.fillPoly(mask, [points_array], 255)
    
    # Crear overlay con color
    overlay = frame.copy()
    overlay[mask == 255] = color
    
    # Combinar con transparencia
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Dibujar el contorno
    cv2.polylines(frame, [points_array], True, color, 2)
    
    return frame
