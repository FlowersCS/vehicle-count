"""
Script principal para el conteo de vehículos usando YOLOv8 + ByteTrack.

Este script implementa un sistema completo de detección, seguimiento y conteo
de vehículos en video utilizando:
- YOLOv8s para detección de objetos
- ByteTrack para seguimiento de múltiples objetos
- Línea virtual para conteo basado en cruzas

Autor: Sistema de Conteo de Vehículos
Fecha: 2025
"""

import time
from collections import defaultdict
from typing import Dict, List, Tuple, Set
import cv2
import numpy as np
from ultralytics import YOLO

# Importar configuración y utilidades
import config
from utils.video_utils import (
    initialize_video_capture,
    initialize_video_writer,
    get_video_properties,
    release_video_resources
)
from utils.drawing_utils import (
    draw_bounding_box,
    draw_counting_line,
    draw_trajectory,
    draw_vehicle_counter,
    draw_statistics,
    check_line_intersection
)


class VehicleCounter:
    """
    Clase principal para el conteo de vehículos.
    Maneja la detección, seguimiento y conteo de vehículos en video.
    """
    
    def __init__(self):
        """Inicializa el contador de vehículos."""
        self.model = None
        self.vehicle_count = 0
        self.counted_ids: Set[int] = set()
        self.track_history: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.frame_count = 0
        self.start_time = time.time()
        
        # Estadísticas
        self.processing_times = []
        
    def initialize_model(self) -> None:
        """Inicializa el modelo YOLOv8."""
        try:
            self.model = YOLO(config.YOLO_MODEL)
            if config.DEBUG_MODE:
                print(f"✓ Modelo YOLOv8 cargado: {config.YOLO_MODEL}")
        except Exception as e:
            raise RuntimeError(f"Error al cargar el modelo YOLO: {e}")
    
    def process_detections(self, frame: np.ndarray) -> List:
        """
        Procesa las detecciones y seguimiento en un frame.
        
        Args:
            frame (np.ndarray): Frame a procesar.
            
        Returns:
            List: Resultados del seguimiento.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=config.TRACKER_CONFIG,
            classes=config.VEHICLE_CLASSES,
            conf=config.CONFIDENCE_THRESHOLD,
            verbose=False
        )
        
        return results
    
    def update_track_history(self, track_id: int, center_point: Tuple[int, int]) -> None:
        """
        Actualiza el historial de trayectoria de un track.
        
        Args:
            track_id (int): ID del track.
            center_point (Tuple[int, int]): Punto central actual.
        """
        self.track_history[track_id].append(center_point)
        
        # Limitar la longitud del historial
        if len(self.track_history[track_id]) > config.TRAJECTORY_LENGTH:
            self.track_history[track_id].pop(0)
    
    def check_line_crossing(self, track_id: int) -> bool:
        """
        Verifica si un track ha cruzado la línea de conteo.
        
        Args:
            track_id (int): ID del track a verificar.
            
        Returns:
            bool: True si cruzó la línea, False en caso contrario.
        """
        history = self.track_history[track_id]
        
        # Necesitamos al menos 2 puntos para verificar cruce
        if len(history) < 2:
            return False
        
        # Verificar si ya fue contado
        if track_id in self.counted_ids:
            return False
        
        # Verificar intersección con la línea de conteo
        last_point = history[-1]
        previous_point = history[-2]
        
        if check_line_intersection(
            previous_point,
            last_point,
            config.LINE_START,
            config.LINE_END
        ):
            # Marcar como contado y incrementar contador
            self.counted_ids.add(track_id)
            self.vehicle_count += 1
            
            if config.DEBUG_MODE:
                print(f"🚗 Vehículo contado! ID: {track_id}, Total: {self.vehicle_count}")
            
            return True
        
        return False
    
    def draw_annotations(
        self,
        frame: np.ndarray,
        results: List,
        processing_time: float
    ) -> np.ndarray:
        """
        Dibuja todas las anotaciones en el frame.
        
        Args:
            frame (np.ndarray): Frame a anotar.
            results (List): Resultados del modelo.
            processing_time (float): Tiempo de procesamiento en ms.
            
        Returns:
            np.ndarray: Frame anotado.
        """
        # Dibujar línea de conteo
        frame = draw_counting_line(
            frame,
            config.LINE_START,
            config.LINE_END
        )
        
        # Procesar cada detección
        active_tracks = 0
        
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            
            for i in range(len(boxes)):
                # Obtener información del track
                track_id = int(boxes.id[i].item())
                bbox = boxes.xyxy[i].cpu().numpy()
                confidence = boxes.conf[i].item()
                class_id = int(boxes.cls[i].item())
                
                # Calcular centro del bounding box
                center_x = int((bbox[0] + bbox[2]) / 2)
                center_y = int((bbox[1] + bbox[3]) / 2)
                center_point = (center_x, center_y)
                
                # Actualizar historial de trayectoria
                self.update_track_history(track_id, center_point)
                
                # Verificar cruce de línea
                self.check_line_crossing(track_id)
                
                # Dibujar bounding box
                frame = draw_bounding_box(
                    frame,
                    bbox,
                    track_id,
                    confidence,
                    f"Vehicle-{class_id}"
                )
                
                # Dibujar trayectoria si está habilitada
                if config.SHOW_TRAJECTORIES:
                    frame = draw_trajectory(
                        frame,
                        self.track_history[track_id]
                    )
                
                active_tracks += 1
        
        # Dibujar contador
        frame = draw_vehicle_counter(frame, self.vehicle_count)
        
        # Dibujar estadísticas si está en modo debug
        if config.DEBUG_MODE:
            fps = self.frame_count / (time.time() - self.start_time) if self.frame_count > 0 else 0
            frame = draw_statistics(
                frame,
                self.frame_count,
                fps,
                processing_time,
                active_tracks
            )
        
        return frame
    
    def process_video(self) -> None:
        """Procesa el video completo."""
        # Inicializar captura de video
        cap = initialize_video_capture(config.INPUT_VIDEO_PATH)
        video_props = get_video_properties(cap)
        
        if config.DEBUG_MODE:
            print(f"📹 Video cargado: {video_props}")
        
        # Configurar FPS de salida
        output_fps = video_props['fps'] if config.OUTPUT_FPS == 0 else config.OUTPUT_FPS
        
        # Inicializar escritor de video
        writer = initialize_video_writer(
            config.OUTPUT_VIDEO_PATH,
            (video_props['width'], video_props['height']),
            output_fps,
            config.OUTPUT_CODEC
        )
        
        try:
            while True:
                # Leer frame
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                frame_start_time = time.time()
                
                # Procesar detecciones y seguimiento
                results = self.process_detections(frame)
                
                # Calcular tiempo de procesamiento
                processing_time = (time.time() - frame_start_time) * 1000
                self.processing_times.append(processing_time)
                
                # Dibujar anotaciones
                annotated_frame = self.draw_annotations(frame, results, processing_time)
                
                # Guardar frame
                writer.write(annotated_frame)
                
                # Mostrar video en tiempo real si está habilitado
                if config.SHOW_VIDEO:
                    cv2.imshow('Vehicle Counter', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Imprimir estadísticas periódicamente
                if (config.DEBUG_MODE and 
                    self.frame_count % config.STATS_PRINT_INTERVAL == 0):
                    avg_processing_time = np.mean(self.processing_times[-100:])
                    fps = self.frame_count / (time.time() - self.start_time)
                    print(f"Frame {self.frame_count}: "
                          f"FPS={fps:.1f}, "
                          f"Avg Process Time={avg_processing_time:.1f}ms, "
                          f"Vehicles={self.vehicle_count}")
        
        except KeyboardInterrupt:
            print("\n⚠️ Procesamiento interrumpido por el usuario.")
        
        finally:
            # Liberar recursos
            release_video_resources(cap, writer)
            
            # Estadísticas finales
            total_time = time.time() - self.start_time
            avg_fps = self.frame_count / total_time if total_time > 0 else 0
            avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0
            
            print(f"\n📊 ESTADÍSTICAS FINALES:")
            print(f"   • Frames procesados: {self.frame_count}")
            print(f"   • Vehículos contados: {self.vehicle_count}")
            print(f"   • Tiempo total: {total_time:.1f}s")
            print(f"   • FPS promedio: {avg_fps:.1f}")
            print(f"   • Tiempo promedio por frame: {avg_processing_time:.1f}ms")
            print(f"   • Video guardado en: {config.OUTPUT_VIDEO_PATH}")


def main():
    """Función principal."""
    print("Iniciando Sistema de Conteo de Vehículos")
    print(f"   Video entrada: {config.INPUT_VIDEO_PATH}")
    print(f"   Video salida: {config.OUTPUT_VIDEO_PATH}")
    print(f"   Modelo: {config.YOLO_MODEL}")
    print(f"   Línea de conteo: {config.LINE_START} → {config.LINE_END}")
    print("-" * 60)
    
    try:
        # Crear e inicializar el contador
        counter = VehicleCounter()
        counter.initialize_model()
        
        # Procesar video
        counter.process_video()
        
        print("Procesamiento completado exitosamente!")
        
    except FileNotFoundError as e:
        print(f"Error: Archivo no encontrado - {e}")
    except RuntimeError as e:
        print(f"Error de runtime - {e}")
    except Exception as e:
        print(f"Error inesperado - {e}")
        raise


if __name__ == "__main__":
    main()