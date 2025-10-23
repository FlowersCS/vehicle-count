# Sistema de Conteo de Vehículos

Un sistema completo de conteo de vehículos en tiempo real utilizando YOLOv8 para detección y ByteTrack para seguimiento, implementado en Python con OpenCV.

## Características Principales

- **Detección de Vehículos**: YOLOv8s para detectar coches, motocicletas, autobuses y camiones
- **Seguimiento Multi-Objeto**: ByteTrack para mantener identidades consistentes
- **Conteo Inteligente**: Sistema de línea virtual con prevención de doble conteo
- **Visualización en Tiempo Real**: Interfaz con estadísticas y trayectorias
- **Configuración Flexible**: Parámetros centralizados y fácilmente ajustables
- **Salida de Video**: Genera video procesado con anotaciones

## Estructura del Proyecto

```
vehicle-count/
├── main.py                 # Script principal
├── config.py               # Configuración centralizada
├── requirements.txt        # Dependencias del proyecto
├── README.md              # Documentación
├── utils/
│   ├── __init__.py
│   ├── video_utils.py     # Funciones para manejo de video
│   └── drawing_utils.py   # Funciones para visualización
├── videos/                # Videos de entrada
│   └── input_video.mp4
└── output/                # Videos procesados
    └── output_video.mp4
```

## Instalación

### 1. Clonar/Descargar el Proyecto

Asegúrate de tener todos los archivos en la estructura mostrada arriba.

### 2. Instalar Dependencias

```bash
# Instalar las dependencias principales
pip install ultralytics>=8.0.0
pip install opencv-python>=4.8.0
pip install numpy>=1.24.0
pip install matplotlib>=3.6.0

# O instalar todas las dependencias desde el archivo
pip install -r requirements.txt
```

### 3. Verificar Instalación

```python
# Verificar que YOLOv8 funciona
python -c "from ultralytics import YOLO; print('✓ Ultralytics instalado correctamente')"

# Verificar OpenCV
python -c "import cv2; print('✓ OpenCV instalado correctamente')"
```

## Configuración

### Ajustar Parámetros en `config.py`

```python
# Rutas de archivos
INPUT_VIDEO_PATH = "videos/input_video.mp4"  # Tu video de entrada
OUTPUT_VIDEO_PATH = "output/output_video.mp4"

# Coordenadas de la línea de conteo (ajustar según tu video)
LINE_START = (100, 400)   # Punto inicial (x, y)
LINE_END = (1180, 400)    # Punto final (x, y)

# Modelo YOLOv8 a utilizar
YOLO_MODEL = "yolov8s.pt"  # yolov8n.pt (rápido) o yolov8m.pt (preciso)

# Confianza mínima para detecciones
CONFIDENCE_THRESHOLD = 0.5

# Clases de vehículos COCO: [2=car, 3=motorcycle, 5=bus, 7=truck]
VEHICLE_CLASSES = [2, 3, 5, 7]
```

### Configurar la Línea de Conteo

1. **Abrir tu video** en un reproductor para ver las dimensiones
2. **Identificar dónde quieres contar** (ej. cruce de carretera)
3. **Ajustar coordenadas** en `config.py`:
   ```python
   LINE_START = (x1, y1)  # Coordenadas del punto inicial
   LINE_END = (x2, y2)    # Coordenadas del punto final
   ```

## Uso

### Ejecutar el Sistema

```bash
# Ejecutar el conteo de vehículos
python main.py
```

### Durante la Ejecución

- **Visualización**: Se abre una ventana mostrando el video procesado
- **Estadísticas**: Se imprimen en consola cada 100 frames
- **Interrumpir**: Presiona `Ctrl+C` o `Q` en la ventana de video
- **Salida**: El video procesado se guarda automáticamente

### Salida Esperada

```
Iniciando Sistema de Conteo de Vehículos
   Video entrada: videos/input_video.mp4
   Video salida: output/output_video.mp4
   Modelo: yolov8s.pt
   Línea de conteo: (100, 400) → (1180, 400)
------------------------------------------------------------
✓ Modelo YOLOv8 cargado: yolov8s.pt
📹 Video cargado: {'fps': 30.0, 'width': 1280, 'height': 720, ...}
🚗 Vehículo contado! ID: 1, Total: 1
🚗 Vehículo contado! ID: 3, Total: 2
Frame 100: FPS=25.3, Avg Process Time=39.2ms, Vehicles=5
...
✅ Procesamiento completado exitosamente!

📊 ESTADÍSTICAS FINALES:
   • Frames procesados: 1500
   • Vehículos contados: 47
   • Tiempo total: 95.2s
   • FPS promedio: 15.8
   • Tiempo promedio por frame: 63.4ms
   • Video guardado en: output/output_video.mp4
```

## Personalización

### Ajustar Visualización

```python
# En config.py
SHOW_VIDEO = True           # Mostrar video en tiempo real
SHOW_TRAJECTORIES = True    # Mostrar trayectorias de vehículos
SHOW_TRACK_IDS = True       # Mostrar IDs de seguimiento
DEBUG_MODE = True           # Información detallada en consola

# Colores (BGR format)
BBOX_COLOR = (255, 0, 0)    # Azul para bounding boxes
LINE_COLOR = (0, 255, 0)    # Verde para línea de conteo
TRACK_COLOR = (0, 255, 255) # Amarillo para trayectorias
```

### Optimización de Performance

```python
# Para mayor velocidad
YOLO_MODEL = "yolov8n.pt"           # Modelo más pequeño
CONFIDENCE_THRESHOLD = 0.6          # Mayor confianza = menos detecciones
SHOW_VIDEO = False                  # No mostrar video en tiempo real
TRAJECTORY_LENGTH = 10              # Trayectorias más cortas

# Para mayor precisión  
YOLO_MODEL = "yolov8m.pt"           # Modelo más grande
CONFIDENCE_THRESHOLD = 0.3          # Menor confianza = más detecciones
```

## Resolución de Problemas

### Errores Comunes

1. **"No such file or directory: videos/input_video.mp4"**
   ```bash
   # Crear la carpeta y colocar tu video
   mkdir -p videos
   # Copiar tu video a videos/input_video.mp4
   ```

2. **"Import cv2 could not be resolved"**
   ```bash
   pip install opencv-python
   ```

3. **"Import ultralytics could not be resolved"**
   ```bash
   pip install ultralytics
   ```

4. **Performance lento**
   - Usar `yolov8n.pt` en lugar de `yolov8s.pt`
   - Aumentar `CONFIDENCE_THRESHOLD` a 0.6-0.7
   - Desactivar `SHOW_VIDEO = False`

### Verificar GPU (Opcional)

```python
import torch
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"Dispositivo: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

## Interpretación de Resultados

### Métricas del Video Procesado

- **Bounding Boxes Azules**: Vehículos detectados con ID y confianza
- **Línea Verde**: Línea de conteo virtual  
- **Trayectorias Amarillas**: Historial de movimiento de cada vehículo
- **Contador Verde**: Número total de vehículos que cruzaron la línea
- **Estadísticas Esquina**: Frame actual, FPS, tiempo de procesamiento

### Criterios de Conteo

- Un vehículo se cuenta **solo una vez** al cruzar la línea
- El sistema usa el **centroide** del bounding box para detectar cruce
- **Prevención de doble conteo** mediante IDs únicos
- Funciona en **ambas direcciones** de cruce

## Licencia

Proyecto de código abierto para fines educativos y de investigación.

## Referencia

Video tutorial: https://www.youtube.com/watch?v=SVlyGX5_mBc
