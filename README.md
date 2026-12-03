# Detección de vehículos con YOLO11 y alerta por vehículo parado

Proyecto final de *Applications of Soft Computing* (Universidad de Sevilla), Track B: detección de objetos en tiempo real.
Autora: Aitana Carracedo Cidoncha. Profesor: James Brian Romaine.
Repositorio: https://github.com/Aiitana47/Aitana-Carracedo-Track-B

El sistema detecta tres clases (`Cars`, `Large vehicle`, `Motorcycle`) en vídeos de tráfico grabados con cámara fija. Sigue cada vehículo con BoT-SORT (`botsort.yaml` de Ultralytics) y avisa cuando uno lleva 10 segundos sin moverse. Compara un detector clásico, HOG + SVM, con tres tamaños de YOLO11 entrenados en las mismas condiciones.

## Resultados

Test: 198 imágenes de 3 vídeos que el modelo no había visto, con 2.458 vehículos. Cada cifra es la media ± desviación típica de 3 semillas. Una detección es correcta si acierta la clase y su solape (IoU) con la caja real es de 0,75 o más.

| Modelo | mAP@0,75 | mAP@0,5 | mAP@0,5:0,95 | F1 por imagen | FPS (Tesla T4) |
|---|---|---|---|---|---|
| HOG + SVM | 0,001 (AP propio) | — | — | 0,009 | 0,3 |
| yolo11n | 0,459 ± 0,023 | 0,684 ± 0,013 | 0,426 ± 0,027 | 0,582 ± 0,014 | 69 ± 7 |
| yolo11s | 0,467 ± 0,031 | 0,647 ± 0,023 | 0,441 ± 0,022 | 0,641 ± 0,026 | 73 ± 1 |
| yolo11m | **0,492 ± 0,012** | 0,692 ± 0,030 | 0,458 ± 0,016 | 0,624 ± 0,014 | 36 ± 1 |

- **Los tres YOLO11 funcionan en tiempo real.** La asignatura pide 15 FPS o más. `yolo11s` da casi la misma precisión que `yolo11m` al doble de velocidad, y la diferencia entre los dos es menor que la que hay entre semillas.
- **Mejora frente al baseline.** `yolo11m_s0` mejora el F1 por imagen de HOG + SVM en 0,627. El intervalo de confianza del 95 % es [0,599, 0,656] sorteando imágenes y [0,339, 0,690] sorteando los 3 vídeos de test.
- **HOG + SVM casi no detecta nada**, aun ajustado en validación: AP de 0,001 con un solape de 0,75 y de 0,012 con 0,5. Las cajas reales son pequeñas y de tamaños muy variados (mediana de 21 × 38 píxeles), y una ventana de proporción fija encaja mal con ellas.
- **Resultados por clase** (`yolo11m_s0`):

| Clase | AP@0,75 | Precisión | Recall |
|---|---|---|---|
| Cars | 0,625 | 0,844 | 0,832 |
| Large vehicle | 0,687 | 0,802 | 0,665 |
| Motorcycle | **0,205** | 0,762 | **0,379** |

  Precisión y recall se miden con IoU 0,5 y con la confianza que da el mejor F1. La moto es la clase débil: cuando el modelo dice que hay una suele acertar, pero se le escapan muchas.

- **Resultados por vídeo de test** (`yolo11m_s0`, F1 por imagen): `4K-Road-traffic-SnapYT` 0,705 (120 imágenes), `Sysvideo-4K-8-SnapYT` 0,650 (48) y `A-Ride-To-SnapYT` 0,340 (30).
- **Errores de `yolo11m_s0` en test** (confianza ≥ 0,25): 1.042 en total.
  - 489 cajas mal encuadradas (47 %).
  - 252 vehículos no detectados (24 %).
  - 180 vehículos con la clase equivocada (17 %). De ellos, 172 son confusiones entre coche y vehículo grande.
  - 121 detecciones donde no hay vehículo (12 %).
- **Alerta:** con N = 300 fotogramas y r = 0,5, la regla acierta 2 de 2 vehículos parados en el vídeo de demostración (`demo_tracking_final.mp4`), con 0 falsas alertas por minuto y un retardo de 10 s.

## Archivos

| Archivo | Qué es |
|---|---|
| `Aitana Carracedo Cidoncha Track B.pdf` | Informe del proyecto (plantilla de la asignatura) |
| `Video ASC Final.mp4` | Vídeo explicativo del proyecto (1 minuto). Solo en la entrega por EVUS |
| `demo_tracking_final.mp4` | Ejemplo del funcionamiento: detección con `yolo11m_s0`, seguimiento con BoT-SORT y alertas por vehículo parado sobre un vídeo de 60 s. Solo en la entrega por EVUS |
| `Proyecto_Tracking_v4.ipynb` | Cuaderno de Colab con todo el proceso, sin salidas |
| `figuras_v4/` | Figuras del informe |
| `refs.bib` | Bibliografía del informe |
| `README.md` | Este archivo |

Los dos vídeos no están en este repositorio porque superan el tamaño máximo que admite GitHub. Se encuentran solo en la entrega por EVUS.

## Cómo repetir los resultados

1. Abre `Proyecto_Tracking_v4.ipynb` en Google Colab con una GPU T4.
2. Guarda la clave de Roboflow en los secretos de Colab con el nombre `ROBOFLOW_API_KEY`.
3. Comprueba que en la celda de configuración pone `VERSION = 4`.
4. Ejecuta las celdas de arriba abajo. El cuaderno:
   - descarga los datos;
   - elige los hiperparámetros con validación (sección 6.1);
   - entrena los nueve modelos;
   - los evalúa en test.

   Los pesos se guardan en Google Drive (`tracking_project/runs_v4`). Si un modelo ya tiene `best.pt`, no se vuelve a entrenar. La configuración elegida se guarda en `runs_v4/config_entrenamiento.json`.
5. Para la alerta, sube el vídeo a `/content` y pon su nombre en `SRC_RAW`. El seguimiento está en la sección 12 y el barrido de N y r en la 13.

Software: Google Colab, Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.208. Algunas comprobaciones posteriores se hicieron con Ultralytics 8.4.215 en CPU, con los mismos resultados.

## Datos

- Roboflow: proyecto `traffic-detection-vqsu9`, **versión 4**, formato YOLOv11.
- Origen: vídeos de tráfico de YouTube, grabados con cámara fija. La asignatura pide grabar con el móvil; el profesor autorizó por correo usar estos vídeos.
- Fotogramas: uno por segundo.
- Reparto: cada vídeo va entero a un solo conjunto, decidido antes de extraer los fotogramas.
- Preparación: los tres conjuntos se orientan automáticamente y se estiran a 640 × 640. Los aumentos se aplican solo en entrenamiento: tres versiones por imagen, con giros de ±15°, brillo de ±15 %, desenfoque de hasta 0,9 px y ruido en el 0,1 % de los píxeles.

| Conjunto | Vídeos | Imágenes | Cars | Large vehicle | Motorcycle |
|---|---|---|---|---|---|
| Entrenamiento | 3 | 448 originales (1.344 con aumentos) | 15.565 | 2.001 | 1.786 |
| Validación | 2 | 167 | 822 | 471 | 226 |
| Test | 3 | 198 | 1.952 | 419 | 87 |

Las cifras de entrenamiento incluyen los aumentos. Los vídeos de test son `4K-Road-traffic-SnapYT`, `A-Ride-To-SnapYT` y `Sysvideo-4K-8-SnapYT`.

Reglas de etiquetado:
- La caja se ajusta a la parte visible del vehículo.
- Se etiqueta un vehículo si se ve al menos la mitad.
- `Cars`: turismos y todoterrenos.
- `Large vehicle`: autobuses, camiones y furgonetas grandes.
- `Motorcycle`: motos y ciclomotores, con su conductor.

Partí de las cajas que propone Roboflow y las corregí a mano.

## Método

- **Modelos:** `yolo11n`, `yolo11s` y `yolo11m`, preentrenados con COCO. Tienen 2,6, 9,5 y 20,1 millones de parámetros, según `YOLO(m).info()`.
- **Entrenamiento:** semillas 0, 1 y 2, `deterministic=True`, imágenes de 640, lote de 16, hasta 50 épocas, y parada si no mejora en 10. Es la misma regla para todos, así que el número real de épocas cambia de un entrenamiento a otro. Regularización: la de Ultralytics por defecto (penalización de pesos 0,0005, aumentos y parada temprana).
- **Hiperparámetros:** elegidos solo con validación, usando `yolo11n` con la semilla 0. La configuración elegida se aplica igual a los tres tamaños.

| Configuración | mAP@0,75 valid |
|---|---|
| base (optimizador automático, paciencia 100) | 0,270 |
| parada (paciencia 10) | 0,260 |
| **lr_bajo_parada** (AdamW, lr0 0,0002, paciencia 10) | **0,366** |
| lr_bajo_congelado_parada (lo anterior y las 10 primeras capas congeladas) | 0,319 |

- **Modelo elegido:** el mejor entrenamiento en validación (`yolo11m_s0`, 0,390) se usa para la demostración y el análisis de errores. Test se evalúa una sola vez.
- **Baseline HOG + SVM:**
  - imagen en blanco y negro, 9 orientaciones, celdas de 8 × 8 y bloques de 2 × 2;
  - ventana de 64 × 128 (ancho por alto) que avanza de 16 en 16 píxeles sobre la imagen ampliada a las escalas 1, 2 y 3; las cajas se devuelven a la imagen de 640 × 640;
  - 27.244 recortes de entrenamiento (19.352 de vehículos y 7.892 de fondo);
  - `LinearSVC` con C = 0,1, que converge en 19 iteraciones;
  - C y escalas elegidos en validación entre cuatro combinaciones (todas con AP@0,75 de 0,000);
  - eliminación de cajas repetidas (NMS) con umbral 0,3.

  El apéndice A del informe compara esta configuración con la de Dalal y Triggs (2005).
- **Métricas:**
  - mAP de Ultralytics;
  - AP@0,75 propio, con las tres clases en una misma curva;
  - F1 por imagen con confianza 0,25;
  - FPS de todo el proceso en la T4;
  - *bootstrap* pareado con 1.000 remuestreos, sorteando imágenes y también vídeos enteros;
  - para la alerta, vehículos parados detectados, falsas alertas por minuto y retardo.

## Regla de alerta

Un vehículo seguido por BoT-SORT dispara una alerta si su centro no se aleja más de r anchos de caja de la posición inicial durante N fotogramas seguidos.

| N | Presentes | r = 0,25 | r = 0,5 | r = 1,0 | r = 2,0 |
|---|---|---|---|---|---|
| 90 | 91 | 7 | 16 | 32 | 49 |
| 150 | — | — | 6 | — | — |
| 300 | 14 | 2 | **2** | 2 | 3 |

Con N = 90 (3 s) salían 16 alertas, la mayoría de coches que avanzaban despacio. Con **N = 300 (10 s) y r = 0,5** quedan 2, que son los dos vehículos aparcados. Este punto se eligió mirando el mismo vídeo en el que se evalúa, así que falta confirmarlo con otro.

## Limitaciones

- Hay pocos vídeos por conjunto. El resultado cambia mucho de un vídeo a otro, y el intervalo calculado por vídeos es ancho.
- HOG + SVM, aun ajustado en validación, casi no detecta estos vehículos pequeños. Solo se probaron cuatro combinaciones.
- Partí de las cajas que propone Roboflow, y el límite entre coche y vehículo grande no está bien definido.
- La moto tiene pocos ejemplos distintos y un recall bajo.
- El estirado a 640 × 640 deforma los vehículos. Lo exige la asignatura.
- Los hiperparámetros se eligieron con una sola semilla.
- El seguidor parte un mismo vehículo en varios trozos (531 identificadores en 60 s), y la regla de alerta no se ha probado en otro vídeo.

## Licencias

Ultralytics YOLO se distribuye con licencia AGPL-3.0. Los vídeos son de terceros y se usan con permiso del profesor.

## Referencias

1. Dalal, N. y Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR. doi:10.1109/CVPR.2005.177
2. Redmon, J., Divvala, S., Girshick, R. y Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. CVPR. doi:10.1109/CVPR.2016.91
3. Everingham, M. et al. (2010). The Pascal Visual Object Classes (VOC) Challenge. IJCV 88(2). doi:10.1007/s11263-009-0275-4
4. Padilla, R. et al. (2021). A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit. Electronics 10(3), 279. doi:10.3390/electronics10030279
5. Aharon, N., Orfaig, R. y Bobrovsky, B.-Z. (2022). BoT-SORT: Robust Associations Multi-Pedestrian Tracking. arXiv:2206.14651
6. Khanam, R. y Hussain, M. (2024). YOLOv11: An Overview of the Key Architectural Enhancements. arXiv:2410.17725
