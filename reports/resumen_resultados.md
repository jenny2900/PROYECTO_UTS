# Resumen de resultados del prototipo

Cifras clave para el documento de trabajo de grado. Todas provienen de ejecuciones reales:
`notebooks/01_exploracion.ipynb`, `scripts/preparar_datos.py` y `scripts/entrenar.py`
(semilla 42). El detalle está en `eda.md`, `preprocesamiento.md` e `informe_validacion.md`.

## 1. Datos

- EngineFaultDB (Vergara et al., 2023): **55.999 registros**, 14 variables, sin nulos y con
  1 fila duplicada (se eliminó). Quedaron 55.998 registros.
- Conteos por clase verificados contra el artículo: 16.000 / 10.998 / 15.000 / 14.001.
- Hallazgo: el dataset está formado por 56 segmentos de 1.000 registros. Los segmentos de
  **bajo voltaje** repiten casi exactamente a los de **mezcla pobre**.

## 2. Distribución de clases

### Tipo de falla (dataset original)

| Clase | Tipo de falla | Registros | % |
|---|---|---|---|
| 0 | Normal | 16.000 | 28,57 |
| 1 | Mezcla rica | 10.998 | 19,64 |
| 2 | Mezcla pobre | 15.000 | 26,79 |
| 3 | Bajo voltaje | 14.001 | 25,00 |

### Estado de salud (3 estados; límites de la Resolución 762 de 2022: CO 3,0 %, HC 400 ppm)

| Estado | Registros | % |
|---|---|---|
| Óptimo | 12.213 | 21,81 |
| Alerta | 37.786 | 67,48 |
| Crítico | 6.000 | 10,71 |

División estratificada 70/30: entrenamiento 39.198 registros, prueba 16.800 registros.

## 3. Preprocesamiento: con y sin aumento (Random Forest base, CV k = 5, 4 clases)

| Configuración | Accuracy | F1 macro |
|---|---|---|
| Sin balanceo | 0,7478 ± 0,0041 | 0,7558 ± 0,0040 |
| SMOTE | 0,7456 ± 0,0022 | 0,7543 ± 0,0022 |
| SMOTE + ruido gaussiano | 0,7428 ± 0,0044 | 0,7516 ± 0,0042 |

Decisión: se usa SMOTE y **no** el aumento con ruido, porque no mejoró el resultado.

## 4. Comparación de los 4 modelos (GridSearchCV, CV estratificada k = 5)

| Modelo | F1 macro CV | Prueba 4 clases: accuracy | Prueba 4 clases: F1 macro | Sistema 3 estados: accuracy | Sistema 3 estados: precision macro | Sistema 3 estados: F1 macro | Latencia del modelo (ms) |
|---|---|---|---|---|---|---|---|
| Random Forest | 0,7548 | 0,7454 | 0,7539 | 1,0000 | 1,0000 | 1,0000 | 6,233 |
| **XGBoost (elegido)** | **0,7566** | 0,7465 | 0,7551 | 0,9999 | 1,0000 | 0,9999 | 3,030 |
| SVM | 0,7403 | 0,7493 | 0,7315 | 1,0000 | 1,0000 | 1,0000 | 2,059 |
| MLP | 0,7423 | 0,7485 | 0,7230 | 0,9998 | 0,9998 | 0,9998 | 1,319 |

Tiempo total de entrenamiento y evaluación: **8,5 min** (meta: < 2 h).

## 5. Sistema en 3 estados (XGBoost + regla) frente a la meta

| Criterio | Meta | Protocolo de la propuesta (70/30) | Verificación por segmentos no vistos |
|---|---|---|---|
| Accuracy | ≥ 0,85 | **0,9999** ✔ | 0,8032 ✘ |
| Precision macro | ≥ 0,85 | **1,0000** ✔ | 0,7691 ✘ |
| F1 macro | ≥ 0,80 | **0,9999** ✔ | 0,7448 ✘ |
| Latencia (1 registro, mediana de 1.000) | < 100 ms | **4,53 ms** ✔ (modelo + regla) | — |

- Con el protocolo de la propuesta, la meta **se cumple**. El 99,95 % de los errores en 4 clases son
  confusiones entre mezcla pobre y bajo voltaje, que no cambian el estado.
- Con segmentos que el modelo no vio, la meta **no se cumple**. En 4 clases el resultado cae al
  nivel del azar (accuracy 0,24). Por eso el resultado de 99,99 % no debe presentarse como el
  desempeño esperado en un vehículo nuevo (ver `informe_validacion.md`, sección 5).
- Referencia trivial ("siempre hay falla" + regla): accuracy 0,7143, F1 macro 0,5232.

## 6. Baselines del artículo de EngineFaultDB

**Pendiente.** El artículo evaluó regresión logística, árboles de decisión, random forest, SVM,
k vecinos más cercanos y una red neuronal feed-forward (según el README del repositorio oficial).
No se tuvo acceso al texto del artículo para tomar sus métricas, así que no se reportan cifras.
La tabla para completar está en `informe_validacion.md`, sección 6.

## 7. Usabilidad

Pendiente de aplicar la encuesta SUS (`docs/encuesta_SUS.md`; meta ≥ 70).

## 8. Lista de figuras para el documento

| # | Archivo (`reports/figures/`) | Contenido | Objetivo |
|---|---|---|---|
| 1 | `eda_balance_clases.png` | Registros por tipo de falla | OE1 |
| 2 | `eda_histogramas.png` | Distribución de las 14 variables | OE1 |
| 3 | `eda_cajas_por_clase.png` | Diagramas de caja de cada variable por tipo de falla | OE1 |
| 4 | `eda_correlaciones.png` | Matriz de correlación de Pearson | OE1 |
| 5 | `eda_importancia_preliminar.png` | Información mutua e importancia en Random Forest básico | OE1 |
| 6 | `oe3_comparacion_modelos.png` | Métricas de los 4 modelos: 4 clases y sistema en 3 estados | OE3 |
| 7 | `oe3_f1_por_clase.png` | F1 por tipo de falla y modelo | OE3 |
| 8 | `oe3_matrices_confusion_4_clases.png` | Matrices de confusión de los 4 modelos (prueba) | OE3 |
| 9 | `oe3_matriz_confusion_3_estados.png` | Matriz de confusión del sistema en 3 estados (prueba) | OE3 |
| 10 | `oe3_validacion_por_segmentos.png` | Matrices de confusión con segmentos no vistos | OE3 |
| 11 | `oe4_dashboard_escritorio.png` | Dashboard: monitoreo simulado (escritorio) | OE4 |
| 12 | `oe4_dashboard_movil_formulario.png` | Dashboard: formulario y recomendación (celular) | OE4 |
| 13 | `oe4_dashboard_estados.png` | Dashboard: tarjeta de estado en Óptimo, Alerta y Crítico | OE4 |
