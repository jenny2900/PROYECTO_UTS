# Dataset etiquetado y preprocesado (OE2)

_Generado por `scripts/preparar_datos.py` (semilla 42). Tiempo total: 42 s._

## 1. Etiquetado en 3 estados de salud

Reglas (`config/umbrales.yaml`):

| Estado | Regla |
|---|---|
| Óptimo | Clase 0 (normal) y emisiones dentro del límite |
| Alerta | Clase 1, 2 o 3 y emisiones dentro del límite; o clase 0 con CO o HC por encima del límite |
| Crítico | Clase 1, 2 o 3 y CO o HC por encima del límite |

- **Límite:** CO > 3.0 % o HC > 400 ppm. Fuente: Resolución 762 de 2022
  (MinAmbiente, Colombia), Tabla 29, vehículos de encendido por chispa modelo 1985–1997.
- **Lambda = 1** como referencia estequiométrica (Heywood, 2018); se usa para explicar las
  recomendaciones (lambda < 1 = mezcla rica, lambda > 1 = mezcla pobre), no para etiquetar.
- **Clase 0 con emisiones altas → Alerta:** no hay falla inducida, pero las emisiones superan la
  norma, así que el vehículo requiere revisión (decisión confirmada por el equipo).

### Distribución de los 3 estados (55.999 registros)

| Estado | registros | porcentaje |
|---|---|---|
| Óptimo | 12213.0 | 21.81 |
| Alerta | 37786.0 | 67.48 |
| Crítico | 6000.0 | 10.71 |

Ningún estado queda por debajo del 5 %, por lo que se continúa.

### Cruce tipo de falla × estado

| Fault | Óptimo | Alerta | Crítico |
|---|---|---|---|
| Bajo voltaje | 0 | 13001 | 1000 |
| Mezcla pobre | 0 | 14000 | 1000 |
| Mezcla rica | 0 | 6998 | 4000 |
| Normal | 12213 | 3787 | 0 |

## 2. Limpieza

- Nulos: 0 (ver `reports/eda.md`).
- Duplicados exactos eliminados antes de dividir: **1**. Quedan 55998 registros.

## 3. Pipeline de preprocesamiento (`src/preprocesamiento.py`)

| Paso | Qué hace | Por qué |
|---|---|---|
| `SimpleImputer(median)` | Rellena valores vacíos con la mediana | El dataset no tiene nulos, pero el formulario del dashboard podría recibir uno |
| `RecorteIQR(1,5)` | Recorta cada variable a [Q1 − 1,5·IQR, Q3 + 1,5·IQR] | Controla valores extremos **sin borrar registros**: en este problema un extremo puede ser la falla |
| `StandardScaler` | Media 0 y desviación 1 | SVM y MLP son sensibles a la escala |

Todos los pasos se ajustan **solo con el conjunto de entrenamiento** (dentro de cada pliegue en
la validación cruzada), para evitar la fuga de información.

## 4. División 70 % / 30 %

- `train_test_split` estratificado por **tipo de falla y estado a la vez**, `random_state=42`.
  Así ambos conjuntos tienen las mismas proporciones de las 4 clases y de los 3 estados.
- Entrenamiento: **39198** registros. Prueba: **16800** registros.

| Estado | % entrenamiento | % prueba |
|---|---|---|
| Óptimo | 21.81 | 21.81 |
| Alerta | 67.48 | 67.48 |
| Crítico | 10.71 | 10.71 |

**Limitación:** el dataset está formado por segmentos de 1.000 registros tomados en condiciones
casi constantes. Con una división aleatoria, registros vecinos del mismo segmento quedan en
entrenamiento y en prueba, lo que puede hacer que las métricas sean optimistas frente a un
vehículo nuevo. Se usa la división pedida en la propuesta y se deja anotada la limitación.

## 5. Balanceo con SMOTE y aumento con ruido gaussiano

- **SMOTE** (`random_state=42`) crea registros sintéticos de las clases minoritarias.
- **Aumento:** se copia el 50 % de los registros (ya balanceados) y se les suma ruido gaussiano
  con σ = 0,02 sobre datos estandarizados (2 % de la desviación de cada variable).
- Los dos se aplican **solo al entrenamiento**: se usan como pasos de un Pipeline de
  imbalanced-learn, que los ejecuta en `fit` y nunca al predecir ni al evaluar con la prueba.

Registros por clase en el conjunto de entrenamiento:

| Clase | original | con SMOTE | SMOTE + ruido |
|---|---|---|---|
| 0 – Normal | 11200 | 11200 | 16809 |
| 1 – Mezcla rica | 7698 | 11200 | 16774 |
| 2 – Mezcla pobre | 10500 | 11200 | 16851 |
| 3 – Bajo voltaje | 9800 | 11200 | 16766 |

## 6. Comparación con y sin aumento

Modelo base fijo: Random Forest (100 árboles, `random_state=42`), validación cruzada
estratificada de 5 pliegues sobre el conjunto de entrenamiento. Tipo de falla (4 clases).

| Configuración | Accuracy (media ± desv.) | F1 macro (media ± desv.) | Tiempo (s) |
|---|---|---|---|
| Sin balanceo | 0.7478 ± 0.0041 | 0.7558 ± 0.0040 | 7.8 |
| SMOTE (sin aumento) | 0.7456 ± 0.0022 | 0.7543 ± 0.0022 | 10.7 |
| SMOTE + aumento con ruido | 0.7428 ± 0.0044 | 0.7516 ± 0.0042 | 18.1 |

- Mejora del F1 macro por el aumento: **-0.0027** (desviación entre pliegues con SMOTE: 0.0022).
- **Decisión:** NO se usa el aumento con ruido en el entrenamiento final (OE3): el F1 macro bajó levemente con el aumento, así que no hay evidencia de que ayude y sí aumenta el tiempo de entrenamiento. SMOTE se mantiene, como pide la propuesta, aunque en esta comparación tampoco mejora frente a no balancear (el desbalance del dataset es moderado).
- Regla de decisión: el aumento se usa solo si la mejora media supera una desviación estándar de
  los pliegues. Queda guardada en `data/processed/config_preprocesamiento.json`.

## 7. Archivos generados (`data/processed/`)

| Archivo | Contenido |
|---|---|
| `dataset_etiquetado.csv` | 55.999 registros originales + columna `Estado` |
| `entrenamiento.csv` / `prueba.csv` | División 70/30 sin escalar: `registro` (fila en el CSV original), las 14 variables, `Fault` y `Estado` |
| `entrenamiento_smote.csv` | Entrenamiento preprocesado y balanceado con SMOTE (referencia; se regenera) |
| `entrenamiento_smote_ruido.csv` | Igual, más el aumento con ruido (referencia; se regenera) |
| `config_preprocesamiento.json` | Decisión sobre SMOTE y aumento que usa OE3 |
