# Informe de validación del prototipo

**Fuente de las cifras:** `scripts/entrenar.py` (semilla 42), con los resultados completos en
`reports/comparacion_modelos.csv` y `reports/resultados_oe3.json`. Conjunto de prueba:
**16.800 registros** (30 %), que el modelo no usó para entrenar ni para elegir hiperparámetros.
Tiempo total de entrenamiento y evaluación: **8,5 min** (meta: < 2 h), en un equipo de 4 núcleos.

## 1. Protocolo

| Elemento | Decisión |
|---|---|
| Qué predice el modelo | Tipo de falla (4 clases: normal, mezcla rica, mezcla pobre, bajo voltaje) |
| Cómo se obtiene el estado | Regla de `config/umbrales.yaml` aplicada a la predicción y a CO/HC medidos |
| Por qué no se entrena un clasificador directo de 3 estados | El estado se define con CO y HC, que también son entradas del modelo. Un clasificador directo "aprendería el umbral" (**fuga de información**) y sus métricas no dirían nada sobre la detección de fallas. Con la regla, el umbral es explícito y verificable, y el modelo solo aprende lo que no está en la norma: el tipo de falla. |
| Preprocesamiento | Imputación (mediana) → recorte IQR → StandardScaler → SMOTE (solo entrenamiento). Sin aumento con ruido (ver `reports/preprocesamiento.md`). |
| Búsqueda de hiperparámetros | **GridSearchCV**, validación cruzada estratificada k = 5, selección por F1 macro |
| Selección del modelo | Mayor F1 macro en CV; si la diferencia es < 0,005, gana el de menor latencia |
| Métricas de la meta | Sistema completo en 3 estados sobre la prueba: accuracy ≥ 0,85, precision macro ≥ 0,85, F1 macro ≥ 0,80, latencia < 100 ms |
| SVM | Grilla pequeña (6 combinaciones). Se midió ~19 s por ajuste con todo el entrenamiento, así que **no fue necesaria** la muestra de 25.000 filas. |

## 2. Resultados de la validación cruzada (entrenamiento, 4 clases)

| Modelo | Mejores hiperparámetros | Combinaciones | Accuracy | Precision macro | Recall macro | F1 macro (± desv.) | Tiempo GridSearch (s) |
|---|---|---|---|---|---|---|---|
| Random Forest | max_depth = None, min_samples_leaf = 5, n_estimators = 100 | 8 | 0,7462 | 0,7557 | 0,7557 | 0,7548 ± 0,0036 | 147 |
| **XGBoost** | learning_rate = 0,05, max_depth = 8, n_estimators = 500 | 8 | 0,7479 | 0,7572 | 0,7572 | **0,7566** ± 0,0012 | 63 |
| SVM | C = 100, gamma = 0,1 | 6 | 0,7470 | 0,7641 | 0,7602 | 0,7403 ± 0,0013 | 159 |
| MLP | alpha = 0,0001, capas ocultas = (128, 64) | 4 | 0,7485 | 0,7679 | 0,7611 | 0,7423 ± 0,0126 | 22 |

**Modelo seleccionado: XGBoost.** Tuvo el mayor F1 macro en CV. Random Forest quedó a solo
0,0018, dentro de la tolerancia de empate, y en ese caso se elige el más rápido: XGBoost
(3,0 ms frente a 6,2 ms).

## 3. Resultados en el conjunto de prueba

### 3.1 Tipo de falla (4 clases)

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 normal | F1 mezcla rica | F1 mezcla pobre | F1 bajo voltaje |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0,7454 | 0,7550 | 0,7549 | 0,7539 | 1,0000 | 1,0000 | 0,4940 | 0,5218 |
| **XGBoost** | 0,7465 | 0,7560 | 0,7559 | 0,7551 | 0,9999 | 0,9998 | 0,4988 | 0,5218 |
| SVM | 0,7493 | 0,7742 | 0,7637 | 0,7315 | 1,0000 | 1,0000 | 0,2947 | 0,6314 |
| MLP | 0,7485 | 0,7799 | 0,7635 | 0,7230 | 0,9997 | 0,9976 | 0,2539 | 0,6408 |

En 4 clases **ningún modelo alcanza** accuracy ≥ 0,85 ni F1 macro ≥ 0,80.

### 3.2 Sistema completo en 3 estados (métricas de la meta)

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Latencia del modelo, 1 registro (mediana, ms) |
|---|---|---|---|---|---|
| Random Forest | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 6,233 |
| **XGBoost** | 0,9999 | 1,0000 | 0,9999 | 0,9999 | 3,030 |
| SVM | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 2,059 |
| MLP | 0,9998 | 0,9998 | 0,9999 | 0,9998 | 1,319 |

- **Latencia del sistema completo** (modelo XGBoost + regla, tal como lo usa el dashboard):
  **4,53 ms** por registro (mediana de 1.000 repeticiones).
- XGBoost en 3 estados, por clase: Óptimo F1 0,9999 (3.664 registros), Alerta F1 1,0000
  (11.336), Crítico F1 1,0000 (1.800). Hubo **1 solo error** en 16.800 registros: un "Óptimo"
  clasificado como "Alerta" (figura `figures/oe3_matriz_confusion_3_estados.png`).

**Con el protocolo de la propuesta, el sistema cumple los 4 criterios** (accuracy y precision
macro ≥ 0,85, F1 macro ≥ 0,80 y latencia < 100 ms). **Estas cifras deben leerse junto con la
sección 5**, porque con este dataset son optimistas.

## 4. Análisis de errores

### 4.1 ¿Qué clases se confunden? (XGBoost, prueba, 4 clases)

| Real → Predicho | Registros | % de la clase real |
|---|---|---|
| Mezcla pobre → Bajo voltaje | 2.382 | 52,93 % |
| Bajo voltaje → Mezcla pobre | 1.875 | 44,64 % |
| Normal → Bajo voltaje | 1 | 0,02 % |
| Bajo voltaje → Mezcla rica | 1 | 0,02 % |

De los 4.259 errores, **4.257 (99,95 %) son confusiones entre mezcla pobre y bajo voltaje**.
Normal y mezcla rica se reconocen prácticamente sin errores en esta división.

### 4.2 ¿Por qué se confunden?

- **Mezcla pobre ↔ bajo voltaje:** en el dataset, 14 de los 15 segmentos de mezcla pobre tienen un
  segmento "gemelo" de bajo voltaje con estadísticas casi idénticas (diferencia máxima de medianas
  de 0,008–0,068 desviaciones estándar, frente a 0,72 entre segmentos distintos; ver
  `reports/eda.md`). Con estos 14 sensores, las dos fallas producen las mismas lecturas, así que
  ningún modelo puede separarlas de forma fiable: el resultado (~50 % de acierto entre ellas) es
  el de adivinar entre dos opciones. Es un límite de los datos, no del algoritmo.
- **Por qué no afecta el estado:** la mezcla pobre y el bajo voltaje son ambos "falla", así que
  confundirlos no cambia el estado (Alerta o Crítico lo decide la regla con CO y HC medidos). De
  los 4.259 errores de 4 clases, 4.258 no cambian el estado.
- **Cuándo falla el estado:** con la regla, el estado solo puede estar mal si el modelo confunde
  "normal" con "alguna falla". En la prueba eso pasó 1 vez.
- **Consecuencia práctica:** en el dashboard, la recomendación para mezcla pobre o bajo voltaje
  puede apuntar a la falla equivocada. Por eso esas recomendaciones incluyen una nota que lo
  advierte y sugiere revisar ambas causas.

## 5. Verificación de robustez: validación por segmentos

El dataset está formado por 56 segmentos de 1.000 registros tomados en condiciones casi constantes
(ver `reports/eda.md`). Con la división aleatoria 70/30, registros vecinos del mismo segmento quedan
en entrenamiento y en prueba, y el modelo puede **reconocer el ensayo en vez de la falla**.
Para medirlo, se repitió la evaluación con los mismos hiperparámetros, pero con validación cruzada
de 5 pliegues **dejando cada segmento completo en un solo pliegue** (`StratifiedGroupKFold`).
Esto simula datos de un ensayo que el modelo nunca vio.

| Modelo | 4 clases: accuracy | 4 clases: F1 macro | 3 estados: accuracy | 3 estados: precision macro | 3 estados: recall macro | 3 estados: F1 macro |
|---|---|---|---|---|---|---|
| Random Forest | 0,2505 | 0,2688 | 0,8115 | 0,7643 | 0,7892 | 0,7717 |
| **XGBoost** | 0,2406 | 0,2910 | 0,8032 | 0,7691 | 0,7727 | 0,7448 |
| SVM | 0,2875 | 0,3281 | 0,8278 | 0,8435 | 0,7835 | 0,7653 |
| MLP | 0,1766 | 0,1989 | 0,7269 | 0,6531 | 0,6677 | 0,6505 |

Referencia trivial: un "sistema" que siempre dice "hay falla" y aplica la regla obtiene en 3 estados
accuracy 0,7143, precision macro 0,4496 y F1 macro 0,5232.

**Interpretación:**
- En 4 clases el desempeño cae al nivel del azar (≈ 0,25). Mezcla pobre y bajo voltaje se
  **invierten** casi por completo (93–96 %; figura `figures/oe3_validacion_por_segmentos.png`):
  el segmento que queda fuera se parece a su gemelo de la otra clase, que sí estaba en el
  entrenamiento. Normal y mezcla rica tampoco se separan bien (recall 0,40 y 0,52).
- En 3 estados, XGBoost baja a accuracy 0,80, precision macro 0,77 y F1 macro 0,74: **no cumple la
  meta** en este escenario más exigente. Sigue por encima de la referencia trivial, sobre todo
  gracias a la regla de emisiones: el estado Crítico mantiene recall 0,97. El estado Óptimo es el
  más afectado: recall 0,46, porque muchos registros normales se marcan como Alerta.
- **Conclusión:** el 99,99 % de la sección 3.2 es válido para el protocolo de la propuesta
  (registros del mismo banco de pruebas y de las mismas condiciones de ensayo). **No** es una
  estimación de lo que pasaría con un vehículo o una condición de operación nuevos. Para eso, la
  cifra de referencia es la de esta sección. No se modificaron los datos para acercar ninguna de
  las dos cifras a la meta.

## 6. Comparación con los baselines del artículo de EngineFaultDB

**Pendiente.** Según el README del repositorio oficial del dataset
(github.com/Leo-Thomas/EngineFaultDB), el artículo evaluó regresión logística, árboles de decisión,
random forest, SVM, k vecinos más cercanos y una red neuronal feed-forward "under standard
configurations". Esta sesión de trabajo no tuvo acceso al texto del artículo (DOI
10.1109/ACCESS.2023.3331316). Por eso **no se reportan sus métricas**, para no inventar cifras.

Para completarlo, el equipo debe:
1. Copiar de la tabla de resultados del artículo, para cada clasificador, la métrica reportada y
   la página o el número de tabla.
2. Anotar el protocolo del artículo (división de datos y preprocesamiento), porque si no usa la
   misma división 70/30 la comparación es solo orientativa.
3. Compararla con la sección 3.1 de este informe (4 clases, que es lo que mide el artículo).

| Modelo (artículo) | Métrica del artículo | Fuente (tabla/página) | Este prototipo (4 clases, prueba) |
|---|---|---|---|
| Regresión logística | _pendiente_ | _pendiente_ | — (no evaluado) |
| Árbol de decisión | _pendiente_ | _pendiente_ | — (no evaluado) |
| Random Forest | _pendiente_ | _pendiente_ | accuracy 0,7454 · F1 macro 0,7539 |
| SVM | _pendiente_ | _pendiente_ | accuracy 0,7493 · F1 macro 0,7315 |
| k vecinos más cercanos | _pendiente_ | _pendiente_ | — (no evaluado) |
| Red neuronal feed-forward | _pendiente_ | _pendiente_ | MLP: accuracy 0,7485 · F1 macro 0,7230 |
| — | — | — | XGBoost: accuracy 0,7465 · F1 macro 0,7551 |

## 7. Dashboard (OE4): diseño de la interfaz y verificación

El dashboard (`app/dashboard.py`) se rediseñó con un estilo oscuro de relieve suave ("dark
neumorphism"). El cambio es **solo visual**: el modelo, la regla de los 3 estados, las predicciones
y las recomendaciones no cambiaron, así que las métricas de las secciones 2 a 6 siguen siendo válidas.

**Decisiones de diseño relacionadas con la validación:**

- **Accesibilidad del estado:** cada estado se comunica con **color + ícono + texto**, no solo con
  color: Óptimo en verde con un círculo con ✓, Alerta en ámbar con un triángulo con ! y Crítico en
  rojo con un octágono con ×. El azul neón del diseño es solo decorativo y nunca indica un estado.
- **Contraste** sobre el fondo `#1e2129` (fórmula de luminancia relativa de WCAG 2.x; el mínimo
  recomendado para texto es 4,5:1):

| Elemento | Color | Contraste |
|---|---|---|
| Estado Óptimo | `#4ade80` | 9,24:1 |
| Estado Alerta | `#fbbf24` | 9,64:1 |
| Estado Crítico | `#f87171` | 5,82:1 |
| Etiquetas pequeñas (gris) | `#8a92a3` | 5,15:1 |
| Texto principal | `#d6dae3` | 11,49:1 |

- **Avisos visibles:** se mantienen el aviso "Las alertas son información de apoyo y no reemplazan
  una revisión técnica especializada" y la nota que aclara que el "histórico" es una secuencia de
  registros del conjunto de prueba (el dataset no es una serie de tiempo).

**Verificación técnica realizada (Playwright, navegador Chromium):**

- Tarjeta de estado revisada en los **3 estados**, moviendo el deslizador a los registros 1
  (Óptimo), 46 (Alerta) y 227 (Crítico) de la secuencia simulada, en **escritorio (1280 px)** y
  **celular (390 px)**. En los 3 casos aparecen el ícono, el texto y el color esperados. El registro 46
  es Alerta con falla "Normal": es el caso de motor normal con CO o HC por encima del límite.
- Sin desplazamiento horizontal en ninguno de los dos anchos.
- Pruebas automáticas (`pytest`): 33 pruebas en verde.
- Figuras: `figures/oe4_dashboard_escritorio.png`, `figures/oe4_dashboard_movil_formulario.png` y
  `figures/oe4_dashboard_estados.png`.

Esta verificación es **técnica** (que la interfaz se vea y funcione como se diseñó). No reemplaza la
evaluación con usuarios de la sección 8.

## 8. Usabilidad (pendiente)

La evaluación de usabilidad todavía no se ha aplicado.

- **Instrumento:** cuestionario SUS de 10 ítems en español (`docs/encuesta_SUS.md`), con 5 tareas
  sobre el dashboard.
- **Cálculo:** `python scripts/calcular_sus.py docs/respuestas_SUS.csv` (meta: promedio ≥ 70).
- **Por completar:** fecha de aplicación, número y perfil de participantes, puntaje de cada
  participante, promedio, desviación estándar, comparación con la meta y observaciones (tareas en
  las que hubo dificultades).

| Participantes | Promedio SUS | Desviación | Mínimo | Máximo | ¿Cumple la meta (≥ 70)? |
|---|---|---|---|---|---|
| _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |

## 9. Limitaciones

1. Datos de **laboratorio** (un motor C14NE en banco de pruebas, según el repositorio del dataset),
   no de vehículos circulando.
2. Las métricas de la meta se obtienen con una división aleatoria que comparte segmentos entre
   entrenamiento y prueba. Con segmentos no vistos, el desempeño baja (sección 5).
3. Mezcla pobre y bajo voltaje no se pueden distinguir con estas 14 variables.
4. El límite normativo usado es el de los vehículos modelo 1985–1997; para otros modelos habría que
   cambiar los valores en `config/umbrales.yaml`.
5. Los baselines del artículo y la evaluación SUS están pendientes.
6. La tipografía Poppins del dashboard se descarga de Google Fonts; sin internet, el navegador usa
   una fuente de reemplazo (la interfaz sigue funcionando, pero se ve distinta a las capturas).
