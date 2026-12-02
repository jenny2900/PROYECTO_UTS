# Explicación del proyecto para principiantes

Este documento explica, con palabras sencillas, qué hace cada parte del prototipo, cómo viaja el
dato desde el archivo CSV hasta el dashboard y qué objetivo cumple cada pieza. Solo describe lo
que realmente se hizo; las cifras vienen de los informes de la carpeta `reports/`.

## 1. ¿Qué hace el sistema, en una frase?

Lee 14 medidas de los sensores de un motor de gasolina, **adivina qué tipo de falla tiene**
(ninguna, mezcla rica, mezcla pobre o bajo voltaje) y, mirando si las emisiones de CO y HC superan
la norma colombiana, dice si el motor está en estado **Óptimo, Alerta o Crítico**. Además, da una
recomendación escrita.

## 2. ¿Qué hay en cada carpeta?

| Carpeta | Qué contiene |
|---|---|
| `data/raw/` | El archivo original `EngineFaultDB_Final.csv`. **Nunca se modifica.** |
| `data/processed/` | Datos ya trabajados: el dataset con la columna de estado y la división en entrenamiento y prueba. |
| `config/` | `umbrales.yaml`: los límites de CO y HC, con la norma de donde salen. Se pueden cambiar sin tocar el código. |
| `notebooks/` | Un solo notebook de Jupyter (`01_exploracion.ipynb`) para explorar los datos. |
| `src/` | El código del sistema: módulos `.py` comentados en español (se explican abajo). |
| `scripts/` | Programas que se ejecutan desde la terminal: preparar datos, entrenar y calcular el SUS. |
| `models/` | El modelo entrenado guardado (`mejor_modelo.joblib`). |
| `app/` | El dashboard web (`dashboard.py`), hecho con Streamlit. |
| `reports/` | Informes en Markdown, la tabla de comparación de modelos y las figuras. |
| `docs/` | Búsqueda de datasets, encuesta SUS y este documento. |
| `tests/` | Pruebas automáticas con pytest: comprueban que el código hace lo que debe. |

## 3. ¿Qué hace cada archivo de `src/`?

| Archivo | Qué hace | Objetivo |
|---|---|---|
| `config.py` | Guarda en un solo lugar las rutas de carpetas, la semilla (42) y los nombres de las fallas. | Todos |
| `exploracion.py` | Funciones para explorar **cualquier** CSV de motores: `cargar_dataset`, `inspeccionar`, `visualizar_estructura` y `generar_reporte`. | OE1 (entregable 1) |
| `datos.py` | Carga EngineFaultDB y comprueba que tenga las filas, columnas y conteos por clase del artículo. Si algo no coincide, se detiene. | OE1 |
| `etiquetado.py` | Aplica la regla de los 3 estados (Óptimo, Alerta, Crítico) a partir del tipo de falla y de CO/HC. | OE2 |
| `preprocesamiento.py` | Limpia duplicados, divide 70/30 y arma el Pipeline: rellenar vacíos → recortar valores extremos (IQR) → estandarizar. | OE2 |
| `balanceo.py` | SMOTE y el aumento con ruido gaussiano (este último se probó, pero no se usó porque no mejoró). | OE2 |
| `entrenamiento.py` | Define los 4 modelos y sus grillas, y ejecuta GridSearchCV. También tiene la validación por segmentos. | OE3 |
| `evaluacion.py` | Calcula las métricas, dibuja matrices de confusión, mide la latencia y lista qué clases se confunden. | OE3 |
| `prediccion.py` | Carga el modelo guardado y, para un registro nuevo, entrega el tipo de falla y el estado. | OE3/OE4 |
| `recomendaciones.py` | Plantillas de texto con causas posibles y acciones según la falla y la severidad. | OE4 |
| `sus.py` | Calcula el puntaje de la encuesta de usabilidad SUS. | Validación |

## 4. El viaje del dato: del CSV al dashboard

```
data/raw/EngineFaultDB_Final.csv
        │  (1) notebooks/01_exploracion.ipynb  → reports/eda.md y figuras         [OE1]
        ▼
scripts/preparar_datos.py
        │  (2) valida el archivo (src/datos.py)
        │  (3) agrega el estado de salud con la regla (src/etiquetado.py)         [OE2]
        │  (4) quita duplicados y divide 70 % entrenamiento / 30 % prueba
        ▼
data/processed/entrenamiento.csv  y  prueba.csv
        │
scripts/entrenar.py
        │  (5) para cada modelo: Pipeline = preprocesamiento + SMOTE + modelo       [OE3]
        │  (6) GridSearchCV con validación cruzada de 5 pliegues → mejores hiperparámetros
        │  (7) evaluación en la prueba: 4 clases y sistema en 3 estados; latencia
        │  (8) guarda el mejor (XGBoost) en models/mejor_modelo.joblib
        ▼
app/dashboard.py                                                                   [OE4]
        │  (9) el usuario ve una secuencia simulada o escribe valores en el formulario
        │ (10) modelo → tipo de falla; regla (CO, HC) → estado; plantillas → recomendación
        ▼
Pantalla: estado con color + ícono + texto, gráficas y recomendación
```

## 5. ¿Qué objetivo y qué entregable cumple cada parte?

| Objetivo / entregable | Dónde está |
|---|---|
| **OE1** – Selección del dataset | `docs/busqueda_y_seleccion_datasets.md` |
| **OE1** – Entregable 1: módulo de exploración reutilizable | `src/exploracion.py` (+ `tests/test_exploracion.py`) |
| **OE1** – Exploración del dataset | `notebooks/01_exploracion.ipynb`, `reports/eda.md`, `reports/eda_automatico.md`, figuras `eda_*.png` |
| **OE2** – Dataset etiquetado en 3 estados | `config/umbrales.yaml`, `src/etiquetado.py`, `data/processed/dataset_etiquetado.csv` |
| **OE2** – Preprocesamiento, división, SMOTE y aumento | `src/preprocesamiento.py`, `src/balanceo.py`, `scripts/preparar_datos.py`, `reports/preprocesamiento.md` |
| **OE3** – Entrenamiento y selección del modelo | `src/entrenamiento.py`, `src/evaluacion.py`, `scripts/entrenar.py`, `reports/comparacion_modelos.csv`, `models/mejor_modelo.joblib`, figuras `oe3_*.png` |
| **OE4** – Dashboard | `app/dashboard.py`, `src/prediccion.py`, `src/recomendaciones.py` |
| **Validación** | `reports/informe_validacion.md`, `docs/encuesta_SUS.md`, `src/sus.py`, `scripts/calcular_sus.py` |
| **Entregables técnicos** | `README.md`, `requirements.txt`, carpeta `tests/` |
| **Resumen para el documento** | `reports/resumen_resultados.md` |

## 6. Conceptos explicados con palabras simples

**Validación cruzada (k = 5).** En vez de probar el modelo una sola vez, se parte el conjunto de
entrenamiento en 5 pedazos. Se entrena con 4 y se prueba con el que sobra, y esto se repite 5
veces cambiando el pedazo de prueba. El resultado es el promedio. Es como hacer 5 parciales en
lugar de uno: la nota es más confiable. "Estratificada" significa que cada pedazo conserva la misma
proporción de cada clase.

**SMOTE.** Cuando una clase tiene menos ejemplos que otras, el modelo tiende a ignorarla. SMOTE
crea ejemplos "nuevos" de las clases con menos registros, tomando puntos intermedios entre un
registro real y sus vecinos parecidos. Se aplica **solo al entrenamiento**: los datos de prueba
siempre son reales. En este proyecto el desbalance era moderado y SMOTE casi no cambió el
resultado, pero se usa porque lo pide la propuesta.

**Aumento con ruido gaussiano.** Copiar algunos registros y moverlos un poquito al azar (2 % de la
variación normal de cada sensor), como si fueran lecturas un poco distintas. Se comparó con y sin
este aumento: no mejoró, así que no se usó en el modelo final.

**GridSearchCV.** Cada modelo tiene "perillas" (hiperparámetros), como el número de árboles. GridSearchCV
prueba **todas** las combinaciones de una lista pequeña de valores, evalúa cada una con validación
cruzada y se queda con la que da mejor F1. Es como probar todas las combinaciones de una receta
y quedarse con la más rica.

**Fuga de información.** Ocurre cuando el modelo "ve" de alguna forma la respuesta mientras
aprende, y por eso saca notas que no son reales. Aquí hubo dos casos que se evitaron o se midieron:
1. El estado (Óptimo/Alerta/Crítico) se define con CO y HC. Si se entrenara un modelo para predecir
   el estado usando CO y HC como entradas, el modelo solo copiaría la regla. Por eso el modelo
   predice el **tipo de falla** y el estado se calcula con la regla.
2. El dataset viene en bloques de 1.000 registros casi iguales. Al dividir al azar, el modelo ve en
   el entrenamiento registros "hermanos" de los de la prueba. Por eso se hizo una verificación
   extra dejando bloques completos fuera (sección 7).

**Matriz de confusión.** Una tabla que cruza lo real (filas) contra lo que dijo el modelo
(columnas). La diagonal son los aciertos; lo que está fuera de la diagonal muestra **con qué se
confunde** cada clase. Por ejemplo, permitió ver que casi todos los errores son entre mezcla pobre
y bajo voltaje.

**Accuracy, precision, recall y F1.**
- *Accuracy (exactitud):* de todos los registros, ¿cuántos acertó?
- *Precision:* de las veces que el modelo dijo "Crítico", ¿cuántas eran realmente Crítico?
- *Recall (sensibilidad):* de todos los casos realmente Crítico, ¿cuántos encontró?
- *F1:* combina precision y recall en un solo número (su media armónica). Es alto solo si los dos
  son altos.
- *Macro:* se calcula la métrica para cada clase y se promedia, para que todas las clases cuenten
  igual aunque tengan distinto tamaño.

**Latencia.** El tiempo que tarda el sistema en responder para **un** registro. Se midió 1.000 veces
y se tomó la mediana (el valor del medio), porque es menos sensible a pausas ocasionales del
computador. Resultado: 4,53 ms con el modelo y la regla (meta: menos de 100 ms).

## 7. ¿Qué se logró, sin exagerar?

- **Con el protocolo pedido en la propuesta** (división aleatoria 70/30), el sistema en 3 estados
  obtuvo accuracy 0,9999, precision macro 1,0000 y F1 macro 0,9999, con una latencia de 4,53 ms.
  **Cumple la meta.**
- **En 4 clases** (tipo de falla), el mejor modelo (XGBoost) obtuvo accuracy 0,7465 y F1 macro
  0,7551. **No llega** a 0,85. Casi todos sus errores son entre mezcla pobre y bajo voltaje, que en
  este dataset tienen lecturas casi idénticas.
- **Verificación más exigente** (bloques de datos que el modelo nunca vio): el sistema en 3 estados
  baja a accuracy 0,80 y F1 macro 0,74, y en 4 clases el resultado es como adivinar. Esto indica que
  el modelo aprende en buena parte a reconocer cada ensayo del laboratorio. El resultado alto **no
  garantiza** el mismo desempeño en un vehículo real.
- **Pendientes:** comparar con las cifras del artículo de EngineFaultDB y aplicar la encuesta SUS.

Por eso el dashboard muestra siempre el aviso: *"Las alertas son información de apoyo y no
reemplazan una revisión técnica especializada"*.
