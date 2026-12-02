# CLAUDE.md — Contexto del proyecto

## Trabajo de grado
- **Institución:** Unidades Tecnológicas de Santander (UTS).
- **Programa:** Tecnología en Desarrollo de Sistemas Informáticos.
- **Título:** "Desarrollo de un sistema de análisis y detección de anomalías en señales automotrices
  mediante técnicas de aprendizaje automático".
- **Fase:** PROTOTIPO INICIAL. El equipo es principiante y debe **sustentar cada decisión**.

## Reglas de trabajo
- Entregar **solo lo que pide la propuesta**, sin funcionalidades extra.
- **No inventar datos ni cifras.** Si falta el archivo de datos, detenerse y avisar.
  Toda cifra de un informe debe salir de una ejecución real del código.
- **No manipular los datos para forzar la meta.** Si no se alcanza, se reporta tal cual.
- Código **comentado en español**. Notebooks de Jupyter **solo para la exploración**;
  el resto en módulos `.py`.
- Semilla fija: **42**.
- Commits pequeños con mensajes en español.

## Stack
Python 3.11, pandas, scikit-learn, xgboost, imbalanced-learn, streamlit, plotly, pytest,
jupyter y nbconvert (más matplotlib/seaborn para figuras estáticas). **Sin Optuna.**

## Datos
- `data/raw/EngineFaultDB_Final.csv` — EngineFaultDB (Vergara et al., 2023, *IEEE Access*,
  DOI 10.1109/ACCESS.2023.3331316). 55.999 registros, 14 variables: MAP, TPS, Force, Power, RPM,
  consumo L/h, consumo L/100km, Speed, CO, HC, CO2, O2, Lambda y AFR.
- Clases del artículo (columna `Fault`): 0 = normal, 1 = mezcla rica, 2 = mezcla pobre,
  3 = bajo voltaje. Conteos esperados y verificados: 16000 / 10998 / 15000 / 14001.
- La búsqueda y comparación de datasets está en `docs/busqueda_y_seleccion_datasets.md`
  (**no modificar**; se enlaza desde el README).

## Objetivos específicos
- **OE1 – Selección y exploración:** módulo reutilizable `src/exploracion.py` (entregable 1),
  notebook `notebooks/01_exploracion.ipynb` que lo usa, figuras en `reports/figures/`, `reports/eda.md`.
- **OE2 – Dataset etiquetado en 3 estados y preprocesado:** reglas en `config/umbrales.yaml`
  (cada umbral con su fuente), Pipeline (limpieza, outliers IQR, StandardScaler), división
  estratificada 70/30 (semilla 42), SMOTE solo en entrenamiento, aumento con ruido gaussiano leve
  y comparación con/sin aumento. Salidas en `data/processed/` y `reports/preprocesamiento.md`.
- **OE3 – Entrenamiento y selección:** Random Forest, XGBoost, SVM y MLP; StratifiedKFold k=5;
  **solo GridSearchCV**. SVM con grilla pequeña y, si hace falta, muestra estratificada de
  máx. 25.000 filas (documentado). Entrenamiento total < 2 h. Métricas: accuracy, precision,
  recall y F1 (macro y por clase), matriz de confusión, latencia de 1 registro (mediana de
  1000 repeticiones, ms). Comparación con los baselines del artículo y análisis de errores.
  Salidas: `reports/comparacion_modelos.csv`, figuras, `models/mejor_modelo.joblib`.
- **OE4 – Dashboard Streamlit en español:** estado (óptimo/alerta/crítico) con color + ícono + texto;
  gráficas plotly del "histórico" (con nota visible: es una secuencia de registros del conjunto de
  prueba que simula monitoreo, el dataset no es serie de tiempo); formulario para predecir;
  recomendaciones por plantilla; diseño responsive; aviso: "Las alertas son información de apoyo
  y no reemplazan una revisión técnica especializada".

## Diseño visual del dashboard (dark neumorphism)
- Tema base en `.streamlit/config.toml`; el resto con CSS en `aplicar_estilos()` de `app/dashboard.py`
  (constantes `FONDO`, `TEXTO`, `GRIS`, `NEON`, `RELIEVE`, `HUNDIDO`). Los cambios de diseño
  **no tocan** la lógica, el modelo, las predicciones ni las recomendaciones.
- Fondo uniforme `#1e2129`; las tarjetas usan el mismo color y se distinguen por relieve
  (`8px 8px 18px #121419, -6px -6px 16px #2a2e39`, bordes de 20–24 px). Hundidos
  (`inset 4px 4px 8px #14161c, inset -4px -4px 8px #282c36`): aviso, nota, deslizador, gráficas,
  pestañas y campos. Pestañas tipo pastilla: la activa en relieve con texto neón.
- Tipografía Poppins (títulos 500, texto 300, números de métricas 26 px peso 300).
  Etiquetas pequeñas en gris `#8a92a3` (contraste 5,15:1 con el fondo).
- Acento azul neón `#00d4ff` con brillo: **solo decorativo, nunca indica un estado**.
- Estado = **color + ícono SVG + texto**: Óptimo `#4ade80` (círculo con ✓), Alerta `#fbbf24`
  (triángulo con !), Crítico `#f87171` (octágono con ×); contraste ≥ 4,5:1. Se muestra en una
  tarjeta grande con medidor tipo termostato (anillo neón con perilla, decorativo).
- Métricas CO, HC y Lambda en tarjetas con ícono neón y el límite/referencia visible.
  Recomendación en tarjeta con ícono circular hundido. Sin emoji en la interfaz.
- Gráficas plotly con fondo transparente y línea neón; límites CO/HC en rojo; la etiqueta
  "Lambda = 1 (ideal)" va fuera del área de datos (arriba a la derecha).
- Capturas (se muestran en el README): `reports/figures/oe4_dashboard_escritorio.png` (1280 px),
  `oe4_dashboard_estados.png` (3 estados) y
  `oe4_dashboard_movil_formulario.png` (390 px), generadas con Playwright. Verificado en los
  3 estados (registros 1, 46 y 227 de la secuencia) en escritorio y celular.

## Reglas de etiquetado (3 estados de salud)
- **Óptimo:** clase 0 y emisiones dentro del límite.
- **Alerta:** clase 1, 2 o 3 y emisiones dentro del límite; **también** clase 0 con CO o HC
  por encima del límite (decisión confirmada por el equipo).
- **Crítico:** clase 1, 2 o 3 y CO o HC por encima del límite.
- **Límite:** Resolución 762 de 2022 (MinAmbiente, Colombia), Tabla 29, vehículos de encendido
  por chispa modelo 1985–1997: CO 3,0 % y HC 400 ppm (configurable).
- **Lambda = 1:** referencia estequiométrica (Heywood, 2018).

## Decisiones de modelado confirmadas
1. El modelo predice el **tipo de falla (4 clases)**. El **estado de salud (3 estados)** se obtiene
   aplicando la regla de `config/umbrales.yaml` a CO y HC medidos.
2. No se entrena un clasificador directo de 3 estados: CO y HC definen la etiqueta y también serían
   entradas (**fuga de información**). Se documenta en el informe.
3. Se evalúa el **sistema completo** en 3 estados (predicción del modelo + regla) contra la etiqueta
   real del conjunto de prueba. Esas métricas son las de la meta.
4. **Criterios:** accuracy ≥ 85 % **y** precision macro ≥ 85 %, F1 macro ≥ 0,80, latencia < 100 ms.
5. Baselines del artículo: se buscan en la fuente original y se citan; nunca se inventan.

## Validación y entregables
- `docs/encuesta_SUS.md` (10 ítems) + `src/sus.py` / `scripts/calcular_sus.py` (meta ≥ 70).
- `reports/informe_validacion.md` (métricas, errores, sección de usabilidad pendiente).
- `reports/resumen_resultados.md` (cifras clave y lista de figuras).
- `docs/explicacion_del_proyecto.md` (guía para principiantes).
- `README.md` con instalación paso a paso en Windows + VS Code; `requirements.txt` con versiones fijas.
- Pruebas pytest: exploración, preprocesamiento, etiquetado, predicción y SUS.
- Al final: push a la rama de trabajo y Pull Request hacia `main`.

## Estado actual (prototipo entregado)
- Modelo elegido: XGBoost. Sistema en 3 estados (protocolo 70/30): accuracy 0,9999, precision
  macro 1,0000, F1 macro 0,9999, latencia 4,53 ms. En 4 clases: accuracy 0,7465, F1 macro 0,7551.
- Hallazgo clave: mezcla pobre y bajo voltaje son casi idénticas en el dataset, y la división
  aleatoria comparte segmentos de 1.000 registros. Con validación por segmentos, el sistema en
  3 estados baja a accuracy 0,80 / F1 macro 0,74. Ver `reports/informe_validacion.md`, sección 5.
- Pendientes: métricas de los baselines del artículo (no hubo acceso al texto) y aplicación de la
  encuesta SUS.
