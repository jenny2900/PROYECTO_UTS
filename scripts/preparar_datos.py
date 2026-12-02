"""OE2 – Genera el dataset etiquetado en 3 estados y preprocesado.

Ejecutar desde la raíz del proyecto:
    python scripts/preparar_datos.py

Salidas:
    data/processed/dataset_etiquetado.csv      (55.999 registros con la columna Estado)
    data/processed/entrenamiento.csv / prueba.csv  (división 70/30, sin escalar)
    data/processed/entrenamiento_smote*.csv    (versiones balanceadas, solo como referencia)
    data/processed/config_preprocesamiento.json (decisión sobre el aumento de datos)
    reports/preprocesamiento.md
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.pipeline import Pipeline as PipelineImb  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402

from src.balanceo import crear_aumento_ruido, crear_smote  # noqa: E402
from src.config import (CARPETA_PROCESADOS, CARPETA_REPORTES, COLUMNA_FALLA,  # noqa: E402
                        NOMBRES_FALLA, SEMILLA, cargar_umbrales)
from src.datos import VARIABLES, cargar_engine_fault_db  # noqa: E402
from src.etiquetado import ESTADOS, distribucion_estados, etiquetar_dataset  # noqa: E402
from src.preprocesamiento import crear_preprocesador, dividir, limpiar, pasos_preprocesamiento  # noqa: E402

MINIMO_POR_ESTADO = 5.0  # % mínimo aceptado por estado antes de continuar


def tabla(df: pd.DataFrame) -> str:
    """Tabla Markdown sencilla."""
    cols = [df.index.name or ""] + list(map(str, df.columns))
    filas = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, fila in df.iterrows():
        filas.append("| " + " | ".join([str(i)] + [str(v) for v in fila.values]) + " |")
    return "\n".join(filas)


def main():
    inicio = time.time()
    CARPETA_PROCESADOS.mkdir(parents=True, exist_ok=True)
    umbrales = cargar_umbrales()

    # 1) Carga validada y etiquetado en 3 estados
    df = cargar_engine_fault_db()
    df = etiquetar_dataset(df, umbrales=umbrales)
    dist = distribucion_estados(df["Estado"])
    print("Distribución de estados:\n", dist)
    if (dist["porcentaje"] < MINIMO_POR_ESTADO).any():
        raise SystemExit("Algún estado tiene menos del 5 %: se detiene para revisar con el equipo.")
    cruce = pd.crosstab(df[COLUMNA_FALLA].map(NOMBRES_FALLA), df["Estado"])[ESTADOS]
    df.to_csv(CARPETA_PROCESADOS / "dataset_etiquetado.csv", index=False)

    # 2) Limpieza (duplicados) y división 70/30 estratificada por falla y estado
    n_antes = len(df)
    # Número de fila en el CSV original: permite recorrer la prueba en el orden de los ensayos
    df.insert(0, "registro", range(len(df)))
    df = limpiar(df, columnas_id=["registro"])
    n_duplicados = n_antes - len(df)
    entrenamiento, prueba = dividir(df, [COLUMNA_FALLA, "Estado"])
    entrenamiento.to_csv(CARPETA_PROCESADOS / "entrenamiento.csv", index=False)
    prueba.to_csv(CARPETA_PROCESADOS / "prueba.csv", index=False)
    print(f"Entrenamiento: {len(entrenamiento)}  Prueba: {len(prueba)}")

    X_tr, y_tr = entrenamiento[VARIABLES], entrenamiento[COLUMNA_FALLA]

    # 3) Versiones balanceadas (solo para dejar evidencia del efecto de SMOTE y del ruido)
    prep = crear_preprocesador().fit(X_tr)
    X_prep = prep.transform(X_tr)
    X_sm, y_sm = crear_smote().fit_resample(X_prep, y_tr)
    X_sr, y_sr = crear_aumento_ruido().fit_resample(X_sm, y_sm)
    for nombre, X_, y_ in [("entrenamiento_smote.csv", X_sm, y_sm),
                           ("entrenamiento_smote_ruido.csv", X_sr, y_sr)]:
        salida = pd.DataFrame(X_, columns=VARIABLES)
        salida[COLUMNA_FALLA] = y_
        salida.round(5).to_csv(CARPETA_PROCESADOS / nombre, index=False)
    conteos = pd.DataFrame({
        "original": y_tr.value_counts().sort_index(),
        "con SMOTE": pd.Series(y_sm).value_counts().sort_index(),
        "SMOTE + ruido": pd.Series(y_sr).value_counts().sort_index(),
    })
    conteos.index = [f"{i} – {NOMBRES_FALLA[i]}" for i in conteos.index]
    conteos.index.name = "Clase"

    # 4) Comparación con y sin aumento (mismo modelo base, CV estratificada k=5)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    modelo_base = RandomForestClassifier(n_estimators=100, random_state=SEMILLA, n_jobs=-1)
    configuraciones = {
        "Sin balanceo": [],
        "SMOTE (sin aumento)": [("smote", crear_smote())],
        "SMOTE + aumento con ruido": [("smote", crear_smote()), ("ruido", crear_aumento_ruido())],
    }
    filas = []
    resultados = {}
    for nombre, pasos in configuraciones.items():
        pipe = PipelineImb([*pasos_preprocesamiento(), *pasos, ("modelo", modelo_base)])
        t0 = time.time()
        r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=1)
        resultados[nombre] = r
        filas.append({
            "Configuración": nombre,
            "Accuracy (media ± desv.)": f"{r['test_accuracy'].mean():.4f} ± {r['test_accuracy'].std():.4f}",
            "F1 macro (media ± desv.)": f"{r['test_f1_macro'].mean():.4f} ± {r['test_f1_macro'].std():.4f}",
            "Tiempo (s)": round(time.time() - t0, 1),
        })
        print(filas[-1])
    comparacion = pd.DataFrame(filas).set_index("Configuración")

    # Regla de decisión: el aumento se usa solo si mejora el F1 macro medio
    # en más de una desviación estándar de los pliegues (mejora no atribuible al azar).
    f1_smote = resultados["SMOTE (sin aumento)"]["test_f1_macro"]
    f1_ruido = resultados["SMOTE + aumento con ruido"]["test_f1_macro"]
    mejora = f1_ruido.mean() - f1_smote.mean()
    usar_aumento = bool(mejora > f1_smote.std())
    decision = {
        "usar_smote": True,
        "usar_aumento": usar_aumento,
        "aumento": {"proporcion": 0.5, "sigma": 0.02},
        "mejora_f1_macro_por_aumento": round(float(mejora), 5),
        "desviacion_f1_smote": round(float(f1_smote.std()), 5),
    }
    with open(CARPETA_PROCESADOS / "config_preprocesamiento.json", "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)

    # 5) Reporte
    dist_tr = distribucion_estados(entrenamiento["Estado"])
    dist_te = distribucion_estados(prueba["Estado"])
    lim = umbrales["limites_emisiones"]
    texto = f"""# Dataset etiquetado y preprocesado (OE2)

_Generado por `scripts/preparar_datos.py` (semilla {SEMILLA}). Tiempo total: {time.time() - inicio:.0f} s._

## 1. Etiquetado en 3 estados de salud

Reglas (`config/umbrales.yaml`):

| Estado | Regla |
|---|---|
| Óptimo | Clase 0 (normal) y emisiones dentro del límite |
| Alerta | Clase 1, 2 o 3 y emisiones dentro del límite; o clase 0 con CO o HC por encima del límite |
| Crítico | Clase 1, 2 o 3 y CO o HC por encima del límite |

- **Límite:** CO > {lim['co_porcentaje']} % o HC > {lim['hc_ppm']} ppm. Fuente: Resolución 762 de 2022
  (MinAmbiente, Colombia), Tabla 29, vehículos de encendido por chispa modelo 1985–1997.
- **Lambda = 1** como referencia estequiométrica (Heywood, 2018); se usa para explicar las
  recomendaciones (lambda < 1 = mezcla rica, lambda > 1 = mezcla pobre), no para etiquetar.
- **Clase 0 con emisiones altas → Alerta:** no hay falla inducida, pero las emisiones superan la
  norma, así que el vehículo requiere revisión (decisión confirmada por el equipo).

### Distribución de los 3 estados (55.999 registros)

{tabla(dist)}

Ningún estado queda por debajo del 5 %, por lo que se continúa.

### Cruce tipo de falla × estado

{tabla(cruce)}

## 2. Limpieza

- Nulos: 0 (ver `reports/eda.md`).
- Duplicados exactos eliminados antes de dividir: **{n_duplicados}**. Quedan {len(df)} registros.

## 3. Pipeline de preprocesamiento (`src/preprocesamiento.py`)

| Paso | Qué hace | Por qué |
|---|---|---|
| `SimpleImputer(median)` | Rellena valores vacíos con la mediana | El dataset no tiene nulos, pero el formulario del dashboard podría recibir uno |
| `RecorteIQR(1,5)` | Recorta cada variable a [Q1 − 1,5·IQR, Q3 + 1,5·IQR] | Controla valores extremos **sin borrar registros**: en este problema un extremo puede ser la falla |
| `StandardScaler` | Media 0 y desviación 1 | SVM y MLP son sensibles a la escala |

Todos los pasos se ajustan **solo con el conjunto de entrenamiento** (dentro de cada pliegue en
la validación cruzada), para evitar la fuga de información.

## 4. División 70 % / 30 %

- `train_test_split` estratificado por **tipo de falla y estado a la vez**, `random_state={SEMILLA}`.
  Así ambos conjuntos tienen las mismas proporciones de las 4 clases y de los 3 estados.
- Entrenamiento: **{len(entrenamiento)}** registros. Prueba: **{len(prueba)}** registros.

| Estado | % entrenamiento | % prueba |
|---|---|---|
""" + "\n".join(f"| {e} | {dist_tr.loc[e, 'porcentaje']} | {dist_te.loc[e, 'porcentaje']} |" for e in ESTADOS) + f"""

**Limitación:** el dataset está formado por segmentos de 1.000 registros tomados en condiciones
casi constantes. Con una división aleatoria, registros vecinos del mismo segmento quedan en
entrenamiento y en prueba, lo que puede hacer que las métricas sean optimistas frente a un
vehículo nuevo. Se usa la división pedida en la propuesta y se deja anotada la limitación.

## 5. Balanceo con SMOTE y aumento con ruido gaussiano

- **SMOTE** (`random_state={SEMILLA}`) crea registros sintéticos de las clases minoritarias.
- **Aumento:** se copia el 50 % de los registros (ya balanceados) y se les suma ruido gaussiano
  con σ = 0,02 sobre datos estandarizados (2 % de la desviación de cada variable).
- Los dos se aplican **solo al entrenamiento**: se usan como pasos de un Pipeline de
  imbalanced-learn, que los ejecuta en `fit` y nunca al predecir ni al evaluar con la prueba.

Registros por clase en el conjunto de entrenamiento:

{tabla(conteos)}

## 6. Comparación con y sin aumento

Modelo base fijo: Random Forest (100 árboles, `random_state={SEMILLA}`), validación cruzada
estratificada de 5 pliegues sobre el conjunto de entrenamiento. Tipo de falla (4 clases).

{tabla(comparacion)}

- Mejora del F1 macro por el aumento: **{mejora:+.4f}** (desviación entre pliegues con SMOTE: {f1_smote.std():.4f}).
- **Decisión:** {"se USA el aumento con ruido en el entrenamiento (OE3), porque mejora el F1 macro en más de una desviación estándar." if usar_aumento else ("NO se usa el aumento con ruido en el entrenamiento final (OE3): " + ("el F1 macro bajó levemente con el aumento" if mejora < 0 else "la mejora es menor que la variación normal entre pliegues") + ", así que no hay evidencia de que ayude y sí aumenta el tiempo de entrenamiento. SMOTE se mantiene, como pide la propuesta, aunque en esta comparación tampoco mejora frente a no balancear (el desbalance del dataset es moderado).")}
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
"""
    (CARPETA_REPORTES / "preprocesamiento.md").write_text(texto, encoding="utf-8")
    print("Decisión:", decision)
    print(f"Listo en {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    main()
