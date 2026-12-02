"""Métricas, matrices de confusión, latencia y análisis de errores (OE3).

Todas las métricas se calculan sobre el conjunto de PRUEBA (30 %), que el
modelo nunca vio durante el entrenamiento ni la búsqueda de hiperparámetros.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, precision_recall_fscore_support)


def metricas(y_real, y_pred, etiquetas: list, nombres: list[str]) -> dict:
    """Accuracy y precision/recall/F1 macro y por clase."""
    p, r, f, _ = precision_recall_fscore_support(y_real, y_pred, labels=etiquetas,
                                                 average="macro", zero_division=0)
    reporte = classification_report(y_real, y_pred, labels=etiquetas, target_names=nombres,
                                    output_dict=True, zero_division=0)
    por_clase = pd.DataFrame({n: reporte[n] for n in nombres}).T[
        ["precision", "recall", "f1-score", "support"]]
    por_clase.columns = ["precision", "recall", "f1", "soporte"]
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
        "por_clase": por_clase,
        "matriz": confusion_matrix(y_real, y_pred, labels=etiquetas),
    }


def latencia_un_registro(funcion_prediccion, registro, repeticiones: int = 1000) -> float:
    """Mediana (en milisegundos) del tiempo de predecir UN registro.

    Se repite `repeticiones` veces y se usa la mediana porque es menos
    sensible a pausas ocasionales del sistema operativo que el promedio.
    """
    for _ in range(10):  # calentamiento: la primera llamada suele ser más lenta
        funcion_prediccion(registro)
    tiempos = np.empty(repeticiones)
    for i in range(repeticiones):
        inicio = time.perf_counter()
        funcion_prediccion(registro)
        tiempos[i] = (time.perf_counter() - inicio) * 1000
    return float(np.median(tiempos))


def graficar_matriz(matriz: np.ndarray, nombres: list[str], titulo: str, eje=None):
    """Dibuja una matriz de confusión con cantidades y % por fila (recall)."""
    if eje is None:
        _, eje = plt.subplots(figsize=(5, 4.5))
    porcentaje = matriz / matriz.sum(axis=1, keepdims=True)
    eje.imshow(porcentaje, cmap="Blues", vmin=0, vmax=1)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            color = "white" if porcentaje[i, j] > 0.6 else "black"
            eje.text(j, i, f"{matriz[i, j]}\n({100 * porcentaje[i, j]:.1f} %)",
                     ha="center", va="center", fontsize=8, color=color)
    eje.set_xticks(range(len(nombres)), nombres, rotation=30, ha="right", fontsize=8)
    eje.set_yticks(range(len(nombres)), nombres, fontsize=8)
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Real")
    eje.set_title(titulo, fontsize=10)
    return eje


def pares_confundidos(matriz: np.ndarray, nombres: list[str]) -> pd.DataFrame:
    """Lista los errores (real → predicho) ordenados de mayor a menor."""
    filas = []
    totales = matriz.sum(axis=1)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            if i != j and matriz[i, j] > 0:
                filas.append({"real": nombres[i], "predicho": nombres[j],
                              "registros": int(matriz[i, j]),
                              "% de la clase real": round(100 * matriz[i, j] / totales[i], 2)})
    if not filas:
        return pd.DataFrame(columns=["real", "predicho", "registros", "% de la clase real"])
    return pd.DataFrame(filas).sort_values("registros", ascending=False).reset_index(drop=True)
