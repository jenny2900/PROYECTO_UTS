"""Cálculo del puntaje SUS (System Usability Scale), Brooke (1996).

Cada participante responde 10 afirmaciones con una escala de 1 (totalmente en
desacuerdo) a 5 (totalmente de acuerdo).

Cálculo:
  - Ítems impares (1, 3, 5, 7, 9; redactados en positivo): aporte = respuesta − 1
  - Ítems pares   (2, 4, 6, 8, 10; redactados en negativo): aporte = 5 − respuesta
  - Puntaje = suma de aportes × 2,5  → valor entre 0 y 100

Meta del proyecto: puntaje promedio ≥ 70.
"""
import pandas as pd

META_SUS = 70
COLUMNAS = [f"p{i}" for i in range(1, 11)]


def puntaje_sus(respuestas) -> float:
    """Calcula el puntaje SUS (0–100) de UN participante a partir de sus 10 respuestas."""
    respuestas = [int(r) for r in respuestas]
    if len(respuestas) != 10:
        raise ValueError("El cuestionario SUS tiene exactamente 10 ítems.")
    if any(r < 1 or r > 5 for r in respuestas):
        raise ValueError("Cada respuesta debe estar entre 1 y 5.")
    suma = 0
    for numero, r in enumerate(respuestas, start=1):
        suma += (r - 1) if numero % 2 == 1 else (5 - r)
    return suma * 2.5


def resumen_sus(df: pd.DataFrame) -> dict:
    """Calcula el puntaje de cada participante y el resumen del grupo.

    `df` debe tener las columnas p1 … p10 (una fila por participante).
    """
    faltantes = [c for c in COLUMNAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas: {faltantes}")
    puntajes = df[COLUMNAS].apply(puntaje_sus, axis=1)
    promedio = float(puntajes.mean())
    return {
        "participantes": int(len(puntajes)),
        "puntajes": puntajes.tolist(),
        "promedio": round(promedio, 2),
        "desviacion": round(float(puntajes.std(ddof=1)), 2) if len(puntajes) > 1 else 0.0,
        "minimo": float(puntajes.min()),
        "maximo": float(puntajes.max()),
        "cumple_meta": promedio >= META_SUS,
    }
