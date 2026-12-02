"""Predicción del tipo de falla y del estado de salud para registros nuevos.

Flujo del sistema completo:
    lecturas de sensores → modelo (tipo de falla 0–3) → regla de umbrales (CO, HC) → estado
"""
from pathlib import Path

import joblib
import pandas as pd

from src.config import NOMBRES_FALLA, RUTA_MODELO, cargar_umbrales
from src.datos import VARIABLES
from src.etiquetado import estado_salud, excede_limite


def cargar_modelo(ruta: Path = RUTA_MODELO) -> dict:
    """Carga el paquete guardado por scripts/entrenar.py (pipeline + metadatos)."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecute primero: python scripts/entrenar.py")
    return joblib.load(ruta)


def _a_dataframe(registros) -> pd.DataFrame:
    """Acepta un diccionario (un registro) o un DataFrame y valida las columnas."""
    df = pd.DataFrame([registros]) if isinstance(registros, dict) else pd.DataFrame(registros)
    faltantes = [v for v in VARIABLES if v not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan variables de entrada: {faltantes}")
    return df[VARIABLES].astype(float)


def predecir_lote(registros, paquete: dict, umbrales: dict | None = None) -> pd.DataFrame:
    """Predice tipo de falla y estado de salud para uno o varios registros."""
    umbrales = umbrales or cargar_umbrales()
    X = _a_dataframe(registros)
    fallas = paquete["pipeline"].predict(X).astype(int)
    return pd.DataFrame({
        "falla": fallas,
        "nombre_falla": [NOMBRES_FALLA[f] for f in fallas],
        "excede_limite": excede_limite(X["CO"], X["HC"], umbrales),
        "estado": estado_salud(fallas, X["CO"], X["HC"], umbrales),
    }, index=X.index)


def predecir(registro: dict, paquete: dict, umbrales: dict | None = None) -> dict:
    """Predice UN registro y devuelve un diccionario fácil de mostrar en el dashboard."""
    fila = predecir_lote(registro, paquete, umbrales).iloc[0]
    return {
        "falla": int(fila["falla"]),
        "nombre_falla": fila["nombre_falla"],
        "excede_limite": bool(fila["excede_limite"]),
        "estado": fila["estado"],
        "co": float(registro["CO"]),
        "hc": float(registro["HC"]),
        "lambda": float(registro["Lambda"]),
    }
