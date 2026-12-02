"""Carga y validación específica del dataset EngineFaultDB.

A diferencia de src/exploracion.py (genérico para cualquier CSV de motores),
este módulo comprueba que el archivo sea exactamente el descrito en el artículo
de Vergara et al. (2023). Si algo no coincide, se detiene con un mensaje claro:
la regla del proyecto es no trabajar con datos que no se puedan verificar.
"""
from pathlib import Path

import pandas as pd

from src.config import COLUMNA_FALLA, RUTA_DATOS_CRUDOS

# Columnas esperadas (en el orden del CSV original)
COLUMNAS_ESPERADAS = [
    "Fault", "MAP", "TPS", "Force", "Power", "RPM",
    "Consumption L/H", "Consumption L/100KM", "Speed",
    "CO", "HC", "CO2", "O2", "Lambda", "AFR",
]

# Variables de entrada (todas menos la clase)
VARIABLES = COLUMNAS_ESPERADAS[1:]

# Conteos por clase reportados en el artículo
CONTEOS_ESPERADOS = {0: 16000, 1: 10998, 2: 15000, 3: 14001}
FILAS_ESPERADAS = sum(CONTEOS_ESPERADOS.values())  # 55.999


def cargar_engine_fault_db(ruta: Path = RUTA_DATOS_CRUDOS) -> pd.DataFrame:
    """Carga EngineFaultDB y verifica filas, columnas y conteos por clase.

    Lanza FileNotFoundError si el archivo no existe y ValueError si el
    contenido no coincide con lo descrito en el artículo.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en {ruta}. "
            "Colóquelo en data/raw/ antes de continuar (no se inventan datos)."
        )

    df = pd.read_csv(ruta)

    if list(df.columns) != COLUMNAS_ESPERADAS:
        raise ValueError(f"Columnas inesperadas: {list(df.columns)}")

    if len(df) != FILAS_ESPERADAS:
        raise ValueError(f"Se esperaban {FILAS_ESPERADAS} filas y hay {len(df)}.")

    conteos = df[COLUMNA_FALLA].value_counts().sort_index().to_dict()
    if conteos != CONTEOS_ESPERADOS:
        raise ValueError(
            f"Los conteos por clase {conteos} no coinciden con el artículo "
            f"{CONTEOS_ESPERADOS}."
        )

    return df
