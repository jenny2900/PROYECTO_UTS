"""Etiquetado de los 3 estados de salud del motor (OE2).

El estado se calcula con una REGLA, no con un modelo:
    tipo de falla (0–3)  +  emisiones medidas (CO y HC)  →  Óptimo / Alerta / Crítico

Los límites de CO y HC se leen de config/umbrales.yaml para poder cambiarlos
sin modificar el código.
"""
import numpy as np
import pandas as pd

from src.config import cargar_umbrales

# Nombres de los estados en orden de severidad (0 = menos grave)
ESTADOS = ["Óptimo", "Alerta", "Crítico"]


def excede_limite(co, hc, umbrales: dict | None = None):
    """Devuelve True donde CO o HC están por encima del límite normativo.

    Acepta números sueltos, listas, arreglos de numpy o columnas de pandas.
    """
    umbrales = umbrales or cargar_umbrales()
    lim = umbrales["limites_emisiones"]
    return (np.asarray(co, dtype=float) > lim["co_porcentaje"]) | (
        np.asarray(hc, dtype=float) > lim["hc_ppm"]
    )


def estado_salud(clase_falla, co, hc, umbrales: dict | None = None) -> np.ndarray:
    """Calcula el estado de salud (texto) a partir del tipo de falla y las emisiones.

    Reglas:
      - clase 0 y emisiones dentro del límite        → "Óptimo"
      - clase 0 y emisiones por encima del límite    → "Alerta"
      - clase 1, 2 o 3 y emisiones dentro del límite → "Alerta"
      - clase 1, 2 o 3 y emisiones por encima        → "Crítico"
    """
    hay_falla = np.asarray(clase_falla) != 0
    excede = excede_limite(co, hc, umbrales)
    # Severidad: 0 = Óptimo, 1 = Alerta, 2 = Crítico
    severidad = np.where(hay_falla & excede, 2, np.where(hay_falla | excede, 1, 0))
    return np.array(ESTADOS, dtype=object)[severidad]


def etiquetar_dataset(df: pd.DataFrame, columna_clase: str = "Fault",
                      umbrales: dict | None = None) -> pd.DataFrame:
    """Agrega la columna 'Estado' (3 estados de salud) a una copia del DataFrame."""
    salida = df.copy()
    salida["Estado"] = estado_salud(salida[columna_clase], salida["CO"], salida["HC"], umbrales)
    return salida


def distribucion_estados(estados) -> pd.DataFrame:
    """Tabla con la cantidad y el porcentaje de registros por estado."""
    conteo = pd.Series(estados).value_counts().reindex(ESTADOS, fill_value=0)
    return pd.DataFrame({"registros": conteo,
                         "porcentaje": (100 * conteo / conteo.sum()).round(2)})
