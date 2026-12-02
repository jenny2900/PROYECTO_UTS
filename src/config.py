"""Configuración central del proyecto: rutas, semilla y carga de umbrales.

Tener las rutas en un solo lugar evita escribirlas "a mano" en cada archivo
y facilita ejecutar el proyecto en Windows o Linux sin cambios.
"""
from pathlib import Path

import yaml

# Carpeta raíz del proyecto (la que contiene src/, data/, reports/, ...)
RAIZ = Path(__file__).resolve().parent.parent

# Rutas principales
RUTA_DATOS_CRUDOS = RAIZ / "data" / "raw" / "EngineFaultDB_Final.csv"
CARPETA_PROCESADOS = RAIZ / "data" / "processed"
CARPETA_REPORTES = RAIZ / "reports"
CARPETA_FIGURAS = CARPETA_REPORTES / "figures"
CARPETA_MODELOS = RAIZ / "models"
RUTA_MODELO = CARPETA_MODELOS / "mejor_modelo.joblib"
RUTA_UMBRALES = RAIZ / "config" / "umbrales.yaml"

# Semilla fija para que los resultados sean reproducibles
SEMILLA = 42

# Nombre de la columna objetivo del dataset original (tipo de falla 0–3)
COLUMNA_FALLA = "Fault"

# Nombres de los tipos de falla según el artículo de EngineFaultDB
NOMBRES_FALLA = {
    0: "Normal",
    1: "Mezcla rica",
    2: "Mezcla pobre",
    3: "Bajo voltaje",
}


def cargar_umbrales(ruta: Path = RUTA_UMBRALES) -> dict:
    """Lee el archivo YAML con los umbrales de emisiones y sus fuentes."""
    with open(ruta, encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)
