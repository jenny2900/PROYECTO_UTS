"""Exploración de datos reutilizable para CUALQUIER dataset CSV de motores.

Entregable 1 de la propuesta. Las funciones no dependen de EngineFaultDB:
reciben un archivo o un DataFrame y trabajan con las columnas numéricas que
encuentren. Así se pueden reutilizar con otro dataset de sensores de motor.

Uso típico:
    df = cargar_dataset("data/raw/mi_dataset.csv")
    resumen = inspeccionar(df)
    figuras = visualizar_estructura(df, columna_clase="Fault")
    generar_reporte(df, "reports/eda_automatico.md", columna_clase="Fault")
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana: permite guardar figuras en cualquier equipo
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Carga y validación
# ---------------------------------------------------------------------------
def cargar_dataset(ruta, columnas_requeridas: list[str] | None = None,
                   separador: str = ",") -> pd.DataFrame:
    """Carga un archivo CSV y hace validaciones básicas.

    Parámetros
    ----------
    ruta : str o Path
        Ruta del archivo CSV.
    columnas_requeridas : lista de str, opcional
        Columnas que deben existir (por ejemplo, la columna de clase).
    separador : str
        Separador de columnas del CSV (por defecto, coma).

    Retorna
    -------
    pandas.DataFrame con los datos cargados.

    Errores
    -------
    FileNotFoundError si el archivo no existe.
    ValueError si no es CSV, está vacío, no tiene columnas numéricas
    o le faltan columnas requeridas.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta}")
    if ruta.suffix.lower() != ".csv":
        raise ValueError(f"Se esperaba un archivo .csv y se recibió: {ruta.name}")

    df = pd.read_csv(ruta, sep=separador)

    if df.empty:
        raise ValueError("El archivo CSV no tiene registros.")
    if df.select_dtypes(include="number").shape[1] == 0:
        raise ValueError("El CSV no tiene columnas numéricas (señales de sensores).")
    if columnas_requeridas:
        faltantes = [c for c in columnas_requeridas if c not in df.columns]
        if faltantes:
            raise ValueError(f"Faltan columnas requeridas: {faltantes}")
    return df


# ---------------------------------------------------------------------------
# 2. Inspección (calidad de los datos)
# ---------------------------------------------------------------------------
def _limites_iqr(serie: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    """Calcula los límites de Tukey: [Q1 − 1,5·IQR, Q3 + 1,5·IQR]."""
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def inspeccionar(df: pd.DataFrame, columna_clase: str | None = None,
                 factor_iqr: float = 1.5) -> dict:
    """Resume la calidad del dataset.

    Retorna un diccionario con:
      - "dimensiones": (filas, columnas)
      - "tipos": DataFrame con el tipo de dato de cada columna
      - "nulos": DataFrame con la cantidad y el % de nulos por columna
      - "duplicados": número de filas exactamente repetidas
      - "outliers": DataFrame con límites IQR y cantidad/% de valores atípicos
      - "descriptivas": estadísticas descriptivas de las columnas numéricas

    Los outliers se calculan con la regla IQR (Tukey) sobre las columnas
    numéricas, excluyendo la columna de clase si se indica.
    """
    numericas = [c for c in df.select_dtypes(include="number").columns if c != columna_clase]

    tipos = pd.DataFrame({"tipo": df.dtypes.astype(str)})

    nulos = pd.DataFrame({
        "nulos": df.isna().sum(),
        "porcentaje": (df.isna().mean() * 100).round(3),
    })

    filas_outliers = []
    for col in numericas:
        serie = df[col].dropna()
        inf, sup = _limites_iqr(serie, factor_iqr)
        cantidad = int(((serie < inf) | (serie > sup)).sum())
        filas_outliers.append({
            "variable": col,
            "limite_inferior": round(float(inf), 4),
            "limite_superior": round(float(sup), 4),
            "outliers": cantidad,
            "porcentaje": round(100 * cantidad / max(len(serie), 1), 3),
        })
    outliers = pd.DataFrame(filas_outliers).set_index("variable") if filas_outliers else pd.DataFrame()

    return {
        "dimensiones": df.shape,
        "tipos": tipos,
        "nulos": nulos,
        "duplicados": int(df.duplicated().sum()),
        "outliers": outliers,
        "descriptivas": df[numericas].describe().T if numericas else pd.DataFrame(),
    }


# ---------------------------------------------------------------------------
# 3. Visualización de la estructura
# ---------------------------------------------------------------------------
def _nombre_archivo(texto: str) -> str:
    """Convierte un texto en un nombre de archivo seguro (sin '/', espacios, etc.)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", texto).strip("_").lower()


def visualizar_estructura(df: pd.DataFrame, columna_clase: str | None = None,
                          carpeta_salida="reports/figures", prefijo: str = "eda") -> list[Path]:
    """Genera y guarda las figuras básicas de exploración.

    Figuras generadas (PNG):
      - Histogramas de todas las variables numéricas.
      - Mapa de calor de correlaciones de Pearson.
      - Si hay columna de clase: balance de clases y diagramas de caja
        de cada variable por clase.

    Retorna la lista de rutas de las figuras guardadas.
    """
    carpeta = Path(carpeta_salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    numericas = [c for c in df.select_dtypes(include="number").columns if c != columna_clase]
    rutas: list[Path] = []
    n_cols = 4
    n_filas = int(np.ceil(len(numericas) / n_cols)) or 1

    # --- Histogramas (distribución de cada variable) ---
    fig, ejes = plt.subplots(n_filas, n_cols, figsize=(4 * n_cols, 3 * n_filas))
    ejes = np.atleast_1d(ejes).ravel()
    for eje, col in zip(ejes, numericas):
        eje.hist(df[col].dropna(), bins=40, color="#4C72B0", edgecolor="white")
        eje.set_title(col, fontsize=10)
    for eje in ejes[len(numericas):]:
        eje.axis("off")
    fig.suptitle("Distribución de las variables", fontsize=13)
    fig.tight_layout()
    ruta = carpeta / f"{prefijo}_histogramas.png"
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
    rutas.append(ruta)

    # --- Correlaciones ---
    if len(numericas) > 1:
        corr = df[numericas].corr(method="pearson")
        tam = max(6, 0.6 * len(numericas))
        fig, eje = plt.subplots(figsize=(tam, tam * 0.85))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    square=True, cbar_kws={"shrink": 0.7}, annot_kws={"size": 7}, ax=eje)
        eje.set_title("Matriz de correlación de Pearson")
        fig.tight_layout()
        ruta = carpeta / f"{prefijo}_correlaciones.png"
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
        rutas.append(ruta)

    # --- Gráficas que dependen de la clase ---
    if columna_clase is not None and columna_clase in df.columns:
        conteo = df[columna_clase].value_counts().sort_index()
        fig, eje = plt.subplots(figsize=(6, 4))
        barras = eje.bar(conteo.index.astype(str), conteo.values, color="#55A868")
        for barra, valor in zip(barras, conteo.values):
            eje.annotate(f"{valor}\n({100 * valor / conteo.sum():.1f} %)",
                         (barra.get_x() + barra.get_width() / 2, valor),
                         ha="center", va="bottom", fontsize=8)
        eje.set_xlabel(columna_clase)
        eje.set_ylabel("Registros")
        eje.set_title("Balance de clases")
        eje.set_ylim(0, conteo.max() * 1.2)
        fig.tight_layout()
        ruta = carpeta / f"{prefijo}_balance_clases.png"
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
        rutas.append(ruta)

        fig, ejes = plt.subplots(n_filas, n_cols, figsize=(4 * n_cols, 3 * n_filas))
        ejes = np.atleast_1d(ejes).ravel()
        for eje, col in zip(ejes, numericas):
            sns.boxplot(data=df, x=columna_clase, y=col, ax=eje, fliersize=1, color="#8172B3")
            eje.set_title(col, fontsize=10)
            eje.set_xlabel("")
            eje.set_ylabel("")
        for eje in ejes[len(numericas):]:
            eje.axis("off")
        fig.suptitle(f"Distribución de las variables por clase ({columna_clase})", fontsize=13)
        fig.tight_layout()
        ruta = carpeta / f"{prefijo}_cajas_por_clase.png"
        fig.savefig(ruta, dpi=110)
        plt.close(fig)
        rutas.append(ruta)

    return rutas


# ---------------------------------------------------------------------------
# 4. Reporte en Markdown
# ---------------------------------------------------------------------------
def _tabla_md(df: pd.DataFrame, decimales: int = 3) -> str:
    """Convierte un DataFrame en una tabla Markdown sin dependencias extra."""
    df = df.copy()
    columnas = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    for indice, fila in df.iterrows():
        valores = []
        for v in fila.values:
            if isinstance(v, (float, np.floating)):
                valores.append(f"{v:.{decimales}f}")
            else:
                valores.append(str(v))
        lineas.append("| " + " | ".join([str(indice)] + valores) + " |")
    return "\n".join(lineas)


def generar_reporte(df: pd.DataFrame, ruta_salida, columna_clase: str | None = None,
                    figuras: list | None = None, titulo: str = "Reporte exploratorio inicial") -> Path:
    """Escribe un reporte exploratorio inicial en Markdown.

    Incluye dimensiones, tipos, nulos, duplicados, outliers (IQR),
    estadísticas descriptivas, balance de clases (si aplica) y la lista
    de figuras. Retorna la ruta del archivo generado.
    """
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    info = inspeccionar(df, columna_clase=columna_clase)
    filas, columnas = info["dimensiones"]

    partes = [f"# {titulo}", "",
              "_Generado automáticamente con `src/exploracion.py`._", "",
              "## 1. Dimensiones", "",
              f"- Registros: **{filas}**", f"- Columnas: **{columnas}**", "",
              "## 2. Tipos de datos", "", _tabla_md(info["tipos"]), "",
              "## 3. Valores nulos", "", _tabla_md(info["nulos"]), "",
              "## 4. Duplicados", "",
              f"Filas exactamente repetidas: **{info['duplicados']}** "
              f"({100 * info['duplicados'] / filas:.2f} %).", "",
              "## 5. Valores atípicos (regla IQR, factor 1,5)", "",
              _tabla_md(info["outliers"]), "",
              "## 6. Estadísticas descriptivas", "",
              _tabla_md(info["descriptivas"]), ""]

    if columna_clase is not None and columna_clase in df.columns:
        conteo = df[columna_clase].value_counts().sort_index()
        balance = pd.DataFrame({"registros": conteo,
                                "porcentaje": (100 * conteo / conteo.sum()).round(2)})
        balance.index.name = columna_clase
        partes += ["## 7. Balance de clases", "", _tabla_md(balance, 2), ""]

    if figuras:
        partes += ["## Figuras", ""]
        for f in figuras:
            f = Path(f)
            try:
                relativa = f.resolve().relative_to(ruta_salida.parent.resolve())
            except ValueError:
                relativa = f
            partes.append(f"- ![{f.stem}]({relativa.as_posix()})")
        partes.append("")

    ruta_salida.write_text("\n".join(partes), encoding="utf-8")
    return ruta_salida
