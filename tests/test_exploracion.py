"""Pruebas del módulo genérico de exploración (src/exploracion.py).

Se usa un DataFrame pequeño construido a mano SOLO para probar el código;
no se usa como dato del proyecto.
"""
import pandas as pd
import pytest

from src import exploracion as ex


@pytest.fixture
def df_prueba():
    # 10 registros: una fila duplicada, un nulo y un valor atípico evidente (1000)
    return pd.DataFrame({
        "rpm": [800, 820, 810, 805, 815, 812, 808, 1000, 809, 809],
        "co": [0.5, 0.6, None, 0.55, 0.52, 0.58, 0.51, 0.53, 0.54, 0.54],
        "clase": [0, 0, 1, 1, 0, 1, 0, 1, 1, 1],
    })


def test_cargar_dataset_valido(tmp_path, df_prueba):
    ruta = tmp_path / "motor.csv"
    df_prueba.to_csv(ruta, index=False)
    df = ex.cargar_dataset(ruta, columnas_requeridas=["clase"])
    assert df.shape == (10, 3)


def test_cargar_dataset_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.cargar_dataset(tmp_path / "no_existe.csv")


def test_cargar_dataset_columna_faltante(tmp_path, df_prueba):
    ruta = tmp_path / "motor.csv"
    df_prueba.to_csv(ruta, index=False)
    with pytest.raises(ValueError):
        ex.cargar_dataset(ruta, columnas_requeridas=["lambda"])


def test_cargar_dataset_no_csv(tmp_path):
    ruta = tmp_path / "motor.txt"
    ruta.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        ex.cargar_dataset(ruta)


def test_inspeccionar(df_prueba):
    info = ex.inspeccionar(df_prueba, columna_clase="clase")
    assert info["dimensiones"] == (10, 3)
    assert info["nulos"].loc["co", "nulos"] == 1
    assert info["duplicados"] == 1
    # El valor 1000 de rpm debe detectarse como atípico
    assert info["outliers"].loc["rpm", "outliers"] >= 1
    # La clase no se trata como variable numérica de sensor
    assert "clase" not in info["outliers"].index


def test_visualizar_y_reporte(tmp_path, df_prueba):
    figuras = ex.visualizar_estructura(df_prueba, columna_clase="clase",
                                       carpeta_salida=tmp_path, prefijo="t")
    assert len(figuras) == 4
    assert all(f.exists() for f in figuras)

    reporte = ex.generar_reporte(df_prueba, tmp_path / "reporte.md",
                                 columna_clase="clase", figuras=figuras)
    texto = reporte.read_text(encoding="utf-8")
    assert "Balance de clases" in texto
    assert "Duplicados" in texto


def test_visualizar_sin_clase(tmp_path, df_prueba):
    figuras = ex.visualizar_estructura(df_prueba.drop(columns="clase"),
                                       carpeta_salida=tmp_path, prefijo="s")
    assert len(figuras) == 2  # histogramas + correlaciones
