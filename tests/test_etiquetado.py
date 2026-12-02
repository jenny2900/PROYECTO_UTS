"""Pruebas de la regla de 3 estados de salud (src/etiquetado.py)."""
import pandas as pd

from src.config import cargar_umbrales
from src.etiquetado import distribucion_estados, estado_salud, etiquetar_dataset, excede_limite

UMBRALES = cargar_umbrales()


def test_umbrales_tienen_fuente():
    lim = UMBRALES["limites_emisiones"]
    assert lim["co_porcentaje"] == 3.0
    assert lim["hc_ppm"] == 400
    assert "762" in lim["fuente"]
    assert "Heywood" in UMBRALES["lambda_referencia"]["fuente"]


def test_limite_es_estricto():
    # Justo en el límite NO se excede; por encima sí
    assert not excede_limite(3.0, 400, UMBRALES)
    assert excede_limite(3.01, 100, UMBRALES)
    assert excede_limite(0.5, 400.1, UMBRALES)


def test_cuatro_casos_de_la_regla():
    clases = [0, 0, 2, 1]
    co = [0.5, 4.0, 0.5, 0.5]
    hc = [100, 100, 100, 500]
    assert list(estado_salud(clases, co, hc, UMBRALES)) == ["Óptimo", "Alerta", "Alerta", "Crítico"]


def test_todas_las_fallas_cuentan():
    for clase in (1, 2, 3):
        assert estado_salud([clase], [5.0], [100], UMBRALES)[0] == "Crítico"
        assert estado_salud([clase], [1.0], [100], UMBRALES)[0] == "Alerta"


def test_umbral_configurable():
    otros = {"limites_emisiones": {"co_porcentaje": 1.0, "hc_ppm": 400}}
    assert estado_salud([0], [2.0], [100], otros)[0] == "Alerta"


def test_etiquetar_dataset_y_distribucion():
    df = pd.DataFrame({"Fault": [0, 1, 3], "CO": [0.4, 0.4, 3.5], "HC": [100, 100, 100]})
    etiquetado = etiquetar_dataset(df)
    assert list(etiquetado["Estado"]) == ["Óptimo", "Alerta", "Crítico"]
    assert "Estado" not in df.columns  # no modifica el original
    dist = distribucion_estados(etiquetado["Estado"])
    assert dist["registros"].sum() == 3
