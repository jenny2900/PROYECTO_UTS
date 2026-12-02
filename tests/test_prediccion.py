"""Pruebas de la predicción del sistema completo y de las recomendaciones.

Para no depender del entrenamiento largo (scripts/entrenar.py), se entrena aquí
un Random Forest pequeño con una muestra del conjunto de entrenamiento.
"""
import time

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import CARPETA_PROCESADOS, RUTA_MODELO, cargar_umbrales
from src.datos import VARIABLES
from src.entrenamiento import construir_pipeline
from src.etiquetado import ESTADOS
from src.prediccion import cargar_modelo, predecir, predecir_lote
from src.recomendaciones import PLANTILLAS_FALLA, generar_recomendacion

UMBRALES = cargar_umbrales()


@pytest.fixture(scope="module")
def paquete():
    datos = pd.read_csv(CARPETA_PROCESADOS / "entrenamiento.csv").sample(3000, random_state=42)
    pipe = construir_pipeline(RandomForestClassifier(n_estimators=20, random_state=42))
    pipe.fit(datos[VARIABLES], datos["Fault"])
    return {"pipeline": pipe, "nombre": "RF de prueba"}


@pytest.fixture(scope="module")
def registros():
    return pd.read_csv(CARPETA_PROCESADOS / "prueba.csv").head(50)


def test_predecir_un_registro(paquete, registros):
    r = predecir(registros.iloc[0][VARIABLES].to_dict(), paquete, UMBRALES)
    assert r["falla"] in (0, 1, 2, 3)
    assert r["estado"] in ESTADOS
    assert isinstance(r["nombre_falla"], str)


def test_predecir_lote(paquete, registros):
    salida = predecir_lote(registros, paquete, UMBRALES)
    assert len(salida) == len(registros)
    assert set(salida["estado"]).issubset(ESTADOS)


def test_regla_se_aplica_sobre_la_prediccion(paquete, registros):
    salida = predecir_lote(registros, paquete, UMBRALES)
    for _, fila in salida.iterrows():
        if fila["falla"] == 0:
            esperado = "Alerta" if fila["excede_limite"] else "Óptimo"
        else:
            esperado = "Crítico" if fila["excede_limite"] else "Alerta"
        assert fila["estado"] == esperado


def test_emisiones_altas_nunca_son_optimo(paquete, registros):
    registro = registros.iloc[0][VARIABLES].to_dict()
    registro["CO"] = 8.0  # muy por encima del límite de 3,0 %
    assert predecir(registro, paquete, UMBRALES)["estado"] in ("Alerta", "Crítico")


def test_falta_variable(paquete, registros):
    registro = registros.iloc[0][VARIABLES].to_dict()
    del registro["RPM"]
    with pytest.raises(ValueError):
        predecir(registro, paquete, UMBRALES)


def test_recomendaciones_para_todas_las_combinaciones():
    for falla in PLANTILLAS_FALLA:
        for estado in ESTADOS:
            resultado = {"falla": falla, "estado": estado, "co": 3.5, "hc": 150.0, "lambda": 0.95}
            rec = generar_recomendacion(resultado, UMBRALES)
            assert rec["resumen"] and rec["acciones"]
            assert "3.5" in rec["detalle_emisiones"] or "3.50" in rec["detalle_emisiones"]
            # Mezcla pobre y bajo voltaje llevan la advertencia de confusión
            assert bool(rec["nota"]) == (falla in (2, 3))


@pytest.mark.skipif(not RUTA_MODELO.exists(), reason="Primero ejecute scripts/entrenar.py")
def test_modelo_guardado_cumple_latencia(registros):
    paquete_real = cargar_modelo()
    registro = registros.iloc[0][VARIABLES].to_dict()
    predecir(registro, paquete_real, UMBRALES)  # calentamiento
    inicio = time.perf_counter()
    for _ in range(20):
        predecir(registro, paquete_real, UMBRALES)
    promedio_ms = (time.perf_counter() - inicio) / 20 * 1000
    assert promedio_ms < 100
