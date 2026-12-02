"""Pruebas del preprocesamiento, el balanceo y el aumento de datos."""
import numpy as np
import pandas as pd

from src.balanceo import crear_aumento_ruido, crear_smote
from src.preprocesamiento import RecorteIQR, crear_preprocesador, dividir, limpiar


def _df_prueba(n=200, semilla=0):
    rng = np.random.default_rng(semilla)
    return pd.DataFrame({
        "a": rng.normal(10, 2, n),
        "b": rng.normal(-5, 1, n),
        "Fault": rng.choice([0, 1, 2, 3], size=n, p=[0.4, 0.2, 0.2, 0.2]),
    })


def test_limpiar_quita_duplicados_y_sin_clase():
    df = pd.DataFrame({"a": [1, 1, 2, 3], "Fault": [0, 0, 1, None]})
    limpio = limpiar(df)
    assert len(limpio) == 2


def test_limpiar_ignora_columnas_id():
    df = pd.DataFrame({"registro": [0, 1, 2], "a": [1, 1, 2], "Fault": [0, 0, 1]})
    assert len(limpiar(df, columnas_id=["registro"])) == 2


def test_dividir_70_30_estratificado():
    df = _df_prueba(1000)
    tr, te = dividir(df, ["Fault"])
    assert len(tr) == 700 and len(te) == 300
    # Las proporciones por clase se conservan (diferencia < 1 punto)
    p_tr = tr["Fault"].value_counts(normalize=True).sort_index()
    p_te = te["Fault"].value_counts(normalize=True).sort_index()
    assert (p_tr - p_te).abs().max() < 0.01
    # Misma semilla ⇒ misma división
    tr2, _ = dividir(df, ["Fault"])
    assert tr.index.equals(tr2.index)


def test_recorte_iqr_aprende_solo_del_entrenamiento():
    entrenamiento = np.array([[1.0], [2.0], [3.0], [4.0]])
    recorte = RecorteIQR().fit(entrenamiento)
    # Límite superior: Q3 + 1,5·IQR = 3,25 + 1,5·1,5 = 5,5
    assert np.isclose(recorte.transform([[100.0]])[0, 0], 5.5)
    assert recorte.transform([[2.5]])[0, 0] == 2.5  # valores normales no cambian


def test_preprocesador_estandariza():
    df = _df_prueba()
    X = crear_preprocesador().fit_transform(df[["a", "b"]])
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(X.std(axis=0), 1, atol=1e-2)


def test_preprocesador_tolera_nulos():
    df = _df_prueba()
    prep = crear_preprocesador().fit(df[["a", "b"]])
    salida = prep.transform(pd.DataFrame({"a": [np.nan], "b": [-5.0]}))
    assert not np.isnan(salida).any()


def test_smote_balancea():
    df = _df_prueba()
    X, y = crear_smote().fit_resample(df[["a", "b"]].values, df["Fault"].values)
    conteos = np.bincount(y)
    assert conteos.min() == conteos.max()


def test_aumento_ruido_agrega_registros_cercanos():
    X = np.zeros((100, 2))
    y = np.array([0, 1] * 50)
    X_aum, y_aum = crear_aumento_ruido(proporcion=0.5, sigma=0.02).fit_resample(X, y)
    assert len(X_aum) == 150 and len(y_aum) == 150
    # El ruido es leve: los nuevos registros quedan muy cerca de los originales
    assert np.abs(X_aum[100:]).max() < 0.2
