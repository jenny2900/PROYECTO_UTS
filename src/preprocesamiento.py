"""Preprocesamiento del dataset (OE2).

Contiene:
  - limpiar(): elimina duplicados exactos y filas sin clase.
  - dividir(): división estratificada 70 % / 30 % con semilla fija.
  - RecorteIQR: transformador que recorta (no elimina) los valores atípicos.
  - crear_preprocesador(): Pipeline de scikit-learn con imputación, recorte IQR y StandardScaler.

¿Por qué un Pipeline? Porque así cada paso "aprende" (fit) SOLO con los datos
de entrenamiento y luego se aplica igual a los datos de prueba y a los datos
nuevos del dashboard. Esto evita la fuga de información.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import COLUMNA_FALLA, SEMILLA


def limpiar(df: pd.DataFrame, columna_clase: str = COLUMNA_FALLA,
            columnas_id: list[str] | None = None) -> pd.DataFrame:
    """Elimina filas duplicadas exactas y filas sin clase.

    Se hace ANTES de dividir para que una copia del mismo registro no quede
    a la vez en entrenamiento y en prueba. `columnas_id` (por ejemplo, el número
    de registro original) no se tienen en cuenta al buscar duplicados.
    """
    columnas_dato = [c for c in df.columns if c not in (columnas_id or [])]
    salida = df.drop_duplicates(subset=columnas_dato).dropna(subset=[columna_clase])
    return salida.reset_index(drop=True)


def dividir(df: pd.DataFrame, columnas_estrato: list[str], proporcion_prueba: float = 0.30,
            semilla: int = SEMILLA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """División estratificada en entrenamiento y prueba.

    `columnas_estrato` define los grupos que deben conservar su proporción
    (por ejemplo, tipo de falla y estado de salud a la vez).
    """
    estrato = df[columnas_estrato].astype(str).agg("_".join, axis=1)
    entrenamiento, prueba = train_test_split(
        df, test_size=proporcion_prueba, stratify=estrato, random_state=semilla
    )
    return entrenamiento, prueba


class RecorteIQR(BaseEstimator, TransformerMixin):
    """Recorta cada variable a los límites [Q1 − k·IQR, Q3 + k·IQR].

    Los límites se calculan con los datos de entrenamiento (fit) y se aplican
    a cualquier dato posterior (transform). Se RECORTA en lugar de eliminar
    porque en este problema un valor extremo puede ser la señal de una falla.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.limite_inferior_ = q1 - self.factor * iqr
        self.limite_superior_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.limite_inferior_, self.limite_superior_)


def pasos_preprocesamiento(factor_iqr: float = 1.5) -> list:
    """Lista de pasos (nombre, transformador) del preprocesamiento.

    Se expone como lista porque el Pipeline de imbalanced-learn (que incluye
    SMOTE) no acepta otro Pipeline anidado como paso intermedio.
    """
    return [
        ("imputador", SimpleImputer(strategy="median")),
        ("recorte_iqr", RecorteIQR(factor=factor_iqr)),
        ("escalador", StandardScaler()),
    ]


def crear_preprocesador(factor_iqr: float = 1.5) -> Pipeline:
    """Pipeline de preprocesamiento: imputación → recorte IQR → estandarización.

    - SimpleImputer(mediana): el dataset no tiene nulos, pero el dashboard podría
      recibir un valor vacío; así el sistema no falla.
    - RecorteIQR: controla valores extremos sin borrar registros.
    - StandardScaler: deja cada variable con media 0 y desviación 1; lo necesitan
      SVM y MLP, que son sensibles a la escala.
    """
    return Pipeline(pasos_preprocesamiento(factor_iqr))
