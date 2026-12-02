"""Balanceo (SMOTE) y aumento de datos con ruido gaussiano (OE2).

Ambos pasos se usan dentro de un Pipeline de imbalanced-learn. Esa librería
aplica los "samplers" SOLO durante el entrenamiento (fit): al predecir o al
evaluar con los datos de prueba no se crean registros sintéticos.
"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn import FunctionSampler

from src.config import SEMILLA


def crear_smote(semilla: int = SEMILLA) -> SMOTE:
    """SMOTE: crea registros sintéticos de las clases minoritarias interpolando
    entre un registro y sus vecinos más cercanos de la misma clase."""
    return SMOTE(random_state=semilla)


def _agregar_ruido(X, y, proporcion: float, sigma: float, semilla: int):
    """Copia una parte de los registros y les suma ruido gaussiano leve.

    Como los datos ya están estandarizados (desviación 1), sigma = 0,02
    equivale a un ruido del 2 % de la desviación estándar de cada variable.
    """
    rng = np.random.default_rng(semilla)
    n_nuevos = int(len(X) * proporcion)
    indices = rng.choice(len(X), size=n_nuevos, replace=False)
    X_ruido = X[indices] + rng.normal(0.0, sigma, size=(n_nuevos, X.shape[1]))
    return np.vstack([X, X_ruido]), np.concatenate([np.asarray(y), np.asarray(y)[indices]])


def crear_aumento_ruido(proporcion: float = 0.5, sigma: float = 0.02,
                        semilla: int = SEMILLA) -> FunctionSampler:
    """Sampler que agrega `proporcion` × N registros con ruido gaussiano leve."""
    return FunctionSampler(
        func=_agregar_ruido,
        kw_args={"proporcion": proporcion, "sigma": sigma, "semilla": semilla},
        validate=False,
    )
