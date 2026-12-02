"""Entrenamiento y selección del modelo de tipo de falla (OE3).

Modelos: Random Forest, XGBoost, SVM y MLP.
Búsqueda de hiperparámetros: SOLO GridSearchCV (prueba todas las combinaciones
de una grilla pequeña) con validación cruzada estratificada de 5 pliegues.

Cada modelo se entrena dentro de un Pipeline de imbalanced-learn:
    imputación → recorte IQR → StandardScaler → SMOTE → [aumento con ruido] → modelo
así el preprocesamiento y SMOTE se ajustan solo con los pliegues de entrenamiento.
"""
import time

import pandas as pd
from imblearn.pipeline import Pipeline as PipelineImb
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.balanceo import crear_aumento_ruido, crear_smote
from src.config import SEMILLA
from src.preprocesamiento import pasos_preprocesamiento

# Métricas calculadas en la validación cruzada; se elige con F1 macro
METRICAS_CV = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def definir_modelos() -> dict:
    """Modelos y grillas de hiperparámetros (pequeñas para terminar en < 2 h).

    `max_filas`: si no es None, el modelo se entrena con una muestra
    estratificada de ese tamaño (previsto para SVM si resultaba lento).
    """
    return {
        "Random Forest": {
            "modelo": RandomForestClassifier(random_state=SEMILLA, n_jobs=1),
            "grilla": {
                "n_estimators": [100, 300],     # número de árboles
                "max_depth": [None, 20],        # profundidad máxima
                "min_samples_leaf": [1, 5],     # registros mínimos por hoja
            },
            "max_filas": None,
        },
        "XGBoost": {
            "modelo": XGBClassifier(random_state=SEMILLA, n_jobs=1, tree_method="hist",
                                    eval_metric="mlogloss"),
            "grilla": {
                "n_estimators": [200, 500],     # número de árboles (rondas)
                "max_depth": [4, 8],
                "learning_rate": [0.05, 0.1],   # tamaño del paso de cada árbol
            },
            "max_filas": None,
        },
        "SVM": {
            "modelo": SVC(kernel="rbf", random_state=SEMILLA),
            "grilla": {
                "C": [1, 10, 100],              # penalización de errores
                "gamma": ["scale", 0.1],        # alcance de cada punto en el kernel RBF
            },
            # Medido: un ajuste con todo el entrenamiento tarda ~19 s, así que
            # no fue necesario usar la muestra de 25.000 filas.
            "max_filas": None,
        },
        "MLP": {
            "modelo": MLPClassifier(max_iter=300, early_stopping=True, random_state=SEMILLA),
            "grilla": {
                "hidden_layer_sizes": [(64,), (128, 64)],  # neuronas por capa oculta
                "alpha": [1e-4, 1e-3],                    # regularización L2
            },
            "max_filas": None,
        },
    }


def construir_pipeline(modelo, usar_aumento: bool = False) -> PipelineImb:
    """Pipeline completo: preprocesamiento + SMOTE (+ aumento) + modelo."""
    pasos = [*pasos_preprocesamiento(), ("smote", crear_smote())]
    if usar_aumento:
        pasos.append(("ruido", crear_aumento_ruido()))
    pasos.append(("modelo", modelo))
    return PipelineImb(pasos)


def entrenar_con_grid(nombre: str, definicion: dict, X: pd.DataFrame, y: pd.Series,
                      usar_aumento: bool = False, n_jobs: int = -1) -> dict:
    """Ejecuta GridSearchCV para un modelo y devuelve el mejor pipeline y sus métricas de CV."""
    if definicion["max_filas"] and len(X) > definicion["max_filas"]:
        X, _, y, _ = train_test_split(X, y, train_size=definicion["max_filas"],
                                      stratify=y, random_state=SEMILLA)
    grilla = {f"modelo__{k}": v for k, v in definicion["grilla"].items()}
    busqueda = GridSearchCV(
        construir_pipeline(definicion["modelo"], usar_aumento),
        param_grid=grilla,
        scoring=METRICAS_CV,
        refit="f1_macro",   # el mejor se elige por F1 macro y se reentrena con todo X
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA),
        n_jobs=n_jobs,
    )
    inicio = time.time()
    busqueda.fit(X, y)
    duracion = time.time() - inicio
    i = busqueda.best_index_
    res = busqueda.cv_results_
    return {
        "nombre": nombre,
        "pipeline": busqueda.best_estimator_,
        "mejores_parametros": {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()},
        "cv": {m: float(res[f"mean_test_{m}"][i]) for m in METRICAS_CV},
        "cv_desv_f1": float(res["std_test_f1_macro"][i]),
        "combinaciones": len(res["params"]),
        "filas_entrenamiento": len(X),
        "tiempo_s": duracion,
    }


def validar_por_segmentos(pipeline, X: pd.DataFrame, y: pd.Series, grupos: pd.Series,
                          n_pliegues: int = 5):
    """Verificación de robustez: validación cruzada dejando fuera SEGMENTOS completos.

    EngineFaultDB está formado por segmentos de 1.000 registros tomados en condiciones
    casi constantes. Con una división aleatoria, registros "vecinos" del mismo segmento
    quedan en entrenamiento y en prueba, y el modelo puede reconocer el ensayo en vez
    de la falla. Aquí cada segmento queda completo en un solo pliegue
    (StratifiedGroupKFold), lo que simula datos de un ensayo que el modelo nunca vio.

    Retorna las predicciones fuera de pliegue para cada registro.
    """
    cv = StratifiedGroupKFold(n_splits=n_pliegues, shuffle=True, random_state=SEMILLA)
    return cross_val_predict(clone(pipeline), X, y, groups=grupos, cv=cv, n_jobs=-1)
