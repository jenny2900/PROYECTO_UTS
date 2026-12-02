"""OE3 – Entrena RF, XGBoost, SVM y MLP con GridSearchCV y elige el mejor.

Ejecutar desde la raíz del proyecto (después de scripts/preparar_datos.py):
    python scripts/entrenar.py

Salidas:
    reports/comparacion_modelos.csv
    reports/resultados_oe3.json          (todas las cifras, para los informes)
    reports/figures/oe3_*.png
    models/mejor_modelo.joblib
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (CARPETA_FIGURAS, CARPETA_MODELOS, CARPETA_PROCESADOS,  # noqa: E402
                        CARPETA_REPORTES, COLUMNA_FALLA, NOMBRES_FALLA, RUTA_MODELO,
                        SEMILLA, cargar_umbrales)
from src.datos import VARIABLES  # noqa: E402
from src.entrenamiento import definir_modelos, entrenar_con_grid, validar_por_segmentos  # noqa: E402
from src.etiquetado import ESTADOS, estado_salud  # noqa: E402
from src.evaluacion import (graficar_matriz, latencia_un_registro, metricas,  # noqa: E402
                            pares_confundidos)
from src.prediccion import predecir  # noqa: E402

# Criterios de éxito de la propuesta
META = {"accuracy": 0.85, "precision_macro": 0.85, "f1_macro": 0.80, "latencia_ms": 100.0}
TOLERANCIA_EMPATE_F1 = 0.005  # si dos modelos difieren menos que esto en F1 (CV), gana el más rápido


def main():
    inicio_total = time.time()
    umbrales = cargar_umbrales()
    with open(CARPETA_PROCESADOS / "config_preprocesamiento.json", encoding="utf-8") as f:
        usar_aumento = json.load(f)["usar_aumento"]

    entrenamiento = pd.read_csv(CARPETA_PROCESADOS / "entrenamiento.csv")
    prueba = pd.read_csv(CARPETA_PROCESADOS / "prueba.csv")
    X_tr, y_tr = entrenamiento[VARIABLES], entrenamiento[COLUMNA_FALLA]
    X_te, y_te = prueba[VARIABLES], prueba[COLUMNA_FALLA]
    clases = sorted(NOMBRES_FALLA)
    nombres_clases = [NOMBRES_FALLA[c] for c in clases]
    registro_latencia = X_te.iloc[[0]]  # un solo registro (DataFrame de 1 fila)

    # Datos completos ordenados y segmento de 1.000 registros (para la verificación de robustez)
    completo = pd.concat([entrenamiento, prueba]).sort_values("registro").reset_index(drop=True)
    segmentos = completo["registro"] // 1000

    resultados = []
    for nombre, definicion in definir_modelos().items():
        print(f"\n=== {nombre} ===", flush=True)
        r = entrenar_con_grid(nombre, definicion, X_tr, y_tr, usar_aumento=usar_aumento)
        pipe = r["pipeline"]

        # Evaluación del tipo de falla (4 clases) en prueba
        pred = pipe.predict(X_te).astype(int)
        m4 = metricas(y_te, pred, clases, nombres_clases)

        # Evaluación del SISTEMA en 3 estados: predicción del modelo + regla de umbrales
        estado_pred = estado_salud(pred, X_te["CO"], X_te["HC"], umbrales)
        m3 = metricas(prueba["Estado"], estado_pred, ESTADOS, ESTADOS)

        lat = latencia_un_registro(pipe.predict, registro_latencia, repeticiones=1000)

        # Verificación de robustez: validación por segmentos (mismos hiperparámetros)
        pred_seg = validar_por_segmentos(pipe, completo[VARIABLES], completo[COLUMNA_FALLA], segmentos)
        s4 = metricas(completo[COLUMNA_FALLA], pred_seg, clases, nombres_clases)
        s3 = metricas(completo["Estado"], estado_salud(pred_seg, completo["CO"], completo["HC"], umbrales),
                      ESTADOS, ESTADOS)
        r.update({"pred": pred, "m4": m4, "m3": m3, "latencia_ms": lat, "s4": s4, "s3": s3})
        resultados.append(r)
        print(f"Mejores parámetros: {r['mejores_parametros']}")
        print(f"CV F1 macro: {r['cv']['f1_macro']:.4f} | Prueba 4 clases F1: {m4['f1_macro']:.4f} "
              f"acc: {m4['accuracy']:.4f} | Sistema 3 estados acc: {m3['accuracy']:.4f} "
              f"F1: {m3['f1_macro']:.4f} | Latencia: {lat:.3f} ms | {r['tiempo_s']:.0f} s", flush=True)
        print(f"Por segmentos: 4 clases acc {s4['accuracy']:.4f} F1 {s4['f1_macro']:.4f} | "
              f"3 estados acc {s3['accuracy']:.4f} prec {s3['precision_macro']:.4f} F1 {s3['f1_macro']:.4f}",
              flush=True)

    # --- Selección del mejor modelo: F1 macro de CV, desempate por latencia ---
    mejor_f1 = max(r["cv"]["f1_macro"] for r in resultados)
    candidatos = [r for r in resultados if mejor_f1 - r["cv"]["f1_macro"] < TOLERANCIA_EMPATE_F1]
    mejor = min(candidatos, key=lambda r: r["latencia_ms"])
    print(f"\nMejor modelo: {mejor['nombre']}")

    paquete = {
        "pipeline": mejor["pipeline"],
        "nombre": mejor["nombre"],
        "mejores_parametros": mejor["mejores_parametros"],
        "variables": VARIABLES,
        "clases": NOMBRES_FALLA,
        "usar_aumento": usar_aumento,
        "semilla": SEMILLA,
    }
    CARPETA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(paquete, RUTA_MODELO)

    # Latencia del sistema completo (modelo + regla), como lo usa el dashboard
    registro_dict = registro_latencia.iloc[0].to_dict()
    lat_sistema = latencia_un_registro(lambda reg: predecir(reg, paquete, umbrales),
                                       registro_dict, repeticiones=1000)

    # --- Tabla comparativa ---
    filas = []
    for r in resultados:
        filas.append({
            "modelo": r["nombre"],
            "mejores_parametros": json.dumps(r["mejores_parametros"], default=str),
            "combinaciones_grid": r["combinaciones"],
            "filas_entrenamiento": r["filas_entrenamiento"],
            "tiempo_grid_s": round(r["tiempo_s"], 1),
            "cv_accuracy": round(r["cv"]["accuracy"], 4),
            "cv_precision_macro": round(r["cv"]["precision_macro"], 4),
            "cv_recall_macro": round(r["cv"]["recall_macro"], 4),
            "cv_f1_macro": round(r["cv"]["f1_macro"], 4),
            "cv_f1_macro_desv": round(r["cv_desv_f1"], 4),
            "prueba4_accuracy": round(r["m4"]["accuracy"], 4),
            "prueba4_precision_macro": round(r["m4"]["precision_macro"], 4),
            "prueba4_recall_macro": round(r["m4"]["recall_macro"], 4),
            "prueba4_f1_macro": round(r["m4"]["f1_macro"], 4),
            **{f"prueba4_f1_{NOMBRES_FALLA[c].lower().replace(' ', '_')}":
               round(r["m4"]["por_clase"].loc[NOMBRES_FALLA[c], "f1"], 4) for c in clases},
            "sistema3_accuracy": round(r["m3"]["accuracy"], 4),
            "sistema3_precision_macro": round(r["m3"]["precision_macro"], 4),
            "sistema3_recall_macro": round(r["m3"]["recall_macro"], 4),
            "sistema3_f1_macro": round(r["m3"]["f1_macro"], 4),
            "latencia_ms_mediana": round(r["latencia_ms"], 3),
            "segmentos4_accuracy": round(r["s4"]["accuracy"], 4),
            "segmentos4_f1_macro": round(r["s4"]["f1_macro"], 4),
            "segmentos3_accuracy": round(r["s3"]["accuracy"], 4),
            "segmentos3_precision_macro": round(r["s3"]["precision_macro"], 4),
            "segmentos3_recall_macro": round(r["s3"]["recall_macro"], 4),
            "segmentos3_f1_macro": round(r["s3"]["f1_macro"], 4),
            "seleccionado": r["nombre"] == mejor["nombre"],
        })
    tabla = pd.DataFrame(filas)
    tabla.to_csv(CARPETA_REPORTES / "comparacion_modelos.csv", index=False)

    # --- Figuras ---
    fig, ejes = plt.subplots(2, 2, figsize=(11, 9.5))
    for eje, r in zip(ejes.ravel(), resultados):
        graficar_matriz(r["m4"]["matriz"], nombres_clases,
                        f"{r['nombre']} – F1 macro {r['m4']['f1_macro']:.3f}", eje)
    fig.suptitle("Matrices de confusión – tipo de falla (conjunto de prueba)")
    fig.tight_layout()
    fig.savefig(CARPETA_FIGURAS / "oe3_matrices_confusion_4_clases.png", dpi=120)
    plt.close(fig)

    fig, eje = plt.subplots(figsize=(5.5, 5))
    graficar_matriz(mejor["m3"]["matriz"], ESTADOS,
                    f"Sistema completo ({mejor['nombre']} + regla)\n3 estados de salud – prueba", eje)
    fig.tight_layout()
    fig.savefig(CARPETA_FIGURAS / "oe3_matriz_confusion_3_estados.png", dpi=120)
    plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.8))
    graficar_matriz(mejor["s4"]["matriz"], nombres_clases,
                    f"{mejor['nombre']} – tipo de falla\nvalidación por segmentos", ejes[0])
    graficar_matriz(mejor["s3"]["matriz"], ESTADOS,
                    "Sistema en 3 estados\nvalidación por segmentos", ejes[1])
    fig.tight_layout()
    fig.savefig(CARPETA_FIGURAS / "oe3_validacion_por_segmentos.png", dpi=120)
    plt.close(fig)

    metr = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    etiquetas_m = ["Accuracy", "Precision macro", "Recall macro", "F1 macro"]
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for eje, clave, titulo in [(ejes[0], "m4", "Tipo de falla (4 clases)"),
                               (ejes[1], "m3", "Sistema en 3 estados (meta)")]:
        ancho = 0.2
        for k, r in enumerate(resultados):
            valores = [r[clave][mm] for mm in metr]
            eje.bar(np.arange(4) + k * ancho, valores, ancho, label=r["nombre"])
        eje.axhline(0.85, color="red", ls="--", lw=1, label="Meta 0,85 (accuracy y precision)")
        eje.axhline(0.80, color="orange", ls=":", lw=1, label="Meta 0,80 (F1)")
        eje.set_xticks(np.arange(4) + 1.5 * ancho, etiquetas_m)
        eje.set_ylim(0.5, 1.0)
        eje.set_title(titulo)
    ejes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Comparación de modelos en el conjunto de prueba")
    fig.tight_layout()
    fig.savefig(CARPETA_FIGURAS / "oe3_comparacion_modelos.png", dpi=120)
    plt.close(fig)

    fig, eje = plt.subplots(figsize=(8, 4.5))
    ancho = 0.2
    for k, r in enumerate(resultados):
        eje.bar(np.arange(4) + k * ancho, r["m4"]["por_clase"]["f1"].values, ancho, label=r["nombre"])
    eje.set_xticks(np.arange(4) + 1.5 * ancho, nombres_clases)
    eje.set_ylim(0, 1)
    eje.set_ylabel("F1")
    eje.set_title("F1 por tipo de falla (prueba)")
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CARPETA_FIGURAS / "oe3_f1_por_clase.png", dpi=120)
    plt.close(fig)

    # --- Análisis de errores del mejor modelo ---
    errores4 = pares_confundidos(mejor["m4"]["matriz"], nombres_clases)
    errores3 = pares_confundidos(mejor["m3"]["matriz"], ESTADOS)
    # ¿Los errores del sistema vienen del modelo o de la regla? La regla usa CO/HC medidos,
    # por eso un error de estado solo ocurre si el modelo confunde "normal" con "falla".
    pred = mejor["pred"]
    estado_pred = estado_salud(pred, X_te["CO"], X_te["HC"], umbrales)
    err_estado = estado_pred != prueba["Estado"].values
    cruza_normal = (pred == 0) != (y_te.values == 0)
    # Errores 4 clases que NO cambian el estado (p. ej., pobre ↔ bajo voltaje)
    err4 = pred != y_te.values
    sin_efecto = err4 & ~err_estado

    cumple = {
        "accuracy": mejor["m3"]["accuracy"] >= META["accuracy"],
        "precision_macro": mejor["m3"]["precision_macro"] >= META["precision_macro"],
        "f1_macro": mejor["m3"]["f1_macro"] >= META["f1_macro"],
        "latencia_ms": lat_sistema < META["latencia_ms"],
    }

    salida = {
        "mejor_modelo": mejor["nombre"],
        "regla_seleccion": f"Mayor F1 macro en CV; si la diferencia es < {TOLERANCIA_EMPATE_F1}, gana la menor latencia.",
        "usar_aumento": usar_aumento,
        "tiempo_total_s": round(time.time() - inicio_total, 1),
        "latencia_sistema_ms": round(lat_sistema, 3),
        "meta": META,
        "cumple_meta_sistema3": cumple,
        "modelos": {r["nombre"]: {
            "mejores_parametros": r["mejores_parametros"],
            "cv": r["cv"], "cv_desv_f1": r["cv_desv_f1"],
            "tiempo_s": r["tiempo_s"], "filas_entrenamiento": r["filas_entrenamiento"],
            "latencia_ms": r["latencia_ms"],
            "prueba4": {k: float(r["m4"][k]) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
            "prueba4_por_clase": r["m4"]["por_clase"].round(4).to_dict(orient="index"),
            "prueba4_matriz": r["m4"]["matriz"].tolist(),
            "sistema3": {k: float(r["m3"][k]) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
            "sistema3_por_clase": r["m3"]["por_clase"].round(4).to_dict(orient="index"),
            "sistema3_matriz": r["m3"]["matriz"].tolist(),
            "segmentos4": {k: float(r["s4"][k]) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
            "segmentos4_por_clase": r["s4"]["por_clase"].round(4).to_dict(orient="index"),
            "segmentos4_matriz": r["s4"]["matriz"].tolist(),
            "segmentos3": {k: float(r["s3"][k]) for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
            "segmentos3_por_clase": r["s3"]["por_clase"].round(4).to_dict(orient="index"),
            "segmentos3_matriz": r["s3"]["matriz"].tolist(),
        } for r in resultados},
        "errores_4_clases": errores4.to_dict(orient="records"),
        "errores_3_estados": errores3.to_dict(orient="records"),
        "diagnostico_errores": {
            "errores_4_clases": int(err4.sum()),
            "errores_4_clases_sin_efecto_en_estado": int(sin_efecto.sum()),
            "errores_estado": int(err_estado.sum()),
            "errores_estado_por_confundir_normal_y_falla": int((err_estado & cruza_normal).sum()),
            "registros_prueba": int(len(y_te)),
        },
    }
    with open(CARPETA_REPORTES / "resultados_oe3.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False, default=str)

    print("\n", tabla[["modelo", "cv_f1_macro", "prueba4_accuracy", "prueba4_f1_macro",
                       "sistema3_accuracy", "sistema3_precision_macro", "sistema3_f1_macro",
                       "latencia_ms_mediana", "tiempo_grid_s", "segmentos4_accuracy",
                       "segmentos3_accuracy", "segmentos3_precision_macro", "segmentos3_f1_macro"]].to_string(index=False))
    print(f"\nLatencia del sistema completo: {lat_sistema:.3f} ms")
    print("Cumple meta (sistema 3 estados):", cumple)
    print(f"Tiempo total: {(time.time() - inicio_total) / 60:.1f} min")


if __name__ == "__main__":
    main()
