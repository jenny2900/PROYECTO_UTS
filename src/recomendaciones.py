"""Recomendaciones en lenguaje natural basadas en plantillas (OE4).

La recomendación depende de dos cosas:
  1. El tipo de falla que predice el modelo (normal, mezcla rica, mezcla pobre, bajo voltaje).
  2. La severidad (estado de salud): Óptimo, Alerta o Crítico.

No se usa inteligencia artificial generativa: son textos fijos (plantillas) a los que
se les insertan los valores medidos. Así el mensaje es predecible y verificable.
Las causas listadas son orientativas; el diagnóstico final lo hace un técnico.
"""

# Descripción y causas frecuentes por tipo de falla
PLANTILLAS_FALLA = {
    0: {
        "titulo": "Sin patrón de falla",
        "descripcion": "Las lecturas se parecen a las de un motor funcionando con normalidad.",
        "causas": [],
        "acciones": ["Mantener el plan de mantenimiento preventivo del fabricante."],
    },
    1: {
        "titulo": "Posible mezcla rica",
        "descripcion": ("El motor parece estar recibiendo más combustible del necesario "
                        "para el aire que entra (lambda menor que 1)."),
        "causas": [
            "Inyectores que gotean o quedan abiertos.",
            "Presión de combustible demasiado alta (regulador defectuoso).",
            "Sensor de oxígeno o sensor de presión del múltiple (MAP) con lecturas erróneas.",
            "Filtro de aire obstruido.",
        ],
        "acciones": [
            "Revisar inyectores y presión de combustible.",
            "Verificar el sensor de oxígeno y el sensor MAP.",
            "Revisar o cambiar el filtro de aire.",
        ],
    },
    2: {
        "titulo": "Posible mezcla pobre",
        "descripcion": ("El motor parece estar recibiendo menos combustible del necesario "
                        "para el aire que entra (lambda mayor que 1)."),
        "causas": [
            "Entradas de aire no medido (fugas de vacío en mangueras o empaques).",
            "Inyectores obstruidos o sucios.",
            "Bomba o filtro de combustible con bajo caudal.",
            "Sensor de presión del múltiple (MAP) con lecturas erróneas.",
        ],
        "acciones": [
            "Buscar fugas de vacío en mangueras y empaques del múltiple de admisión.",
            "Limpiar o revisar inyectores.",
            "Medir la presión de la bomba y revisar el filtro de combustible.",
        ],
    },
    3: {
        "titulo": "Posible bajo voltaje",
        "descripcion": ("El sistema eléctrico podría estar entregando menos voltaje del necesario, "
                        "lo que afecta a los inyectores, el encendido y los sensores."),
        "causas": [
            "Batería descargada o en mal estado.",
            "Alternador que no carga correctamente.",
            "Bornes sulfatados o conexiones a tierra (masa) flojas.",
        ],
        "acciones": [
            "Medir el voltaje de la batería con el motor apagado y encendido.",
            "Revisar el alternador y la correa que lo mueve.",
            "Limpiar y ajustar bornes y conexiones a tierra.",
        ],
    },
}

# Mensaje según la severidad
PLANTILLAS_SEVERIDAD = {
    "Óptimo": "No se requiere ninguna acción inmediata.",
    "Alerta": ("Se recomienda programar una revisión en un taller en los próximos días "
               "para evitar que el problema empeore."),
    "Crítico": ("Las emisiones superan el límite legal. Se recomienda llevar el vehículo a un "
                "taller lo antes posible y evitar trayectos largos hasta revisarlo. Con estas "
                "emisiones el vehículo podría no aprobar la revisión de gases."),
}


def generar_recomendacion(resultado: dict, umbrales: dict) -> dict:
    """Arma la recomendación a partir del resultado de src.prediccion.predecir().

    Retorna un diccionario con 'titulo', 'resumen', 'causas', 'acciones' y 'detalle_emisiones'.
    """
    falla = resultado["falla"]
    estado = resultado["estado"]
    plantilla = PLANTILLAS_FALLA[falla]
    lim = umbrales["limites_emisiones"]
    lambda_ref = umbrales["lambda_referencia"]["valor"]

    # Texto sobre las emisiones medidas frente al límite normativo
    partes = []
    if resultado["co"] > lim["co_porcentaje"]:
        partes.append(f"el CO medido ({resultado['co']:.2f} %) supera el límite de {lim['co_porcentaje']} %")
    if resultado["hc"] > lim["hc_ppm"]:
        partes.append(f"los HC medidos ({resultado['hc']:.0f} ppm) superan el límite de {lim['hc_ppm']} ppm")
    if partes:
        detalle = "Atención: " + " y ".join(partes) + " (Resolución 762 de 2022)."
    else:
        detalle = (f"CO ({resultado['co']:.2f} %) y HC ({resultado['hc']:.0f} ppm) están dentro de "
                   "los límites de la Resolución 762 de 2022.")

    # Referencia de lambda (1 = mezcla ideal)
    lam = resultado["lambda"]
    if lam < lambda_ref:
        detalle += f" Lambda = {lam:.2f}: por debajo de {lambda_ref:.0f} (tendencia a mezcla rica)."
    elif lam > lambda_ref:
        detalle += f" Lambda = {lam:.2f}: por encima de {lambda_ref:.0f} (tendencia a mezcla pobre)."
    else:
        detalle += f" Lambda = {lam:.2f}: mezcla ideal."

    # Caso especial: sin falla pero con emisiones fuera de norma
    if falla == 0 and estado == "Alerta":
        resumen = ("No se reconoce un tipo de falla, pero las emisiones están fuera de la norma. "
                   + PLANTILLAS_SEVERIDAD["Alerta"])
        acciones = ["Realizar un análisis de gases y una revisión de la combustión en un taller."]
    else:
        resumen = f"{plantilla['descripcion']} {PLANTILLAS_SEVERIDAD[estado]}"
        acciones = plantilla["acciones"]

    # Limitación conocida del modelo (ver reports/informe_validacion.md): con estos sensores,
    # mezcla pobre y bajo voltaje producen lecturas casi idénticas y se confunden entre sí.
    nota = ""
    if falla in (2, 3):
        otra = PLANTILLAS_FALLA[3 if falla == 2 else 2]["titulo"].lower()
        nota = (f"Nota: el sistema no distingue de forma confiable este caso de una {otra}; "
                "conviene revisar ambas posibles causas.")

    return {
        "titulo": plantilla["titulo"],
        "nota": nota,
        "resumen": resumen,
        "causas": plantilla["causas"],
        "acciones": acciones,
        "detalle_emisiones": detalle,
    }
