"""Dashboard del prototipo (OE4) – Streamlit, en español.

Ejecutar desde la raíz del proyecto:
    streamlit run app/dashboard.py

Muestra:
  - El estado del motor (Óptimo, Alerta o Crítico) con color, ícono y texto.
  - Gráficas dinámicas (plotly) de un "histórico" simulado.
  - Un formulario para ingresar valores de sensores y predecir.
  - Recomendaciones en lenguaje natural según el tipo de falla y la severidad.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import CARPETA_PROCESADOS, cargar_umbrales  # noqa: E402
from src.datos import VARIABLES  # noqa: E402
from src.prediccion import cargar_modelo, predecir, predecir_lote  # noqa: E402
from src.recomendaciones import generar_recomendacion  # noqa: E402

AVISO = "Las alertas son información de apoyo y no reemplazan una revisión técnica especializada."

# Nombre amigable de cada variable (las unidades solo donde el dataset/norma las define claramente)
ETIQUETAS = {
    "MAP": "MAP (presión del múltiple)",
    "TPS": "TPS (posición de la mariposa)",
    "Force": "Fuerza (N)",
    "Power": "Potencia (kW)",
    "RPM": "RPM (revoluciones por minuto)",
    "Consumption L/H": "Consumo (L/h)",
    "Consumption L/100KM": "Consumo (L/100 km)",
    "Speed": "Velocidad (km/h)",
    "CO": "CO (%)",
    "HC": "HC (ppm)",
    "CO2": "CO2 (%)",
    "O2": "O2 (%)",
    "Lambda": "Lambda",
    "AFR": "AFR (relación aire-combustible)",
}

# Estilo de cada estado: color + ícono + texto (no se depende solo del color)
ESTILOS = {
    "Óptimo": {"fondo": "#E6F4EA", "borde": "#1E7B34", "texto": "#0B3D17", "icono": "✅",
               "frase": "El motor funciona dentro de lo esperado."},
    "Alerta": {"fondo": "#FFF4E0", "borde": "#B26A00", "texto": "#4A2C00", "icono": "⚠️",
               "frase": "Se detectó una posible anomalía. Conviene revisarlo pronto."},
    "Crítico": {"fondo": "#FDECEA", "borde": "#B3261E", "texto": "#5C0F0A", "icono": "⛔",
                "frase": "Anomalía con emisiones por encima del límite legal. Requiere revisión."},
}
SIMBOLOS = {"Óptimo": "circle", "Alerta": "triangle-up", "Crítico": "x"}

st.set_page_config(page_title="Monitor de salud del motor", page_icon="🚗", layout="wide")


# ---------------------------------------------------------------------------
# Carga de datos y modelo (se guardan en caché para no repetir el trabajo)
# ---------------------------------------------------------------------------
@st.cache_resource
def obtener_modelo():
    return cargar_modelo()


@st.cache_data
def obtener_secuencia(n: int = 600) -> pd.DataFrame:
    """Secuencia de registros del conjunto de prueba, en el orden del CSV original."""
    prueba = pd.read_csv(CARPETA_PROCESADOS / "prueba.csv").sort_values("registro")
    # Se toman registros repartidos en todo el conjunto para recorrer los distintos ensayos
    paso = max(len(prueba) // n, 1)
    return prueba.iloc[::paso].head(n).reset_index(drop=True)


@st.cache_data
def obtener_valores_tipicos() -> dict:
    entrenamiento = pd.read_csv(CARPETA_PROCESADOS / "entrenamiento.csv")
    return entrenamiento[VARIABLES].median().round(3).to_dict()


def tarjeta_estado(resultado: dict) -> None:
    """Tarjeta grande con el estado: color de fondo, ícono y texto explícito."""
    e = ESTILOS[resultado["estado"]]
    st.markdown(
        f"""
        <div role="status" aria-live="polite" style="background:{e['fondo']};
             border-left:10px solid {e['borde']}; color:{e['texto']};
             padding:1rem 1.25rem; border-radius:0.5rem; margin-bottom:0.75rem;">
          <div style="font-size:1.6rem; font-weight:700;">
            <span aria-hidden="true">{e['icono']}</span> ESTADO: {resultado['estado'].upper()}
          </div>
          <div style="font-size:1.05rem; margin-top:0.25rem;">{e['frase']}</div>
          <div style="font-size:1rem; margin-top:0.25rem;">
            Tipo de falla detectado: <b>{resultado['nombre_falla']}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mostrar_recomendacion(resultado: dict, umbrales: dict) -> None:
    rec = generar_recomendacion(resultado, umbrales)
    st.markdown(f"#### 💬 Recomendación: {rec['titulo']}")
    st.write(rec["resumen"])
    st.write(rec["detalle_emisiones"])
    if rec["nota"]:
        st.caption(f"ℹ️ {rec['nota']}")
    col1, col2 = st.columns(2)
    if rec["causas"]:
        with col1:
            st.markdown("**Posibles causas**")
            st.markdown("\n".join(f"- {c}" for c in rec["causas"]))
    with col2 if rec["causas"] else col1:
        st.markdown("**Qué hacer**")
        st.markdown("\n".join(f"- {a}" for a in rec["acciones"]))


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------
st.title("🚗 Monitor de salud del motor")
st.caption("Prototipo de detección de anomalías en señales automotrices – UTS")
st.warning(f"**Aviso:** {AVISO}", icon="ℹ️")

try:
    paquete = obtener_modelo()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

umbrales = cargar_umbrales()
lim = umbrales["limites_emisiones"]

pestana_monitoreo, pestana_formulario = st.tabs(["📈 Monitoreo simulado", "📝 Ingresar valores"])

# --- Pestaña 1: histórico simulado -----------------------------------------
with pestana_monitoreo:
    st.info(
        "**Nota:** este \"histórico\" es una **secuencia de registros del conjunto de prueba** "
        "que simula el monitoreo de un vehículo. El dataset EngineFaultDB **no es una serie de "
        "tiempo**: son ensayos de laboratorio, por eso la posición en la secuencia no representa "
        "horas ni días reales.",
        icon="🧪",
    )
    secuencia = obtener_secuencia()
    predicciones = predecir_lote(secuencia, paquete, umbrales)

    posicion = st.slider("Registro actual de la secuencia", min_value=1,
                         max_value=len(secuencia), value=len(secuencia) // 2,
                         help="Mueva el control para avanzar o retroceder en la secuencia simulada.")
    actual = secuencia.iloc[posicion - 1]
    resultado_actual = predecir(actual[VARIABLES].to_dict(), paquete, umbrales)

    tarjeta_estado(resultado_actual)
    c1, c2, c3 = st.columns(3)
    c1.metric("CO (%)", f"{actual['CO']:.2f}", help=f"Límite: {lim['co_porcentaje']} %")
    c2.metric("HC (ppm)", f"{actual['HC']:.0f}", help=f"Límite: {lim['hc_ppm']} ppm")
    c3.metric("Lambda", f"{actual['Lambda']:.3f}", help="Referencia: 1 (mezcla ideal)")
    mostrar_recomendacion(resultado_actual, umbrales)

    st.markdown("#### Gráficas del histórico")
    ventana = st.select_slider("Registros a mostrar", options=[50, 100, 200, 400], value=100)
    inicio = max(0, posicion - ventana)
    tramo = secuencia.iloc[inicio:posicion]
    estados_tramo = predicciones["estado"].iloc[inicio:posicion]
    eje_x = list(range(inicio + 1, posicion + 1))

    variables = st.multiselect("Variables", options=VARIABLES, default=["CO", "HC", "Lambda"],
                               format_func=lambda v: ETIQUETAS[v])
    for variable in variables:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eje_x, y=tramo[variable], mode="lines", name=ETIQUETAS[variable],
                                 line=dict(color="#4C72B0")))
        if variable == "CO":
            fig.add_hline(y=lim["co_porcentaje"], line_dash="dash", line_color="#B3261E",
                          annotation_text=f"Límite {lim['co_porcentaje']} %")
        if variable == "HC":
            fig.add_hline(y=lim["hc_ppm"], line_dash="dash", line_color="#B3261E",
                          annotation_text=f"Límite {lim['hc_ppm']} ppm")
        if variable == "Lambda":
            fig.add_hline(y=1.0, line_dash="dot", line_color="#555",
                          annotation_text="Lambda = 1 (ideal)",
                          annotation_position="bottom right")
        fig.update_layout(title=ETIQUETAS[variable], height=260, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="Posición en la secuencia", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Estado a lo largo de la secuencia: color + forma del marcador
    fig = go.Figure()
    for estado, estilo in ESTILOS.items():
        mascara = estados_tramo == estado
        fig.add_trace(go.Scatter(
            x=[x for x, m in zip(eje_x, mascara) if m], y=[estado] * int(mascara.sum()),
            mode="markers", name=f"{estilo['icono']} {estado}",
            marker=dict(color=estilo["borde"], symbol=SIMBOLOS[estado], size=9)))
    fig.update_layout(title="Estado predicho en la secuencia", height=230,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Posición en la secuencia",
                      yaxis=dict(categoryorder="array", categoryarray=["Óptimo", "Alerta", "Crítico"]),
                      legend=dict(orientation="h", y=-0.35))
    st.plotly_chart(fig, use_container_width=True)

# --- Pestaña 2: formulario --------------------------------------------------
with pestana_formulario:
    st.write("Escriba los valores medidos por los sensores y presione **Analizar**. "
             "Los valores iniciales son valores típicos (medianas del conjunto de entrenamiento).")
    tipicos = obtener_valores_tipicos()
    with st.form("formulario_sensores"):
        valores = {}
        # Una fila de 3 columnas por cada 3 variables: en el celular las columnas se apilan
        # y así los campos conservan su orden
        for i, variable in enumerate(VARIABLES):
            if i % 3 == 0:
                columnas = st.columns(3)
            with columnas[i % 3]:
                valores[variable] = st.number_input(ETIQUETAS[variable], value=float(tipicos[variable]),
                                                    format="%.3f", key=f"in_{variable}")
        enviado = st.form_submit_button("🔍 Analizar", use_container_width=True)

    if enviado:
        resultado = predecir(valores, paquete, umbrales)
        tarjeta_estado(resultado)
        mostrar_recomendacion(resultado, umbrales)

st.divider()
st.caption(f"Modelo: {paquete['nombre']} · Límites de emisiones: Resolución 762 de 2022 "
           f"(CO {lim['co_porcentaje']} %, HC {lim['hc_ppm']} ppm) · {AVISO}")
