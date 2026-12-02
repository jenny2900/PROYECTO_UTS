"""Dashboard del prototipo (OE4) – Streamlit, en español.

Ejecutar desde la raíz del proyecto:
    streamlit run app/dashboard.py

Muestra:
  - El estado del motor (Óptimo, Alerta o Crítico) con color, ícono y texto.
  - Gráficas dinámicas (plotly) de un "histórico" simulado.
  - Un formulario para ingresar valores de sensores y predecir.
  - Recomendaciones en lenguaje natural según el tipo de falla y la severidad.

Diseño visual: estilo "dark neumorphism". El tema base está en .streamlit/config.toml
y el resto (relieves, sombras, tipografía) se define con CSS en aplicar_estilos().
"""
import html
import math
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

# ---------------------------------------------------------------------------
# Paleta y sombras del estilo neumórfico oscuro
# ---------------------------------------------------------------------------
FONDO = "#1e2129"     # fondo uniforme: las tarjetas usan este mismo color
TEXTO = "#d6dae3"     # texto principal
GRIS = "#8a92a3"      # etiquetas pequeñas (contraste 5,15:1 con el fondo)
NEON = "#00d4ff"      # acento azul neón: SOLO decorativo, nunca indica un estado
RELIEVE = "8px 8px 18px #121419, -6px -6px 16px #2a2e39"                  # elemento en relieve
HUNDIDO = "inset 4px 4px 8px #14161c, inset -4px -4px 8px #282c36"        # elemento hundido


def _svg(trazos: str, tam: int = 24, grosor: float = 2) -> str:
    """Ícono SVG de línea que toma el color del texto que lo rodea (currentColor)."""
    return (f'<svg aria-hidden="true" width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="{grosor}" stroke-linecap="round" '
            f'stroke-linejoin="round">{trazos}</svg>')


# Íconos de cada estado (forma distinta para no depender solo del color)
ICONO_OPTIMO = '<circle cx="12" cy="12" r="9"/><polyline points="8 12.5 11 15.5 16.5 9"/>'
ICONO_ALERTA = ('<path d="M12 3.5 22 20.5H2Z"/><line x1="12" y1="10" x2="12" y2="14.5"/>'
                '<line x1="12" y1="17.5" x2="12.01" y2="17.5"/>')
ICONO_CRITICO = ('<polygon points="8 2.5 16 2.5 21.5 8 21.5 16 16 21.5 8 21.5 2.5 16 2.5 8"/>'
                 '<line x1="9" y1="9" x2="15" y2="15"/><line x1="15" y1="9" x2="9" y2="15"/>')

# Íconos decorativos (en azul neón) de las métricas y de la recomendación
ICONO_CO = ('<path d="M7 18a4 4 0 0 1-.6-7.95A6 6 0 0 1 18 9a4.5 4.5 0 0 1-.5 9Z"/>'
            '<line x1="8" y1="21.5" x2="16" y2="21.5"/>')
ICONO_HC = '<path d="M12 2.5s6.5 7 6.5 11.5a6.5 6.5 0 0 1-13 0C5.5 9.5 12 2.5 12 2.5Z"/>'
ICONO_LAMBDA = '<path d="M6 21 11.5 9"/><path d="M4.5 3H7c1.4 0 2.3.6 3 2l7.5 16"/>'
ICONO_RECOMENDACION = ('<path d="M9 18h6"/><path d="M10 21.5h4"/>'
                       '<path d="M12 2.5a6.5 6.5 0 0 0-4 11.6c.7.6 1 1.4 1 2.2V17h6v-.7c0-.8.3-1.6 '
                       '1-2.2A6.5 6.5 0 0 0 12 2.5Z"/>')

# Estilo de cada estado: color + ícono + texto (no se depende solo del color).
# Colores elegidos para ser legibles sobre el fondo oscuro (contraste > 4,5:1 con #1e2129).
# "nivel" solo define el largo decorativo del arco del medidor.
ESTILOS = {
    "Óptimo": {"color": "#4ade80", "icono": ICONO_OPTIMO, "nivel": 0.25,
               "frase": "El motor funciona dentro de lo esperado."},
    "Alerta": {"color": "#fbbf24", "icono": ICONO_ALERTA, "nivel": 0.60,
               "frase": "Se detectó una posible anomalía. Conviene revisarlo pronto."},
    "Crítico": {"color": "#f87171", "icono": ICONO_CRITICO, "nivel": 0.90,
                "frase": "Anomalía con emisiones por encima del límite legal. Requiere revisión."},
}
SIMBOLOS = {"Óptimo": "circle", "Alerta": "triangle-up", "Crítico": "x"}

st.set_page_config(page_title="Monitor de salud del motor", page_icon=":material/speed:", layout="wide")


def aplicar_estilos() -> None:
    """CSS del estilo neumórfico: tipografía, tarjetas en relieve y elementos hundidos."""
    st.markdown(
        f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500&display=swap');

/* --- Base: fondo uniforme y tipografía Poppins --- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
  background: {FONDO} !important;
}}
/* Los íconos de Streamlit usan su propia fuente (Material Symbols): se excluyen */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
.stApp span:not([data-testid*="Icon"]), .stApp div {{
  font-family: 'Poppins', sans-serif;
}}
.stApp p, .stApp li {{ font-weight: 300; color: {TEXTO}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family: 'Poppins', sans-serif; font-weight: 500;
  color: #eef1f6; letter-spacing: .2px; }}
.stApp h1 {{ font-size: 2rem; padding-bottom: .1rem; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {GRIS} !important;
  font-weight: 300; }}
[data-testid="stWidgetLabel"] p {{ color: {GRIS} !important; font-size: .85rem; font-weight: 400; }}
.block-container {{ padding-top: 2.5rem; max-width: 1200px; }}
[data-testid="stDecoration"] {{ display: none; }}

/* --- Elementos hundidos: aviso y nota --- */
[data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {{
  background: {FONDO} !important; box-shadow: {HUNDIDO}; border: none !important;
  border-radius: 20px !important;
}}
[data-testid="stAlert"] p {{ color: {TEXTO} !important; font-weight: 300; }}
[data-testid="stAlert"] strong {{ font-weight: 500; color: #eef1f6; }}
[data-testid="stAlertDynamicIcon"] {{ color: {NEON} !important; text-shadow: 0 0 8px {NEON}99; }}

/* --- Pestañas tipo "pastilla" dentro de un contenedor hundido --- */
[data-testid="stTabs"] [role="tablist"] {{
  background: {FONDO}; box-shadow: {HUNDIDO}; border: none !important; border-radius: 22px;
  padding: 6px; gap: 6px; width: fit-content; max-width: 100%; margin-bottom: 1rem;
}}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none !important; }}
[data-testid="stTab"] {{
  background: transparent !important; border: none !important; border-radius: 18px !important;
  padding: .45rem 1.2rem !important; height: auto !important; color: {GRIS} !important;
  transition: all .2s ease;
}}
[data-testid="stTab"] p {{ color: inherit !important; font-weight: 400; }}
[data-testid="stTab"][aria-selected="true"] {{
  background: {FONDO} !important; box-shadow: 5px 5px 12px #121419, -4px -4px 10px #2a2e39;
  color: {NEON} !important; text-shadow: 0 0 8px {NEON}66;
}}

/* --- Deslizadores: barra hundida, relleno y perilla en neón con brillo --- */
[data-testid="stSlider"] [role="group"] > div > div:first-child {{
  height: 10px !important; border-radius: 10px; box-shadow: {HUNDIDO};
}}
[data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {{
  background: {FONDO} !important; border: 3px solid {NEON}; width: 20px !important;
  height: 20px !important; box-shadow: 0 0 10px {NEON}aa, 3px 3px 6px #121419;
}}
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {{ color: {NEON} !important; font-weight: 400; }}

/* --- Gráficas: fondo hundido --- */
[data-testid="stPlotlyChart"] {{
  background: {FONDO}; box-shadow: {HUNDIDO}; border-radius: 20px; padding: 10px 8px 4px;
  margin-bottom: .6rem;
}}

/* --- Formulario, entradas y selectores --- */
[data-testid="stForm"] {{
  background: {FONDO}; box-shadow: {RELIEVE}; border: none; border-radius: 24px; padding: 1.4rem;
}}
[data-testid="stNumberInputContainer"], [data-baseweb="select"] > div {{
  background: {FONDO} !important; box-shadow: {HUNDIDO}; border: none !important;
  border-radius: 14px !important;
}}
[data-testid="stNumberInputContainer"] input, [data-baseweb="input"], [data-baseweb="base-input"] {{
  background: transparent !important; color: {TEXTO} !important; font-weight: 300;
}}
[data-testid="stNumberInputContainer"] button {{ background: transparent !important; color: {GRIS}; }}
[data-testid="stMultiSelect"] [data-tag] {{ background: {FONDO} !important;
  box-shadow: 3px 3px 6px #121419, -2px -2px 5px #2a2e39; border-radius: 12px !important; }}
[data-testid="stMultiSelect"] [data-tag] span, [data-testid="stMultiSelect"] [data-tag] button {{
  color: {NEON} !important; }}
[data-testid="stMultiSelect"] [role="group"] {{ background: {FONDO} !important; box-shadow: {HUNDIDO};
  border: none !important; border-radius: 14px !important; }}
.stFormSubmitButton button, .stButton button {{
  background: {FONDO} !important; color: {NEON} !important; border: none !important;
  border-radius: 18px !important; box-shadow: {RELIEVE}; font-weight: 500;
  text-shadow: 0 0 8px {NEON}66; padding: .6rem 1rem;
}}
.stFormSubmitButton button:active, .stButton button:active {{ box-shadow: {HUNDIDO}; }}
hr {{ border-color: #2a2e39 !important; }}

/* --- Tarjetas propias (estado, métricas, recomendación) --- */
.neo-card {{ background: {FONDO}; box-shadow: {RELIEVE}; border-radius: 24px; padding: 1.4rem;
  margin: .4rem 0 1.4rem; color: {TEXTO}; font-family: 'Poppins', sans-serif; }}
.neo-estado {{ display: flex; align-items: center; gap: 2rem; flex-wrap: wrap; }}
.neo-medidor {{ position: relative; width: 220px; height: 220px; flex: 0 0 auto; margin: 0 auto; }}
.neo-medidor svg.anillo {{ position: absolute; inset: 0; }}
.neo-centro {{ position: absolute; inset: 42px; border-radius: 50%; background: {FONDO};
  box-shadow: {HUNDIDO}; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 4px; }}
.neo-centro .texto-estado {{ font-size: 1.05rem; font-weight: 500; letter-spacing: 1.5px; }}
.neo-estado-info {{ flex: 1 1 260px; min-width: 0; }}
.neo-etiqueta {{ color: {GRIS}; font-size: .8rem; font-weight: 400; text-transform: uppercase;
  letter-spacing: 1px; }}
.neo-estado-titulo {{ font-size: 1.6rem; font-weight: 500; margin: .2rem 0 .4rem;
  display: flex; align-items: center; gap: .5rem; }}
.neo-estado-info p {{ margin: .25rem 0; font-weight: 300; }}
.neo-estado-info b {{ font-weight: 500; color: #eef1f6; }}
.neo-metrica {{ display: flex; flex-direction: column; gap: .35rem; padding: 1.1rem 1.3rem; }}
.neo-metrica .neo-etiqueta {{ text-transform: none; font-size: .85rem; }}
.neo-metrica .fila {{ display: flex; align-items: center; justify-content: space-between; }}
.neo-icono {{ color: {NEON}; filter: drop-shadow(0 0 5px {NEON}99); display: inline-flex; }}
.neo-icono-hundido {{ width: 54px; height: 54px; border-radius: 50%; box-shadow: {HUNDIDO};
  display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto; }}
.neo-valor {{ font-size: 26px; font-weight: 300; color: #eef1f6; line-height: 1.2; }}
.neo-pie {{ color: {GRIS}; font-size: .78rem; font-weight: 300; }}
.neo-rec-cabecera {{ display: flex; align-items: center; gap: 1rem; margin-bottom: .8rem; }}
.neo-rec-cabecera h4 {{ margin: 0; padding: 0; font-weight: 500; color: #eef1f6; }}
.neo-card p {{ font-weight: 300; margin: .35rem 0; color: {TEXTO}; }}
.neo-nota {{ color: {GRIS} !important; font-size: .9rem; }}
.neo-columnas {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-top: .8rem; }}
.neo-columnas h5 {{ font-weight: 500; font-size: .95rem; color: #eef1f6; margin: 0 0 .3rem; padding: 0; }}
.neo-columnas ul {{ margin: 0; padding-left: 1.1rem; }}
.neo-columnas li {{ font-weight: 300; margin: .2rem 0; color: {TEXTO}; }}

/* --- Celular: medidor más pequeño, una sola columna --- */
@media (max-width: 640px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; padding-top: 1.5rem; }}
  .stApp h1 {{ font-size: 1.5rem; }}
  .neo-card {{ padding: 1.1rem; border-radius: 20px; }}
  .neo-estado {{ gap: 1rem; }}
  .neo-medidor {{ width: 180px; height: 180px; }}
  .neo-centro {{ inset: 34px; }}
  .neo-estado-titulo {{ font-size: 1.3rem; }}
  .neo-columnas {{ grid-template-columns: 1fr; gap: .8rem; }}
  [data-testid="stTab"] {{ padding: .4rem .8rem !important; }}
}}
</style>""",
        unsafe_allow_html=True,
    )


def mostrar_html(fragmento: str) -> None:
    """Muestra HTML propio; se quitan sangrías para que markdown no lo trate como código."""
    st.markdown(" ".join(linea.strip() for linea in fragmento.splitlines()), unsafe_allow_html=True)


def medidor_svg(nivel: float) -> str:
    """Anillo tipo termostato (270°): pista hundida, arco neón con brillo y perilla.

    Es solo decorativo (aria-hidden); el estado se comunica con el ícono y el texto del centro.
    """
    radio, centro, apertura = 88, 110, 270
    longitud = 2 * math.pi * radio
    arco_total = longitud * apertura / 360
    arco = arco_total * nivel
    # Posición de la perilla al final del arco (el arco empieza a 135°, abajo a la izquierda)
    angulo = math.radians(135 + apertura * nivel)
    px, py = centro + radio * math.cos(angulo), centro + radio * math.sin(angulo)
    return f"""
    <svg class="anillo" aria-hidden="true" viewBox="0 0 220 220" width="100%" height="100%">
      <defs><filter id="brillo" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="3" result="b"/>
        <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
      <circle cx="{centro}" cy="{centro}" r="{radio}" fill="none" stroke="#16181e" stroke-width="16"
        stroke-linecap="round" stroke-dasharray="{arco_total:.1f} {longitud:.1f}"
        transform="rotate(135 {centro} {centro})"/>
      <circle cx="{centro}" cy="{centro}" r="{radio}" fill="none" stroke="#262a34" stroke-width="2"
        stroke-dasharray="{arco_total:.1f} {longitud:.1f}" transform="rotate(135 {centro} {centro})"
        opacity=".6"/>
      <circle cx="{centro}" cy="{centro}" r="{radio}" fill="none" stroke="{NEON}" stroke-width="8"
        stroke-linecap="round" stroke-dasharray="{arco:.1f} {longitud:.1f}" filter="url(#brillo)"
        transform="rotate(135 {centro} {centro})"/>
      <circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="{FONDO}" stroke="{NEON}" stroke-width="3"
        filter="url(#brillo)"/>
    </svg>"""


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
    """Tarjeta grande con medidor tipo termostato; el estado va con color, ícono y texto."""
    e = ESTILOS[resultado["estado"]]
    estado = resultado["estado"]
    mostrar_html(f"""
        <div class="neo-card" role="status" aria-live="polite">
          <div class="neo-estado">
            <div class="neo-medidor">
              {medidor_svg(e['nivel'])}
              <div class="neo-centro" style="color:{e['color']};">
                {_svg(e['icono'], tam=40)}
                <span class="texto-estado">{estado.upper()}</span>
              </div>
            </div>
            <div class="neo-estado-info">
              <div class="neo-etiqueta">Estado del motor</div>
              <div class="neo-estado-titulo" style="color:{e['color']};">
                {_svg(e['icono'], tam=26)}<span>ESTADO: {estado.upper()}</span>
              </div>
              <p>{e['frase']}</p>
              <p>Tipo de falla detectado: <b>{html.escape(resultado['nombre_falla'])}</b></p>
            </div>
          </div>
        </div>""")


def tarjeta_metrica(icono: str, etiqueta: str, valor: str, pie: str) -> None:
    """Tarjeta en relieve con una métrica: ícono neón, número grande y fino, etiqueta gris."""
    mostrar_html(f"""
        <div class="neo-card neo-metrica">
          <div class="fila"><span class="neo-etiqueta">{etiqueta}</span>
            <span class="neo-icono">{_svg(icono, tam=22, grosor=1.8)}</span></div>
          <div class="neo-valor">{valor}</div>
          <div class="neo-pie">{pie}</div>
        </div>""")


def mostrar_recomendacion(resultado: dict, umbrales: dict) -> None:
    rec = generar_recomendacion(resultado, umbrales)
    esc = html.escape
    nota = f'<p class="neo-nota">{esc(rec["nota"])}</p>' if rec["nota"] else ""
    causas = ""
    if rec["causas"]:
        causas = ("<div><h5>Posibles causas</h5><ul>"
                  + "".join(f"<li>{esc(c)}</li>" for c in rec["causas"]) + "</ul></div>")
    acciones = ("<div><h5>Qué hacer</h5><ul>"
                + "".join(f"<li>{esc(a)}</li>" for a in rec["acciones"]) + "</ul></div>")
    mostrar_html(f"""
        <div class="neo-card">
          <div class="neo-rec-cabecera">
            <span class="neo-icono-hundido"><span class="neo-icono">
              {_svg(ICONO_RECOMENDACION, tam=26, grosor=1.8)}</span></span>
            <div><div class="neo-etiqueta">Recomendación</div><h4>{esc(rec['titulo'])}</h4></div>
          </div>
          <p>{esc(rec['resumen'])}</p>
          <p>{esc(rec['detalle_emisiones'])}</p>
          {nota}
          <div class="neo-columnas">{causas}{acciones}</div>
        </div>""")


def estilo_figura(fig: go.Figure, titulo: str, alto: int) -> None:
    """Gráfica con fondo transparente, tipografía Poppins y rejilla tenue."""
    fig.update_layout(
        title=dict(text=titulo, font=dict(family="Poppins, sans-serif", size=15, color="#eef1f6")),
        height=alto, margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, sans-serif", color=GRIS, size=12),
        xaxis=dict(gridcolor="#2a2e39", zeroline=False, linecolor="#2a2e39",
                   title=dict(text="Posición en la secuencia")),
        yaxis=dict(gridcolor="#2a2e39", zeroline=False, linecolor="#2a2e39"),
        hoverlabel=dict(bgcolor=FONDO, font=dict(family="Poppins, sans-serif", color=TEXTO)),
    )


# ---------------------------------------------------------------------------
# Página
# ---------------------------------------------------------------------------
aplicar_estilos()
st.title("Monitor de salud del motor")
st.caption("Prototipo de detección de anomalías en señales automotrices – UTS")
st.warning(f"**Aviso:** {AVISO}", icon=":material/info:")

try:
    paquete = obtener_modelo()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

umbrales = cargar_umbrales()
lim = umbrales["limites_emisiones"]

pestana_monitoreo, pestana_formulario = st.tabs(["Monitoreo simulado", "Ingresar valores"])

# --- Pestaña 1: histórico simulado -----------------------------------------
with pestana_monitoreo:
    st.info(
        "**Nota:** este \"histórico\" es una **secuencia de registros del conjunto de prueba** "
        "que simula el monitoreo de un vehículo. El dataset EngineFaultDB **no es una serie de "
        "tiempo**: son ensayos de laboratorio, por eso la posición en la secuencia no representa "
        "horas ni días reales.",
        icon=":material/science:",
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
    with c1:
        tarjeta_metrica(ICONO_CO, "CO (%)", f"{actual['CO']:.2f}", f"Límite: {lim['co_porcentaje']} %")
    with c2:
        tarjeta_metrica(ICONO_HC, "HC (ppm)", f"{actual['HC']:.0f}", f"Límite: {lim['hc_ppm']} ppm")
    with c3:
        tarjeta_metrica(ICONO_LAMBDA, "Lambda", f"{actual['Lambda']:.3f}",
                        "Referencia: 1 (mezcla ideal)")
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
        # Traza ancha y semitransparente debajo de la línea: da el efecto de brillo (glow)
        fig.add_trace(go.Scatter(x=eje_x, y=tramo[variable], mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(0,212,255,0.18)", width=9)))
        fig.add_trace(go.Scatter(x=eje_x, y=tramo[variable], mode="lines", name=ETIQUETAS[variable],
                                 line=dict(color=NEON, width=2)))
        if variable == "CO":
            fig.add_hline(y=lim["co_porcentaje"], line_dash="dash", line_color="#f87171",
                          annotation_text=f"Límite {lim['co_porcentaje']} %", annotation_position="top left",
                          annotation_font_color="#f87171")
        if variable == "HC":
            fig.add_hline(y=lim["hc_ppm"], line_dash="dash", line_color="#f87171",
                          annotation_text=f"Límite {lim['hc_ppm']} ppm", annotation_position="top left",
                          annotation_font_color="#f87171")
        if variable == "Lambda":
            fig.add_hline(y=1.0, line_dash="dot", line_color=GRIS)
            # Lambda oscila alrededor de 1: la etiqueta va fuera del área de datos (arriba a la
            # derecha, a la altura del título) para que nunca se superponga con la línea
            fig.add_annotation(xref="paper", yref="paper", x=1, y=1.0, xanchor="right",
                               yanchor="bottom", xshift=-14, yshift=8, text="┈ Lambda = 1 (ideal)",
                               showarrow=False, font=dict(color=GRIS, size=12))
        estilo_figura(fig, ETIQUETAS[variable], 260)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Estado a lo largo de la secuencia: color + forma del marcador
    fig = go.Figure()
    for estado, estilo in ESTILOS.items():
        mascara = estados_tramo == estado
        fig.add_trace(go.Scatter(
            x=[x for x, m in zip(eje_x, mascara) if m], y=[estado] * int(mascara.sum()),
            mode="markers", name=estado,
            marker=dict(color=estilo["color"], symbol=SIMBOLOS[estado], size=9)))
    estilo_figura(fig, "Estado predicho en la secuencia", 230)
    fig.update_layout(yaxis=dict(categoryorder="array", categoryarray=["Óptimo", "Alerta", "Crítico"]),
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
        enviado = st.form_submit_button("Analizar", use_container_width=True)

    if enviado:
        resultado = predecir(valores, paquete, umbrales)
        tarjeta_estado(resultado)
        mostrar_recomendacion(resultado, umbrales)

st.divider()
st.caption(f"Modelo: {paquete['nombre']} · Límites de emisiones: Resolución 762 de 2022 "
           f"(CO {lim['co_porcentaje']} %, HC {lim['hc_ppm']} ppm) · {AVISO}")
