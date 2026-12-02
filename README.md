# Detección de anomalías en señales automotrices (prototipo – UTS)

Trabajo de grado de la **Tecnología en Desarrollo de Sistemas Informáticos** (Unidades
Tecnológicas de Santander):
**"Desarrollo de un sistema de análisis y detección de anomalías en señales automotrices mediante
técnicas de aprendizaje automático"**. Fase: **prototipo inicial**.

El sistema lee 14 variables de sensores de un motor de gasolina (dataset **EngineFaultDB**,
Vergara et al., 2023), predice el **tipo de falla** (normal, mezcla rica, mezcla pobre o bajo
voltaje) y, con los límites de emisiones de la Resolución 762 de 2022, clasifica el **estado de
salud** del motor en **Óptimo, Alerta o Crítico**. Los resultados se muestran en un dashboard web.

> Las alertas son información de apoyo y no reemplazan una revisión técnica especializada.

## Documentos del proyecto

| Documento | Contenido |
|---|---|
| [docs/busqueda_y_seleccion_datasets.md](docs/busqueda_y_seleccion_datasets.md) | Búsqueda y comparación de datasets (OE1) |
| [docs/explicacion_del_proyecto.md](docs/explicacion_del_proyecto.md) | Explicación del proyecto para principiantes |
| [reports/eda.md](reports/eda.md) | Análisis exploratorio (OE1) |
| [reports/preprocesamiento.md](reports/preprocesamiento.md) | Etiquetado y preprocesamiento (OE2) |
| [reports/comparacion_modelos.csv](reports/comparacion_modelos.csv) | Comparación de los 4 modelos (OE3) |
| [reports/informe_validacion.md](reports/informe_validacion.md) | Métricas, análisis de errores y usabilidad |
| [reports/resumen_resultados.md](reports/resumen_resultados.md) | Cifras clave y lista de figuras |
| [docs/encuesta_SUS.md](docs/encuesta_SUS.md) | Encuesta de usabilidad SUS |

## Instalación paso a paso (Windows + Visual Studio Code)

### 1. Programas necesarios

1. **Python 3.11** desde <https://www.python.org/downloads/windows/>.
   En el instalador, marque la casilla **"Add python.exe to PATH"**.
2. **Visual Studio Code** desde <https://code.visualstudio.com/>.
3. En VS Code, abra la vista de extensiones (`Ctrl+Shift+X`) e instale **Python** y **Jupyter**
   (ambas de Microsoft).
4. **Git** desde <https://git-scm.com/download/win> (para clonar el repositorio).

### 2. Descargar el proyecto

Abra VS Code, luego **Terminal → New Terminal** (se abre PowerShell) y ejecute:

```bash
git clone https://github.com/jenny2900/PROYECTO_UTS.git
```

```bash
cd PROYECTO_UTS
```

Después use **File → Open Folder** y abra la carpeta `PROYECTO_UTS`.

### 3. Crear el entorno virtual e instalar las librerías

En la terminal de VS Code (dentro de la carpeta del proyecto):

```bash
py -3.11 -m venv .venv
```

```bash
.venv\Scripts\Activate.ps1
```

Si PowerShell no deja activar el entorno por la política de ejecución, ejecute una sola vez
el comando siguiente y vuelva a activar:

```bash
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Con el entorno activo (verá `(.venv)` al inicio de la línea):

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### 4. Seleccionar el intérprete en VS Code

Presione `Ctrl+Shift+P`, escriba **Python: Select Interpreter** y elija el que dice `.venv`.
Así VS Code y los notebooks usarán las librerías instaladas.

## Ejecución (en este orden)

Todos los comandos se ejecutan **desde la carpeta raíz del proyecto** con el entorno activo.

| Paso | Comando | Qué hace | Tiempo aprox.* |
|---|---|---|---|
| 1 | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracion.ipynb` | Exploración (OE1); también se puede abrir y ejecutar en VS Code | 1 min |
| 2 | `python scripts/preparar_datos.py` | Etiquetado en 3 estados y preprocesamiento (OE2) | 1 min |
| 3 | `python scripts/entrenar.py` | Entrena y compara los 4 modelos; guarda el mejor (OE3) | 9 min |
| 4 | `streamlit run app/dashboard.py` | Abre el dashboard en el navegador (OE4) | — |
| 5 | `pytest` | Ejecuta las pruebas automáticas | < 1 min |

\* Medido en un equipo de 4 núcleos; varía según el computador.

El repositorio ya incluye los resultados de los pasos 1 a 3 (`data/processed/`, `reports/` y
`models/mejor_modelo.joblib`), así que se puede abrir el dashboard directamente después de instalar.

Para detener el dashboard, presione `Ctrl+C` en la terminal.

### Vista del dashboard

El dashboard usa un estilo oscuro de relieve suave ("dark neumorphism"). El estado del motor se
indica con **color, ícono y texto**: verde (Óptimo), ámbar (Alerta) y rojo (Crítico). El azul
neón es solo decorativo y nunca indica un estado.

**Tarjeta de estado en los 3 casos** (registros 1, 46 y 227 de la secuencia simulada):

<img src="reports/figures/oe4_dashboard_estados.png" alt="Tarjeta de estado del motor en Óptimo, Alerta y Crítico" width="600">

**Escritorio – monitoreo simulado:**

<img src="reports/figures/oe4_dashboard_escritorio.png" alt="Dashboard en escritorio: aviso, estado, métricas, recomendación y gráficas" width="700">

**Celular – formulario y recomendación:**

<img src="reports/figures/oe4_dashboard_movil_formulario.png" alt="Dashboard en celular: formulario de sensores, estado y recomendación" width="300">

### Calcular el puntaje SUS

1. Copie `docs/respuestas_SUS_plantilla.csv` como `docs/respuestas_SUS.csv` y llene una fila por
   participante (columnas `p1` a `p10`, valores de 1 a 5).
2. Ejecute:

```bash
python scripts/calcular_sus.py docs/respuestas_SUS.csv
```

## Estructura de carpetas

```
PROYECTO_UTS/
├── app/dashboard.py          # Dashboard Streamlit (OE4)
├── config/umbrales.yaml      # Límites de CO y HC con sus fuentes
├── data/raw/                 # Dataset original (EngineFaultDB_Final.csv)
├── data/processed/           # Dataset etiquetado y división entrenamiento/prueba
├── docs/                     # Búsqueda de datasets, encuesta SUS, explicación del proyecto
├── models/                   # Modelo entrenado (mejor_modelo.joblib)
├── notebooks/                # 01_exploracion.ipynb (único notebook)
├── reports/                  # Informes en Markdown, CSV de comparación y figuras
├── scripts/                  # preparar_datos.py, entrenar.py, calcular_sus.py
├── src/                      # Código fuente (módulos .py comentados en español)
└── tests/                    # Pruebas con pytest
```

La función de cada archivo de `src/` se explica en
[docs/explicacion_del_proyecto.md](docs/explicacion_del_proyecto.md).

## Dataset

Vergara, M., Ramos, L., Rivera-Campoverde, N. D., y Rivas-Echeverría, F. (2023). EngineFaultDB:
A novel dataset for automotive engine fault classification and baseline results. *IEEE Access, 11*,
126155–126171. https://doi.org/10.1109/ACCESS.2023.3331316 (licencia GPL-3.0).
