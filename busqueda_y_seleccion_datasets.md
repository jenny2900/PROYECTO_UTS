# Búsqueda y selección de datasets (Objetivo Específico 1)

**Proyecto:** Desarrollo de un sistema de análisis y detección de anomalías en señales automotrices mediante técnicas de aprendizaje automático
**Autores:** Jenny Maritza Rincón Rincón, Gian Carlo Pulido Gutiérrez
**Fecha de la búsqueda:** 1 de diciembre de 2026

---

## 1. Protocolo de búsqueda

### 1.1 Repositorios consultados

| # | Repositorio | URL | Tipo |
|---|---|---|---|
| 1 | UCI Machine Learning Repository | archive.ics.uci.edu | Académico |
| 2 | Mendeley Data | data.mendeley.com | Académico (Elsevier) |
| 3 | Zenodo | zenodo.org | Académico (CERN / OpenAIRE) |
| 4 | IEEE DataPort | ieee-dataport.org | Académico (IEEE) |
| 5 | Kaggle | kaggle.com | Comunitario |
| 6 | Hugging Face Datasets | huggingface.co/datasets | Comunitario |
| 7 | Google Dataset Search | datasetsearch.research.google.com | Metabuscador |
| 8 | IEEE Xplore, ScienceDirect, arXiv | — | Artículos que respaldan cada dataset |

### 1.2 Términos de búsqueda (en inglés)

- `engine fault dataset`
- `spark ignition engine fault`
- `OBD-II dataset`
- `engine condition monitoring`
- `vehicle predictive maintenance dataset`
- `misfire` / `air-fuel ratio fault`
- `"internal combustion engine" fault`

### 1.3 Criterios eliminatorios

Un dataset pasa a la matriz de comparación solo si cumple **los cuatro** criterios:

| Código | Criterio |
|---|---|
| E1 | Contiene variables de sensores de un **motor de combustión interna de vehículo** (no audio, imagen ni otros sistemas) |
| E2 | Incluye **etiquetas** de estado o de falla del motor |
| E3 | Sus datos son **reales o experimentales**, con origen documentado (no sintéticos ni simulados) |
| E4 | El acceso es **gratuito** |

### 1.4 Criterios de comparación (matriz ponderada)

| Criterio | Peso | Qué evalúa |
|---|---|---|
| C1. Relevancia | 20 % | Qué tanto corresponde a un motor de combustión de un vehículo liviano |
| C2. Calidad de las etiquetas | 20 % | Número de clases, tipos de falla y cómo se asignaron |
| C3. Confiabilidad | 20 % | Si tiene artículo revisado por pares, DOI e institución responsable |
| C4. Interpretabilidad | 15 % | Si las variables tienen nombre y unidad física (RPM, presión, temperatura, etc.) |
| C5. Factibilidad | 15 % | Si está en formato tabular y tiene un tamaño adecuado para el prototipo |
| C6. Licencia | 10 % | Si la licencia está declarada y permite uso académico |

Escala: 1 (muy bajo) a 5 (muy alto). Puntaje final = Σ(calificación × peso) / 5, sobre 100.

---

## 2. Resultados de la búsqueda

### 2.1 Aplicación de criterios eliminatorios

| Dataset | Repositorio | E1 | E2 | E3 | E4 | Resultado | Motivo de exclusión |
|---|---|---|---|---|---|---|---|
| EngineFaultDB (Vergara et al., 2023) | GitHub + IEEE Access | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| EngineAD (Hojjati et al., 2026) | Borealis Data | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| SCANIA Component X (Kharazian et al., 2025) | SND | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| LiU-ICE Benchmark (Jung et al., 2024) | GitLab Linköping University | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| Intermittent Fault Detection in CAN (Hespeler et al., 2024) | Zenodo | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| Automotive Vehicles Engine Health | Kaggle | ✅ | ✅ | ⚠️ | ✅ | **Pasa con reserva** | Origen no documentado |
| Journal bearings vibration (Riaz et al., 2025) | Mendeley Data | ✅ | ✅ | ✅ | ✅ | **Pasa** | — |
| APS Failure at Scania Trucks (Scania CV AB, 2016) | UCI | ❌ | ✅ | ✅ | ✅ | Excluido | Sistema de aire comprimido, no el motor |
| Automotive OBD-II Dataset (Weber, 2019) | KIT RADAR4KIT | ✅ | ❌ | ✅ | ✅ | Excluido | Sin etiquetas de falla |
| OBD-II datasets (Barreto) | Kaggle | ✅ | ❌ | ✅ | ✅ | Excluido | Sin etiquetas de falla |
| carOBD (eron93br) | GitHub | ✅ | ❌ | ✅ | ✅ | Excluido | Sin etiquetas; un solo vehículo |
| Engine Fault Detection Data (ziya07) | Kaggle | ✅ | ✅ | ❌ | ✅ | Excluido | Sintético (lecturas simuladas) |
| Hyundai Cars Maintenance Dataset (Gupta, 2024) | Mendeley Data | ✅ | ✅ | ❌ | ✅ | Excluido | Generado por simulación |
| DEFault (Viana, 2021) | IEEE DataPort / Mendeley | ✅ | ✅ | ❌ | ✅ | Excluido | Simulado con modelo termodinámico (diésel) |
| Datasets acústicos de motor | IEEE DataPort / Kaggle | ❌ | ✅ | ✅ | ✅ | Excluido | Son señales de audio, no variables de sensores |
| Copias de `engine_data.csv` y datasets generados | Hugging Face | — | — | ❌ | ✅ | Excluido | Copias sin fuente o datos generados |

### 2.2 Matriz de comparación ponderada

| Dataset | C1 (20 %) | C2 (20 %) | C3 (20 %) | C4 (15 %) | C5 (15 %) | C6 (10 %) | **Puntaje** |
|---|---|---|---|---|---|---|---|
| **EngineFaultDB** | 5 | 5 | 5 | 5 | 5 | 4 | **98** |
| LiU-ICE | 4 | 4 | 5 | 4 | 2 | 3 | 76 |
| EngineAD | 4 | 4 | 5 | 3 | 2 | 3 | 73 |
| Intermittent Fault CAN (ORNL) | 3 | 3 | 5 | 2 | 3 | 5 | 69 |
| Engine Health (Kaggle) | 4 | 3 | 1 | 5 | 5 | 2 | 66 |
| Journal bearings vibration | 3 | 4 | 5 | 2 | 2 | 3 | 66 |
| SCANIA Component X | 3 | 4 | 5 | 1 | 2 | 4 | 65 |

**Justificación de las calificaciones:**

- **EngineFaultDB:** motor de gasolina C14NE de vehículo liviano; 4 clases (normal, mezcla rica, mezcla pobre y bajo voltaje); artículo revisado por pares en *IEEE Access*; 14 variables con unidades físicas; un solo archivo CSV de 55.999 registros; licencia GPL-3.0.
- **LiU-ICE:** banco de pruebas real con fallas de sensores y fugas, pero son series de tiempo a 20 Hz (complejo para el plazo del prototipo). Licencia no verificada.
- **EngineAD:** datos reales de 25 vehículos comerciales con etiquetas de expertos (normal o falla incipiente), pero son series temporales y el formato procesado usa componentes principales (variables menos interpretables). Licencia no declarada en la página consultada.
- **Intermittent Fault CAN (ORNL):** fallas reales inducidas (bujía y cable de alimentación), pero etiqueta binaria, pocos eventos de falla y señales CAN de identificación anónima.
- **Engine Health (Kaggle):** 6 variables muy interpretables y fácil de usar, pero su origen no está documentado, por lo que su confiabilidad es baja.
- **Journal bearings vibration:** real y publicado en *Data in Brief*, pero solo contiene señales de vibración de cojinetes.
- **SCANIA Component X:** real y publicado en *Scientific Data*, pero el componente y las variables están anonimizados.

> **Nota:** las calificaciones fueron asignadas por los autores a partir de la documentación de cada dataset y pueden revisarse con el director.

---

## 3. Decisión

**Dataset seleccionado: EngineFaultDB** (puntaje 98/100).

**Datasets complementarios:**
- **EngineAD:** referencia de datos reales de flota, para el estado del arte y la discusión de resultados.
- **Intermittent Fault CAN (ORNL):** referencia de fallas reales inducidas en un vehículo, para el estado del arte.

**Limitaciones declaradas:**
- Los datos de EngineFaultDB se tomaron en laboratorio con fallas inducidas, no en vehículos circulando.
- Provienen de un solo modelo de motor (C14NE).
- Por lo tanto, los resultados del modelo no se pueden generalizar a todos los motores sin una validación adicional.

---

## 4. Referencias

Gupta, A. (2024). *Hyundai Cars Maintenance Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/zm45zhp8z5.1

Hespeler, S., Moriano, P., Li, M., & Hollifield, S. (2024). *Multivariate time series intermittent fault detection in Controller Area Network (CAN)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.12807317

Hojjati, H., Roth, C., Woods, R., Sills, K., & Armanfard, N. (2026). *EngineAD: A real-world vehicle engine anomaly detection dataset* (arXiv:2603.25955). arXiv. https://arxiv.org/abs/2603.25955

Jung, D., Frisk, E., & Krysander, M. (2024). *The LiU-ICE benchmark: An industrial fault diagnosis case study* (arXiv:2408.13269). arXiv. https://arxiv.org/abs/2408.13269

Kharazian, Z., Lindgren, T., Magnússon, S., Steinert, O., & Andersson Reyna, O. (2025). SCANIA Component X dataset: A real-world multivariate time series dataset for predictive maintenance. *Scientific Data, 12*. https://doi.org/10.1038/s41597-025-04802-6

Riaz, M. N., Hamza, A., Jabbar, H., Abbas, M., & Tiwana, M. I. (2025). Vibration dataset of main journal bearings in internal combustion engines under diverse climatic and varying operating conditions. *Data in Brief, 58*, 111214. https://doi.org/10.1016/j.dib.2024.111214

Scania CV AB. (2016). *APS Failure at Scania Trucks* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C51S51

Vergara, M., Ramos, L., Rivera-Campoverde, N. D., & Rivas-Echeverría, F. (2023). EngineFaultDB: A novel dataset for automotive engine fault classification and baseline results. *IEEE Access, 11*, 126155–126171. https://doi.org/10.1109/ACCESS.2023.3331316

Viana, D. (2021). *Diesel Engine Faults Features Dataset (DEFault)* [Data set]. IEEE DataPort. https://doi.org/10.21227/3q67-j268

Weber, M. (2019). *Automotive OBD-II dataset* [Data set]. Karlsruhe Institute of Technology. https://doi.org/10.35097/1130

**Datasets sin autor institucional (consultados en Kaggle y GitHub):** Automotive Vehicles Engine Health; OBD-II datasets (C. Barreto); Engine Fault Detection Data (ziya07); carOBD (eron93br).
