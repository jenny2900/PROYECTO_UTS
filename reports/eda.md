# Análisis exploratorio de EngineFaultDB (OE1)

**Fuente de las cifras:** ejecución de `notebooks/01_exploracion.ipynb`, que usa las funciones de
`src/exploracion.py`. El reporte generado automáticamente está en
[`eda_automatico.md`](eda_automatico.md). La búsqueda y la selección del dataset están en
[`docs/busqueda_y_seleccion_datasets.md`](../docs/busqueda_y_seleccion_datasets.md).

## 1. Calidad de los datos

| Aspecto | Resultado | Decisión |
|---|---|---|
| Dimensiones | 55.999 registros × 15 columnas (`Fault` + 14 variables) | Coincide con el artículo |
| Conteos por clase | 0 = 16.000, 1 = 10.998, 2 = 15.000, 3 = 14.001 | Coinciden con el artículo |
| Tipos | 14 variables `float64` y la clase `int64` | No hay que convertir tipos |
| Nulos | 0 en todas las columnas | No hace falta imputar (el Pipeline conserva un imputador por seguridad) |
| Duplicados | 1 fila repetida (registros 55.997 y 55.998, clase 3) | Se elimina antes de dividir los datos |
| Valores atípicos (IQR) | 13 de 14 variables tienen atípicos; los mayores porcentajes están en Power (20,7 %), Force (19,6 %), MAP (18,8 %) y TPS (17,8 %). O2 no tiene. | **No se eliminan**: se recortan (ver abajo) |

**¿Por qué no se eliminan los atípicos?** Los atípicos aparecen en bloques de 1.000 registros
(por ejemplo, exactamente 1.000 atípicos de RPM por clase) y corresponden a condiciones de
operación del banco de pruebas (alta carga, alta velocidad) o a la propia falla (CO alto en
mezcla rica). Borrarlos haría perder justamente parte de la información que se quiere detectar.
Por eso en OE2 se **recortan** a los límites IQR calculados solo con el conjunto de entrenamiento.

### Estructura del dataset (hallazgo importante)
- El archivo está **ordenado por clase** y formado por **segmentos de 1.000 registros**
  (56 segmentos). Cada segmento tiene una condición de operación casi constante (RPM y velocidad
  parecidas). **No es una serie de tiempo continua**: es una sucesión de ensayos en banco.
- **Las clases 2 (mezcla pobre) y 3 (bajo voltaje) son casi idénticas.** Los segmentos de
  la clase 3 (registros 42.000–55.998) repiten, uno a uno, las condiciones de los segmentos
  28.000–41.999 de la clase 2. La diferencia máxima entre las medianas de cada par es de
  0,008 a 0,068 desviaciones estándar. Entre dos segmentos distintos de la misma clase es
  de 0,72. No hay filas exactamente iguales, pero, con estos 14 sensores, las dos fallas
  producen prácticamente las mismas lecturas.
  **Consecuencia:** se espera que cualquier modelo confunda las clases 2 y 3. Esto **no se
  corrige manipulando los datos**: se reporta en el análisis de errores (OE3).
- Las clases también difieren en la condición de operación (la mediana de RPM es de unas
  1.870 en las clases 0 y 1, y de unas 2.300–2.500 en las clases 2 y 3). Por lo tanto, parte
  de lo que aprende un modelo puede ser la condición del ensayo y no solo la falla. Es una
  limitación del dataset de laboratorio.

## 2. Balance de clases

| Clase | Tipo de falla | Registros | % |
|---|---|---|---|
| 0 | Normal | 16.000 | 28,57 |
| 1 | Mezcla rica | 10.998 | 19,64 |
| 2 | Mezcla pobre | 15.000 | 26,79 |
| 3 | Bajo voltaje | 14.001 | 25,00 |

El desbalance es moderado: la clase menor (mezcla rica) tiene el 69 % de los registros de la
mayor. Aun así se aplica SMOTE en el entrenamiento (OE2), como pide la propuesta.

## 3. Correlaciones

Pares con |r| ≥ 0,85 (figura `figures/eda_correlaciones.png`):

| Par | r | Interpretación |
|---|---|---|
| Lambda – AFR | 1,000 | AFR = Lambda × 14,7 (la misma información en otra escala) |
| RPM – Speed | 0,997 | En el banco, la velocidad depende directamente de las RPM |
| CO – Lambda / CO – AFR | −0,899 | Mezcla más rica (lambda < 1) ⇒ más CO |
| TPS – Force | 0,891 | Más apertura de mariposa ⇒ más carga |
| MAP – TPS / MAP – Force | 0,884 / 0,880 | Presión del múltiple ligada a la carga |
| CO – CO2 | −0,868 | Combustión incompleta: más CO, menos CO2 |
| CO2 – Lambda / CO2 – AFR | 0,853 | |

Hay variables redundantes (Lambda/AFR, RPM/Speed). Para el prototipo **se conservan las 14
variables**, igual que en el artículo, porque los modelos de árboles toleran la redundancia y
así los resultados se pueden comparar con el artículo.

## 4. Variables más relevantes (importancia preliminar)

Medidas **solo orientativas** (figura `figures/eda_importancia_preliminar.png`):

| Variable | Información mutua | Importancia en RF básico |
|---|---|---|
| CO | 0,663 | 0,124 |
| Force | 0,566 | 0,098 |
| Power | 0,639 | 0,088 |
| Consumo L/100km | 0,366 | 0,086 |
| HC | 0,333 | 0,083 |
| Consumo L/h | 0,447 | 0,082 |
| Speed | 0,405 | 0,078 |
| O2 | 0,400 | 0,073 |
| RPM | 0,398 | 0,071 |
| CO2 | 0,188 | 0,063 |
| TPS | 0,442 | 0,049 |
| MAP | 0,245 | 0,042 |
| AFR | 0,096 | 0,034 |
| Lambda | 0,099 | 0,029 |

- **CO** es la variable más informativa con las dos medidas.
- Le siguen las variables de **carga y consumo** (Force, Power, consumo) y **HC**.
- Lambda y AFR aparecen al final: su información ya está contenida en CO, CO2 y O2.
- Un Random Forest básico (100 árboles, sin ajustar, 70/30 estratificado) obtuvo una
  **exactitud de 0,748** en 4 clases. Es una primera referencia, no el resultado final.

## 5. Tipos de falla que se pueden reconocer

Medianas por clase (notebook, sección 5):

| Variable | Normal | Mezcla rica | Mezcla pobre | Bajo voltaje |
|---|---|---|---|---|
| CO (%) | 2,04 | 1,69 | 0,92 | 0,94 |
| HC (ppm) | 196,9 | 195,9 | 163,4 | 164,6 |
| Lambda | 0,957 | 0,961 | 0,990 | 0,988 |
| RPM | 1.872 | 1.888 | 2.503 | 2.327 |

- **Mezcla rica (1):** tiene los segmentos con los valores más extremos de CO (hasta 10,1 %),
  HC (hasta 976 ppm) y lambda (0,76–0,82). Es la única clase con HC > 400 ppm. Se reconoce bien
  cuando la falla es severa, pero varios segmentos tienen emisiones normales.
- **Mezcla pobre (2) y bajo voltaje (3):** tienen CO y HC más bajos y lambda cercana a 1. Se
  separan de las clases 0 y 1 como grupo, pero **no entre sí** (ver sección 1).
- **Normal (0):** se solapa con la mezcla rica. Varios segmentos "normales" tienen CO alto
  (hasta 5,65 % de mediana; 3.787 registros con CO > 3,0 %).

**Conclusión para OE2–OE3:** el dataset permite reconocer los 4 tipos de falla solo de forma
parcial. La separación más difícil será entre mezcla pobre y bajo voltaje, y la segunda entre
normal y mezcla rica. Esto justifica medir también el sistema en 3 estados de salud, donde
confundir la clase 2 con la 3 no cambia el estado.

## 6. Figuras

| Archivo | Contenido |
|---|---|
| `figures/eda_histogramas.png` | Distribución de las 14 variables |
| `figures/eda_cajas_por_clase.png` | Diagramas de caja de cada variable por clase |
| `figures/eda_correlaciones.png` | Matriz de correlación de Pearson |
| `figures/eda_balance_clases.png` | Registros por clase |
| `figures/eda_importancia_preliminar.png` | Información mutua e importancia en RF básico |
