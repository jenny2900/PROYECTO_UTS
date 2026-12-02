# Reporte exploratorio automático – EngineFaultDB

_Generado automáticamente con `src/exploracion.py`._

## 1. Dimensiones

- Registros: **55999**
- Columnas: **15**

## 2. Tipos de datos

|  | tipo |
|---|---|
| Fault | int64 |
| MAP | float64 |
| TPS | float64 |
| Force | float64 |
| Power | float64 |
| RPM | float64 |
| Consumption L/H | float64 |
| Consumption L/100KM | float64 |
| Speed | float64 |
| CO | float64 |
| HC | float64 |
| CO2 | float64 |
| O2 | float64 |
| Lambda | float64 |
| AFR | float64 |

## 3. Valores nulos

|  | nulos | porcentaje |
|---|---|---|
| Fault | 0.000 | 0.000 |
| MAP | 0.000 | 0.000 |
| TPS | 0.000 | 0.000 |
| Force | 0.000 | 0.000 |
| Power | 0.000 | 0.000 |
| RPM | 0.000 | 0.000 |
| Consumption L/H | 0.000 | 0.000 |
| Consumption L/100KM | 0.000 | 0.000 |
| Speed | 0.000 | 0.000 |
| CO | 0.000 | 0.000 |
| HC | 0.000 | 0.000 |
| CO2 | 0.000 | 0.000 |
| O2 | 0.000 | 0.000 |
| Lambda | 0.000 | 0.000 |
| AFR | 0.000 | 0.000 |

## 4. Duplicados

Filas exactamente repetidas: **1** (0.00 %).

## 5. Valores atípicos (regla IQR, factor 1,5)

| variable | limite_inferior | limite_superior | outliers | porcentaje |
|---|---|---|---|---|
| MAP | 0.133 | 3.025 | 10533.000 | 18.809 |
| TPS | 0.365 | 1.794 | 9995.000 | 17.849 |
| Force | -194.863 | 529.701 | 11000.000 | 19.643 |
| Power | -4.559 | 10.249 | 11571.000 | 20.663 |
| RPM | 433.441 | 4158.133 | 4001.000 | 7.145 |
| Consumption L/H | -0.264 | 8.390 | 4000.000 | 7.143 |
| Consumption L/100KM | 1.546 | 14.950 | 3000.000 | 5.357 |
| Speed | 9.268 | 89.652 | 4001.000 | 7.145 |
| CO | -2.080 | 5.176 | 6000.000 | 10.714 |
| HC | 91.490 | 270.990 | 5006.000 | 8.939 |
| CO2 | 11.646 | 14.835 | 5980.000 | 10.679 |
| O2 | -0.146 | 1.350 | 0.000 | 0.000 |
| Lambda | 0.831 | 1.115 | 3679.000 | 6.570 |
| AFR | 12.216 | 16.387 | 3722.000 | 6.647 |

## 6. Estadísticas descriptivas

|  | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| MAP | 55999.000 | 1.833 | 0.838 | 0.453 | 1.217 | 1.543 | 1.940 | 4.547 |
| TPS | 55999.000 | 1.395 | 0.907 | 0.382 | 0.901 | 1.013 | 1.258 | 4.048 |
| Force | 55999.000 | 286.692 | 378.775 | 2.580 | 76.849 | 92.500 | 257.990 | 1537.118 |
| Power | 55999.000 | 5.657 | 7.684 | 0.465 | 0.994 | 2.398 | 4.696 | 33.946 |
| RPM | 55999.000 | 2398.054 | 932.009 | 1066.452 | 1830.200 | 2105.588 | 2761.373 | 5013.402 |
| Consumption L/H | 55999.000 | 4.498 | 2.221 | 1.917 | 2.981 | 3.824 | 5.144 | 14.810 |
| Consumption L/100KM | 55999.000 | 8.940 | 3.154 | 5.187 | 6.573 | 8.068 | 9.924 | 20.043 |
| Speed | 55999.000 | 51.689 | 20.140 | 22.757 | 39.412 | 45.393 | 59.508 | 107.539 |
| CO | 55999.000 | 1.932 | 1.989 | 0.421 | 0.641 | 1.129 | 2.455 | 10.132 |
| HC | 55999.000 | 188.446 | 111.047 | 1.787 | 158.803 | 178.265 | 203.678 | 975.657 |
| CO2 | 55999.000 | 13.035 | 1.047 | 8.649 | 12.842 | 13.242 | 13.639 | 15.129 |
| O2 | 55999.000 | 0.586 | 0.224 | 0.203 | 0.415 | 0.533 | 0.789 | 1.151 |
| Lambda | 55999.000 | 0.964 | 0.066 | 0.695 | 0.937 | 0.977 | 1.008 | 1.149 |
| AFR | 55999.000 | 14.169 | 0.970 | 10.210 | 13.780 | 14.365 | 14.823 | 16.893 |

## 7. Balance de clases

| Fault | registros | porcentaje |
|---|---|---|
| 0 | 16000.00 | 28.57 |
| 1 | 10998.00 | 19.64 |
| 2 | 15000.00 | 26.79 |
| 3 | 14001.00 | 25.00 |

## Figuras

- ![eda_histogramas](figures/eda_histogramas.png)
- ![eda_correlaciones](figures/eda_correlaciones.png)
- ![eda_balance_clases](figures/eda_balance_clases.png)
- ![eda_cajas_por_clase](figures/eda_cajas_por_clase.png)
- ![eda_importancia_preliminar](figures/eda_importancia_preliminar.png)
