# Encuesta de usabilidad SUS (System Usability Scale)

**Proyecto:** Desarrollo de un sistema de análisis y detección de anomalías en señales automotrices
mediante técnicas de aprendizaje automático (UTS).
**Instrumento:** System Usability Scale (Brooke, 1996), 10 ítems, escala de 1 a 5.
**Meta del proyecto:** puntaje SUS promedio **≥ 70**.

---

## 1. Instrucciones para quien aplica la encuesta

1. Explique al participante que se evalúa el **sistema**, no a la persona.
2. Pida al participante que realice las tareas de la sección 2 en el dashboard, sin ayuda
   (solo se resuelven dudas sobre el enunciado de la tarea).
3. Al terminar, entregue el cuestionario de la sección 3. Debe responderse **inmediatamente**
   después de usar el sistema, marcando la primera impresión y sin dejar ítems en blanco.
4. Registre las respuestas en una copia de `docs/respuestas_SUS_plantilla.csv` (una fila por
   participante, columnas `p1` a `p10` con valores de 1 a 5).
5. Calcule el puntaje con:

```bash
python scripts/calcular_sus.py docs/respuestas_SUS.csv
```

## 2. Tareas que realiza el participante

| # | Tarea |
|---|---|
| T1 | Abrir el dashboard e identificar el estado actual del motor (óptimo, alerta o crítico). |
| T2 | En la gráfica del histórico, elegir la variable **CO** y describir qué ocurre. |
| T3 | En el formulario, ingresar los valores de sensores que le entregue el evaluador y obtener la predicción. |
| T4 | Leer la recomendación y explicar con sus palabras qué debería hacer el dueño del vehículo. |
| T5 | Encontrar el aviso que indica que las alertas son información de apoyo. |

## 3. Cuestionario

Marque con una X qué tan de acuerdo está con cada afirmación.
**1 = Totalmente en desacuerdo · 2 = En desacuerdo · 3 = Neutral · 4 = De acuerdo · 5 = Totalmente de acuerdo**

| # | Afirmación | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 1 | Creo que me gustaría usar este sistema con frecuencia. | | | | | |
| 2 | Encontré el sistema innecesariamente complejo. | | | | | |
| 3 | Pensé que el sistema era fácil de usar. | | | | | |
| 4 | Creo que necesitaría el apoyo de una persona con conocimientos técnicos para poder usar este sistema. | | | | | |
| 5 | Encontré que las diferentes funciones del sistema estaban bien integradas. | | | | | |
| 6 | Pensé que había demasiada inconsistencia en este sistema. | | | | | |
| 7 | Imagino que la mayoría de las personas aprendería a usar este sistema muy rápidamente. | | | | | |
| 8 | Encontré el sistema muy difícil de usar. | | | | | |
| 9 | Me sentí muy seguro(a) usando el sistema. | | | | | |
| 10 | Necesité aprender muchas cosas antes de poder empezar a usar este sistema. | | | | | |

Datos del participante (opcionales, sin nombre): edad aproximada, ¿conduce o tiene vehículo? (sí/no),
¿tiene formación en mecánica automotriz? (sí/no).

## 4. Cómo se calcula el puntaje

Lo hace automáticamente `src/sus.py`:

- Ítems **impares** (1, 3, 5, 7, 9; afirmaciones positivas): aporte = respuesta − 1.
- Ítems **pares** (2, 4, 6, 8, 10; afirmaciones negativas): aporte = 5 − respuesta.
- **Puntaje = suma de los 10 aportes × 2,5** (resultado entre 0 y 100).
- El resultado del grupo es el **promedio** de los puntajes individuales.

Ejemplo: respuestas 4, 2, 5, 1, 4, 2, 4, 1, 5, 2 → impares 3+4+3+3+4 = 17; pares 3+4+3+4+3 = 17;
(17 + 17) × 2,5 = **85**.

**Interpretación:** el SUS no es un porcentaje. Como referencia, Bangor, Kortum y Miller (2008)
reportan un promedio cercano a 68 en muchos estudios; por eso la meta de 70 corresponde a una
usabilidad algo superior al promedio.

## 5. Referencias

- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. En P. W. Jordan, B. Thomas,
  B. A. Weerdmeester y I. L. McClelland (Eds.), *Usability Evaluation in Industry* (pp. 189–194).
  Taylor & Francis.
- Bangor, A., Kortum, P. T., y Miller, J. T. (2008). An empirical evaluation of the System Usability
  Scale. *International Journal of Human-Computer Interaction, 24*(6), 574–594.
