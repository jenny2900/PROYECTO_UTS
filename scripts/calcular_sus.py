"""Calcula el puntaje SUS a partir de un CSV con las respuestas de la encuesta.

Uso (desde la raíz del proyecto):
    python scripts/calcular_sus.py docs/respuestas_SUS.csv

El CSV debe tener una fila por participante y las columnas p1 … p10
(valores de 1 a 5). Use docs/respuestas_SUS_plantilla.csv como plantilla.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.sus import META_SUS, resumen_sus  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    df = pd.read_csv(sys.argv[1])
    if df.empty:
        print("El archivo no tiene respuestas todavía.")
        sys.exit(1)
    r = resumen_sus(df)
    print(f"Participantes: {r['participantes']}")
    for i, p in enumerate(r["puntajes"], start=1):
        print(f"  Participante {i}: {p:.1f}")
    print(f"Promedio: {r['promedio']:.1f}  (desv. {r['desviacion']:.1f}; mín. {r['minimo']:.1f}; máx. {r['maximo']:.1f})")
    print(f"Meta (≥ {META_SUS}): {'CUMPLE' if r['cumple_meta'] else 'NO CUMPLE'}")


if __name__ == "__main__":
    main()
