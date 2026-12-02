"""Pruebas del cálculo SUS (src/sus.py)."""
import pandas as pd
import pytest

from src.sus import puntaje_sus, resumen_sus


def test_puntaje_maximo_y_minimo():
    # Mejor caso: 5 en impares y 1 en pares → 100
    assert puntaje_sus([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == 100
    # Peor caso: 1 en impares y 5 en pares → 0
    assert puntaje_sus([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == 0


def test_puntaje_neutral():
    # Todo en 3 → cada ítem aporta 2 → 20 × 2,5 = 50
    assert puntaje_sus([3] * 10) == 50


def test_ejemplo_calculado_a_mano():
    # Impares: (4-1)+(5-1)+(4-1)+(4-1)+(5-1) = 17 ; Pares: (5-2)+(5-1)+(5-2)+(5-1)+(5-2) = 17
    # (17 + 17) × 2,5 = 85
    assert puntaje_sus([4, 2, 5, 1, 4, 2, 4, 1, 5, 2]) == 85


def test_valida_respuestas():
    with pytest.raises(ValueError):
        puntaje_sus([3] * 9)
    with pytest.raises(ValueError):
        puntaje_sus([6] + [3] * 9)


def test_resumen_y_meta():
    df = pd.DataFrame([[4, 2, 5, 1, 4, 2, 4, 1, 5, 2], [3] * 10],
                      columns=[f"p{i}" for i in range(1, 11)])
    r = resumen_sus(df)
    assert r["participantes"] == 2
    assert r["promedio"] == 67.5
    assert r["cumple_meta"] is False
