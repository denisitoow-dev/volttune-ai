"""Generación de curvas de entrega de corriente en rampa de acelerador para VoltTune AI."""

from __future__ import annotations

import math

import pandas as pd

from database import ParametrosControladora


def generar_dataframe_curva_acelerador(
    param_ia: ParametrosControladora,
    param_hist: ParametrosControladora,
    id_hist: str = "Caso Histórico",
) -> pd.DataFrame:
    """Genera un DataFrame con la curva de entrega de corriente de fase (0 a 1000 ms)."""
    tiempos_ms = list(range(0, 1025, 25))

    def _curva_fase(t_ms: int, rampa_ms: int, fase_max_a: int) -> float:
        if t_ms <= 0:
            return 0.0
        if t_ms >= rampa_ms:
            return float(fase_max_a)
        progreso = t_ms / float(max(1, rampa_ms))
        factor_suave = 0.5 * (1.0 - math.cos(math.pi * progreso))
        return round(float(fase_max_a) * factor_suave, 1)

    col_ia = "Recomendación IA (A)"
    col_hist = f"Caso Histórico ({id_hist}) (A)"
    filas = []
    for t in tiempos_ms:
        filas.append(
            {
                "Tiempo (ms)": t,
                col_ia: _curva_fase(t, param_ia.rampa_acelerador_ms, param_ia.corriente_fase_max_a),
                col_hist: _curva_fase(t, param_hist.rampa_acelerador_ms, param_hist.corriente_fase_max_a),
            }
        )
    return pd.DataFrame(filas).set_index("Tiempo (ms)")
