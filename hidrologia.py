"""Predictores hidrológicos diarios calculados antes de la fecha objetivo."""

import math

import pandas as pd

from modelo_reportes import HISTORY_DAYS, RAIN_THREE, RAIN_OLDER, SEASON, seasonal_features


API_DECAY = 0.85
WET_DAY_MM = 2.0
FEATURES = (
    "lag_1", "lag_2", "lag_3", RAIN_THREE, RAIN_OLDER,
    "api_antecedente", "dias_lluvia_consecutivos", "precipitacion_max_previa_5d_mm", "sin_dia", "cos_dia",
)


def hydrological_features(weather):
    """Recibe fechas consecutivas y lluvia diaria, ordenadas de antigua a reciente."""
    dates = pd.DatetimeIndex(weather["fecha"])
    if dates.empty or not dates.equals(pd.date_range(dates[0], periods=len(dates))):
        raise ValueError("Se requiere una serie diaria consecutiva de precipitación, en orden cronológico.")
    rain = weather["precipitacion_mm"].astype(float)
    if not rain.map(lambda value: math.isfinite(value) and value >= 0).all():
        raise ValueError("La serie contiene precipitación inválida o faltante.")

    prior_rain = rain.shift(1)
    api = []
    storage = 0.0
    for amount in rain:
        api.append(storage)
        storage = API_DECAY * storage + amount
    wet = prior_rain.gt(WET_DAY_MM)
    cycle = [seasonal_features(day) for day in dates]
    return pd.DataFrame({
        "lag_1": prior_rain,
        "lag_2": rain.shift(2),
        "lag_3": rain.shift(3),
        RAIN_THREE: prior_rain.rolling(3).sum().round(3),
        RAIN_OLDER: rain.shift(4).rolling(HISTORY_DAYS - 3).sum().round(3),
        "api_antecedente": api,
        "dias_lluvia_consecutivos": wet.groupby((~wet).cumsum()).cumsum(),
        "precipitacion_max_previa_5d_mm": prior_rain.rolling(5).max(),
        "sin_dia": [item[SEASON[0]] for item in cycle],
        "cos_dia": [item[SEASON[1]] for item in cycle],
    }, index=weather.index)
