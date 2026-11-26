"""Variables y cálculo del puntaje compartidos por entrenamiento y pronóstico."""

from math import cos, exp, log1p, pi, sin


HISTORY_DAYS = 7
SEASON = ("seno_anual", "coseno_anual")
SEASON_TWO = (*SEASON, "seno_semestral", "coseno_semestral")
RAIN_ONE = "precipitacion_previa_1d_mm"
RAIN_THREE = "precipitacion_previa_3d_mm"
RAIN_OLDER = "precipitacion_dias_4_a_7_mm"
V1_FEATURES = (RAIN_ONE, RAIN_THREE, RAIN_OLDER, *SEASON)
ALERT_LABELS = {"amarilla": "Amarilla", "naranja_roja": "Naranja/Roja"}


def seasonal_features(day):
    angle = 2 * pi * (day.timetuple().tm_yday - 1) / 365.2425
    return dict(zip(SEASON_TWO, (sin(angle), cos(angle), sin(2 * angle), cos(2 * angle)), strict=True))


def report_features(day, previous_rain):
    if len(previous_rain) != HISTORY_DAYS:
        raise ValueError("Se necesitan siete días de precipitación anteriores a la fecha estimada.")
    recent = previous_rain[-3:]
    return {
        **seasonal_features(day),
        RAIN_ONE: previous_rain[-1],
        RAIN_THREE: round(sum(recent), 3),
        RAIN_OLDER: round(sum(previous_rain[:-3]), 3),
        "maximo_previo_3d_mm": max(recent),
        "dias_previos_con_1mm": sum(value >= 1 for value in recent),
        "log_precipitacion_previa_7d": log1p(round(sum(previous_rain), 3)),
    }


def report_score(features, parameters):
    log_odds = parameters["intercepto"] + sum(
        coefficient * features[name] for name, coefficient in parameters["coeficientes"].items()
    )
    exp_magnitude = exp(-abs(log_odds))
    return (1 if log_odds >= 0 else exp_magnitude) / (1 + exp_magnitude)


def alert_level(score, thresholds):
    if score >= thresholds["naranja_roja"]:
        return "naranja_roja"
    if score >= thresholds["amarilla"]:
        return "amarilla"
    return None
