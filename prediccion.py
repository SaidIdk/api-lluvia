"""Lógica de predicción compartida por la API, el simulador y el respaldo local.

No depende de Streamlit ni de FastAPI: así la API y el tablero calculan exactamente lo mismo.
"""

from datetime import date
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from modelo_reportes import (
    HISTORY_DAYS, RAIN_OLDER, RAIN_ONE, RAIN_THREE, V1_FEATURES, alert_level, report_features,
    seasonal_features,
)


MODEL_PATH = Path(__file__).resolve().parent / "modelo_ganador.joblib"
NO_ALERT = "sin_alerta"
LABELS = {NO_ALERT: "Sin alerta", "amarilla": "Alerta amarilla", "naranja_roja": "Alerta naranja/roja"}
MESSAGES = {
    NO_ALERT: ("El puntaje está por debajo del corte amarillo. Mantener la vigilancia habitual. "
               "No significa riesgo cero."),
    "amarilla": ("Vigilancia preventiva: seguir los avisos oficiales, revisar drenajes y puntos críticos, "
                 "y confirmar que los contactos de respuesta estén disponibles."),
    "naranja_roja": ("Prioridad alta: verificar los avisos oficiales, coordinar con Defensa Civil y preparar "
                     "al personal para atender posibles emergencias por lluvia."),
}
DISCLAIMER = "Estimación experimental. No reemplaza los avisos oficiales de SENAMHI ni de INDECI."

# 1000 mm en un día está muy por encima de cualquier valor de la serie local: filtra errores de digitación.
Millimeters = Annotated[float, Field(ge=0, le=1000, allow_inf_nan=False)]


class RainVariables(BaseModel):
    """Las tres variables de lluvia del modelo. Las de época del año se calculan con la fecha."""

    model_config = ConfigDict(extra="forbid")

    precipitacion_previa_1d_mm: Millimeters = Field(description="Lluvia del día anterior a la fecha objetivo.")
    precipitacion_previa_3d_mm: float = Field(
        ge=0, le=3000, allow_inf_nan=False,
        description="Lluvia sumada de los días 1 a 3 anteriores (incluye el día anterior).")
    precipitacion_dias_4_a_7_mm: float = Field(
        ge=0, le=4000, allow_inf_nan=False, description="Lluvia sumada de los días 4 a 7 anteriores.")

    @model_validator(mode="after")
    def check_sums(self):
        if self.precipitacion_previa_1d_mm > self.precipitacion_previa_3d_mm + 0.001:
            raise ValueError("La lluvia de 1 día no puede superar el acumulado de 3 días, que la incluye.")
        return self


class PredictionRequest(BaseModel):
    """Fecha objetivo más una de las dos formas de enviar la lluvia."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "fecha_objetivo": "2026-02-15",
        "lluvias_diarias_previas": [2.0, 4.5, 0.0, 6.1, 8.3, 3.2, 10.4],
    }]})

    fecha_objetivo: date = Field(description="Día que se quiere evaluar (AAAA-MM-DD).")
    lluvias_diarias_previas: list[Millimeters] | None = Field(
        default=None, min_length=HISTORY_DAYS, max_length=HISTORY_DAYS,
        description="Siete valores en mm, del más antiguo (7 días antes) al más reciente (1 día antes).")
    variables: RainVariables | None = Field(
        default=None, description="Alternativa: las tres variables de lluvia ya calculadas.")

    @model_validator(mode="after")
    def check_one_source(self):
        if (self.lluvias_diarias_previas is None) == (self.variables is None):
            raise ValueError("Envía 'lluvias_diarias_previas' o 'variables' (solo una de las dos).")
        return self


class Thresholds(BaseModel):
    amarilla: float
    naranja_roja: float


class PredictionResponse(BaseModel):
    puntaje: float = Field(description="Puntaje del modelo entre 0 y 1. No es una probabilidad calibrada.")
    nivel_alerta: str = Field(description="sin_alerta, amarilla o naranja_roja.")
    etiqueta_alerta: str
    umbrales_aplicados: Thresholds
    mensaje_operativo: str
    fecha_objetivo: date
    modelo: str
    variables_usadas: dict[str, float]
    aviso: str


def load_artifact(path=MODEL_PATH):
    """Carga el modelo y comprueba que sea compatible con las variables que sabemos calcular."""
    artifact = joblib.load(path)
    missing = {"nombre", "modelo", "variables", "umbrales", "metricas_umbrales"} - set(artifact)
    if missing:
        raise ValueError(f"Al modelo le faltan claves: {', '.join(sorted(missing))}")
    unknown = set(artifact["variables"]) - set(V1_FEATURES)
    if unknown:
        raise ValueError(f"El modelo pide variables que la API no calcula: {', '.join(sorted(unknown))}")
    thresholds = artifact["umbrales"]
    if not 0 <= thresholds["amarilla"] < thresholds["naranja_roja"] <= 1:
        raise ValueError("Los umbrales del modelo no están ordenados entre 0 y 1.")
    return artifact


def feature_row(request):
    if request.lluvias_diarias_previas is not None:
        return report_features(request.fecha_objetivo, request.lluvias_diarias_previas)
    values = request.variables
    return {
        **seasonal_features(request.fecha_objetivo),
        RAIN_ONE: values.precipitacion_previa_1d_mm,
        RAIN_THREE: round(values.precipitacion_previa_3d_mm, 3),
        RAIN_OLDER: round(values.precipitacion_dias_4_a_7_mm, 3),
    }


def score_rows(rows, artifact):
    """Puntajes de varias filas de variables, en el orden de columnas que espera el modelo."""
    frame = pd.DataFrame(rows, columns=list(artifact["variables"]))
    return artifact["modelo"].predict_proba(frame)[:, 1]


def predict(request, artifact):
    features = feature_row(request)
    score = float(score_rows([features], artifact)[0])
    level = alert_level(score, artifact["umbrales"]) or NO_ALERT
    return PredictionResponse(
        puntaje=score, nivel_alerta=level, etiqueta_alerta=LABELS[level],
        umbrales_aplicados=Thresholds(**artifact["umbrales"]), mensaje_operativo=MESSAGES[level],
        fecha_objetivo=request.fecha_objetivo, modelo=artifact["nombre"],
        variables_usadas={name: float(features[name]) for name in artifact["variables"]},
        aviso=DISCLAIMER,
    )
