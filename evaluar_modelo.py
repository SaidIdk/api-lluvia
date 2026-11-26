"""Selecciona un modelo con validación anual y lo compara en 2024–2025."""

import json
from math import ceil
from pathlib import Path
from statistics import mean

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modelo_reportes import HISTORY_DAYS, RAIN_OLDER, RAIN_ONE, RAIN_THREE, SEASON, SEASON_TWO, report_features, seasonal_features


ROOT = Path(__file__).resolve().parent
TARGET = "hubo_reporte"
VALIDATION_YEARS = (2021, 2022, 2023)
TEST_START = 2024
CANDIDATES = {
    "Lluvia previa de 3 días": (RAIN_THREE,),
    "Estacionalidad anual": SEASON,
    "Estacionalidad anual y semestral": SEASON_TWO,
    "Lluvia de 3 días y estacionalidad anual": (RAIN_THREE, *SEASON),
    "Lluvia de 3 días y dos ciclos estacionales": (RAIN_THREE, *SEASON_TWO),
    "Lluvia de 1 y 3 días y estacionalidad anual": (RAIN_ONE, RAIN_THREE, *SEASON),
    "Lluvia de 3 y 7 días y estacionalidad anual": (RAIN_THREE, RAIN_OLDER, *SEASON),
    "Lluvia de 1, 3 y 7 días y estacionalidad anual": (RAIN_ONE, RAIN_THREE, RAIN_OLDER, *SEASON),
    "Lluvia de 1, 3 y 7 días y dos ciclos estacionales": (RAIN_ONE, RAIN_THREE, RAIN_OLDER, *SEASON_TWO),
    "Lluvia de 3 días, intensidad, días húmedos y estacionalidad anual": (
        RAIN_THREE, "maximo_previo_3d_mm", "dias_previos_con_1mm", *SEASON,
    ),
    "Lluvia de 3 días, logaritmo de 7 días y estacionalidad anual": (
        RAIN_THREE, "log_precipitacion_previa_7d", *SEASON,
    ),
}


def logistic(regularization=1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=regularization))


def select_model(training):
    comparisons = []
    years = training["fecha"].dt.year
    for name, features in CANDIDATES.items():
        columns = list(features)
        for regularization in (0.1, 1):
            scores = {}
            for year in VALIDATION_YEARS:
                earlier = training[years.lt(year)]
                later = training[years.eq(year)]
                model = logistic(regularization).fit(earlier[columns], earlier[TARGET])
                scores[year] = float(average_precision_score(later[TARGET], model.predict_proba(later[columns])[:, 1]))
            comparisons.append({
                "nombre": name, "variables": columns, "C": regularization,
                "ap_por_anio": scores, "ap_media": mean(scores.values()),
            })
    return sorted(comparisons, key=lambda item: item["ap_media"], reverse=True)


def period(rows):
    return {
        "inicio": rows["fecha"].iloc[0].date().isoformat(), "fin": rows["fecha"].iloc[-1].date().isoformat(),
        "dias": len(rows), "dias_con_reporte": int(rows[TARGET].sum()),
    }


def compare_scores(rows):
    return {kind: float(average_precision_score(rows[TARGET], rows[f"puntaje_{kind}"]))
            for kind in ("modelo", "original", "estacional", "referencia")}


def load_daily_data():
    daily = pd.read_csv(ROOT / "base_diaria.csv", parse_dates=["fecha"]).sort_values("fecha", ignore_index=True)
    if not pd.DatetimeIndex(daily["fecha"]).equals(pd.date_range(daily["fecha"].iloc[0], daily["fecha"].iloc[-1])):
        raise ValueError("La base debe tener una fila por fecha consecutiva.")
    return daily


def load_model_data():
    daily = load_daily_data()
    rainfall = daily["precipitacion_mm"].tolist()
    features = pd.DataFrame([
        report_features(day, rainfall[i - HISTORY_DAYS:i])
        for i, day in enumerate(daily["fecha"]) if i >= HISTORY_DAYS
    ])
    days = pd.concat([daily.iloc[HISTORY_DAYS:][["fecha", TARGET]].reset_index(drop=True), features], axis=1)
    return daily, days


def evaluate():
    daily, days = load_model_data()
    training = days[days["fecha"].dt.year.lt(TEST_START)]
    testing = days[days["fecha"].dt.year.ge(TEST_START)].copy()
    original_training = daily[daily["fecha"].dt.year.lt(TEST_START)]
    comparisons = select_model(training)
    winner = comparisons[0]
    columns = winner["variables"]

    model = logistic(winner["C"]).fit(training[columns], training[TARGET])
    original = LogisticRegression().fit(original_training[[RAIN_THREE]], original_training[TARGET])
    seasonal_training = pd.DataFrame([seasonal_features(day) for day in original_training["fecha"]])
    seasonal = logistic().fit(seasonal_training[list(SEASON)], original_training[TARGET])
    reference = float(original_training[TARGET].mean())
    testing["puntaje_modelo"] = model.predict_proba(testing[columns])[:, 1]
    testing["puntaje_original"] = original.predict_proba(testing[[RAIN_THREE]])[:, 1]
    testing["puntaje_estacional"] = seasonal.predict_proba(testing[list(SEASON)])[:, 1]
    testing["puntaje_referencia"] = reference
    scores = compare_scores(testing)

    scaler, regression = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    weights = regression.coef_[0] / scaler.scale_
    priority = testing.nlargest(ceil(len(testing) * 0.1), "puntaje_modelo")
    hits = int(priority[TARGET].sum())
    result = {
        "modelo": "Regresión logística",
        "variante": winner["nombre"],
        "objetivo": TARGET,
        "entrenamiento": period(training),
        "prueba": period(testing),
        **{f"ap_{kind}": value for kind, value in scores.items()},
        "ap_por_anio": {int(year): compare_scores(block) for year, block in testing.groupby(testing["fecha"].dt.year)},
        "prioridad_10_pct": {"dias_priorizados": len(priority), "dias_con_reporte": hits,
                             "precision": hits / len(priority), "recobrado": hits / int(testing[TARGET].sum())},
        "validacion_anual": comparisons,
        "probabilidad_constante_referencia": reference,
        "parametros": {
            "intercepto": float(regression.intercept_[0] - weights @ scaler.mean_),
            "coeficientes": dict(zip(columns, weights.tolist(), strict=True)),
        },
    }
    (ROOT / "metricas_modelo.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    testing[["fecha", TARGET, *dict.fromkeys((RAIN_THREE, *columns)),
             "puntaje_modelo", "puntaje_original", "puntaje_estacional", "puntaje_referencia"]].to_csv(
        ROOT / "predicciones_prueba.csv", index=False, lineterminator="\n"
    )
    print(f"Variante: {winner['nombre']}. AP media de validación: {winner['ap_media']:.3f}.")
    print("AP de prueba:", {kind: round(value, 3) for kind, value in scores.items()})
    print(f"Prioridad del 10 %: {hits} de {len(priority)} días priorizados tuvieron reporte.")


if __name__ == "__main__":
    evaluate()
