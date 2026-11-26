"""Pruebas de la API. Ejecutar con: pytest  (o python test_api.py)"""

import sys
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from modelo_reportes import alert_level
from prediccion import load_artifact
from servicios import estimate_tomorrow


TARGET = date(2026, 2, 15)
RAIN = [2.0, 4.5, 0.0, 6.1, 8.3, 3.2, 10.4]
VARIABLES = {"precipitacion_previa_1d_mm": 10.4, "precipitacion_previa_3d_mm": 21.9,
             "precipitacion_dias_4_a_7_mm": 12.6}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def artifact():
    return load_artifact()


def post(client, **body):
    return client.post("/predecir", json={"fecha_objetivo": TARGET.isoformat(), **body})


def test_health(client, artifact):
    response = client.get("/salud")
    assert response.status_code == 200
    assert response.json() == {"estado": "ok", "modelo": artifact["nombre"],
                               "variables": list(artifact["variables"]), "umbrales": artifact["umbrales"]}


def test_prediction_is_coherent(client, artifact):
    response = post(client, lluvias_diarias_previas=RAIN)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["puntaje"] <= 1
    assert body["nivel_alerta"] == (alert_level(body["puntaje"], artifact["umbrales"]) or "sin_alerta")
    assert body["umbrales_aplicados"] == artifact["umbrales"]
    assert body["etiqueta_alerta"] and body["mensaje_operativo"]
    assert list(body["variables_usadas"]) == list(artifact["variables"])
    for name, value in VARIABLES.items():
        assert body["variables_usadas"][name] == pytest.approx(value)


def test_both_input_formats_match(client):
    from_days = post(client, lluvias_diarias_previas=RAIN)
    from_variables = post(client, variables=VARIABLES)
    assert from_variables.status_code == 200
    assert from_variables.json() == from_days.json()


def test_matches_dashboard_calculation(client, artifact):
    today = TARGET - timedelta(days=1)
    weather = pd.DataFrame({"fecha": [TARGET - timedelta(days=offset) for offset in range(7, 0, -1)],
                            "precipitacion_mm": RAIN})
    _, _, expected = estimate_tomorrow(weather, today, artifact)
    assert post(client, lluvias_diarias_previas=RAIN).json()["puntaje"] == pytest.approx(expected, abs=1e-12)


def test_matches_historical_predictions(client, artifact):
    """El puntaje por la API coincide con el del modelo sobre la tabla de prueba 2024–2025."""
    rows = pd.read_csv("predicciones_prueba.csv").iloc[::60]
    expected = artifact["modelo"].predict_proba(rows[list(artifact["variables"])])[:, 1]
    for (_, row), score in zip(rows.iterrows(), expected, strict=True):
        response = client.post("/predecir", json={
            "fecha_objetivo": row["fecha"], "variables": {name: row[name] for name in VARIABLES}})
        assert response.status_code == 200
        assert response.json()["puntaje"] == pytest.approx(score, abs=1e-9)


@pytest.mark.parametrize("day, rain, level", [
    (date(2026, 7, 15), 0.0, "sin_alerta"),
    (date(2026, 2, 15), 3.0, "amarilla"),
    (date(2026, 2, 15), 6.0, "naranja_roja"),
])
def test_three_alert_levels(client, day, rain, level):
    response = client.post("/predecir", json={"fecha_objetivo": day.isoformat(),
                                              "lluvias_diarias_previas": [rain] * 7})
    assert response.status_code == 200
    assert response.json()["nivel_alerta"] == level


@pytest.mark.parametrize("body", [
    {},
    {"lluvias_diarias_previas": RAIN, "variables": VARIABLES},
    {"lluvias_diarias_previas": RAIN[:6]},
    {"lluvias_diarias_previas": [*RAIN, 1.0]},
    {"lluvias_diarias_previas": [-1.0, *RAIN[1:]]},
    {"lluvias_diarias_previas": [1001.0, *RAIN[1:]]},
    {"variables": {**VARIABLES, "precipitacion_previa_1d_mm": 30.0}},
    {"variables": {"precipitacion_previa_1d_mm": 1.0}},
    {"lluvias_diarias_previas": RAIN, "campo_extra": 1},
])
def test_rejects_invalid_input(client, body):
    assert post(client, **body).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_rejects_non_finite_numbers(client, value):
    content = f'{{"fecha_objetivo":"2026-02-15","lluvias_diarias_previas":[{value},0,0,0,0,0,0]}}'
    response = client.post("/predecir", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
