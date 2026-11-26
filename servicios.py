"""Consultas meteorológicas y geográficas del tablero."""

import json
from datetime import datetime, timedelta
from math import isfinite
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from preparar_datos import LOCATION
from modelo_reportes import HISTORY_DAYS, report_features


FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
COORDINATES = {"latitude": LOCATION["latitude"], "longitude": LOCATION["longitude"]}


def read_json(endpoint, parameters, timeout=12):
    with urlopen(f"{endpoint}?{urlencode(parameters)}", timeout=timeout) as response:
        return json.load(response)


@st.cache_data(ttl=900, show_spinner=False)
def get_forecast(today):
    past_days = HISTORY_DAYS - 1
    daily = read_json(FORECAST_URL, {
        **LOCATION, "daily": "precipitation_sum", "past_days": past_days, "forecast_days": 3,
    })["daily"]
    days = [today + timedelta(days=offset) for offset in range(-past_days, 3)]
    rain = daily["precipitation_sum"]
    if daily["time"] != [day.isoformat() for day in days] or len(rain) != len(days):
        raise ValueError("El pronóstico no cubre el período esperado")
    if any(value is None or not isfinite(value) or value < 0 for value in rain):
        raise ValueError("El pronóstico tiene valores de precipitación inválidos")
    return pd.DataFrame({"fecha": days, "precipitacion_mm": rain})


def today_in_lima():
    return datetime.now(ZoneInfo(LOCATION["timezone"])).date()


def estimate_tomorrow(weather, today, artifact):
    tomorrow = today + timedelta(days=1)
    previous = weather[weather["fecha"].between(tomorrow - timedelta(days=HISTORY_DAYS), today)]
    rainfall = previous["precipitacion_mm"].tolist()
    features = pd.DataFrame([report_features(tomorrow, rainfall)], columns=artifact["variables"])
    score = float(artifact["modelo"].predict_proba(features)[0, 1])
    return tomorrow, sum(rainfall), score


@st.cache_data(ttl=86400, show_spinner=False)
def get_place():
    results = read_json(GEOCODING_URL, {
        "name": "Huancavelica", "countryCode": "PE", "count": 10, "language": "es",
    }).get("results", [])
    place = next((item for item in results if item.get("id") == 3939470), None)
    if place is None:
        raise ValueError("La referencia geográfica de Huancavelica no está disponible")
    return place


@st.cache_data(ttl=86400, show_spinner=False)
def get_elevation():
    values = read_json(ELEVATION_URL, COORDINATES)["elevation"]
    if len(values) != 1 or values[0] is None or not isfinite(values[0]):
        raise ValueError("Altitud incompleta")
    return values[0]


@st.cache_data(ttl=86400, show_spinner=False)
def get_nasa_rainfall():
    payload = read_json(NASA_URL, {
        **COORDINATES, "parameters": "PRECTOTCORR", "community": "AG",
        "start": "20250101", "end": "20251231", "format": "JSON",
    }, timeout=20)
    rainfall = pd.Series(payload["properties"]["parameter"]["PRECTOTCORR"], dtype=float)
    rainfall.index = pd.to_datetime(rainfall.index, format="%Y%m%d")
    rainfall = rainfall.sort_index()
    if not rainfall.index.equals(pd.date_range("2025-01-01", "2025-12-31")) or not rainfall.ge(0).all():
        raise ValueError("NASA POWER no devolvió todos los días válidos de 2025")
    return rainfall
