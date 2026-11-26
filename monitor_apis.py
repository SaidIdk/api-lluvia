"""Comprobación en vivo de las cinco APIs externas, sin usar la caché del tablero."""

import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from math import isfinite
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from preparar_datos import ARCHIVE_URL, LOCATION
from servicios import COORDINATES, ELEVATION_URL, FORECAST_URL, GEOCODING_URL, NASA_URL


def valid_numbers(values, minimum=None):
    if not values or any(
        not isinstance(value, (int, float)) or not isfinite(value) or (minimum is not None and value < minimum)
        for value in values
    ):
        raise ValueError("faltan valores numéricos válidos")


def daily_rain(payload, expected_days):
    daily = payload["daily"]
    days, rain = daily["time"], daily["precipitation_sum"]
    if len(days) != expected_days or len(rain) != expected_days:
        raise ValueError("el número de días no es el solicitado")
    valid_numbers(rain, minimum=0)
    return [{"Fecha": day, "Lluvia (mm)": value} for day, value in zip(days, rain)]


def preview_place(payload):
    place = next(item for item in payload["results"] if item.get("id") == 3939470)
    return [{"Localidad": place["name"], "Región": place.get("admin1"), "Latitud": place["latitude"],
             "Longitud": place["longitude"], "Zona horaria": place.get("timezone")}]


def preview_elevation(payload):
    values = payload["elevation"]
    valid_numbers(values)
    return [{"Altitud (m s. n. m.)": values[0]}]


def preview_nasa(payload):
    rain = payload["properties"]["parameter"]["PRECTOTCORR"]
    if len(rain) != 7:
        raise ValueError("el número de días no es el solicitado")
    valid_numbers(list(rain.values()), minimum=0)
    return [{"Fecha": f"{day[:4]}-{day[4:6]}-{day[6:]}", "Lluvia (mm)": value} for day, value in rain.items()]


CHECKS = (
    {"nombre": "Pronóstico", "proveedor": "Open-Meteo", "para": "Calcula la alerta de mañana.",
     "url": FORECAST_URL,
     "parametros": {**LOCATION, "daily": "precipitation_sum", "past_days": 6, "forecast_days": 3},
     "vista": lambda payload: daily_rain(payload, 9)},
    {"nombre": "Histórico ERA5", "proveedor": "Open-Meteo", "para": "Construye la base de lluvia pasada.",
     "url": ARCHIVE_URL,
     "parametros": {**LOCATION, "start_date": "2020-01-01", "end_date": "2020-01-07",
                    "daily": "precipitation_sum", "models": "era5"},
     "vista": lambda payload: daily_rain(payload, 7)},
    {"nombre": "Geocodificación", "proveedor": "Open-Meteo", "para": "Identifica la ciudad y su zona horaria.",
     "url": GEOCODING_URL,
     "parametros": {"name": "Huancavelica", "countryCode": "PE", "count": 10, "language": "es"},
     "vista": preview_place},
    {"nombre": "Elevación", "proveedor": "Open-Meteo", "para": "Da la altitud del punto analizado.",
     "url": ELEVATION_URL, "parametros": COORDINATES, "vista": preview_elevation},
    {"nombre": "Precipitación NASA", "proveedor": "NASA POWER", "para": "Segunda fuente para comparar la lluvia.",
     "url": NASA_URL,
     "parametros": {**COORDINATES, "parameters": "PRECTOTCORR", "community": "AG",
                    "start": "20250101", "end": "20250107", "format": "JSON"},
     "vista": preview_nasa},
)


def check_api(check, timeout=15):
    """Hace una consulta real y resume estado, tiempo y datos. Nunca lanza errores de red."""
    request_url = f"{check['url']}?{urlencode(check['parametros'])}"
    result = {key: check[key] for key in ("nombre", "proveedor", "para")}
    result |= {"url": request_url, "ok": False, "codigo": None, "detalle": None, "vista": None}
    started = perf_counter()
    try:
        with urlopen(request_url, timeout=timeout) as response:
            result["codigo"] = response.status
            body = response.read()
        result["ms"] = (perf_counter() - started) * 1000
        result["vista"] = check["vista"](json.loads(body))
        result["ok"] = result["codigo"] == 200
    except HTTPError as error:
        result["codigo"] = error.code
        result["detalle"] = f"El servicio respondió con el error {error.code}: {error.reason}"
    except (URLError, TimeoutError, OSError, HTTPException) as error:
        result["detalle"] = f"No se pudo conectar: {getattr(error, 'reason', error)}"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, StopIteration) as error:
        result["detalle"] = f"Respondió, pero los datos no tienen el formato esperado ({type(error).__name__})."
    result.setdefault("ms", (perf_counter() - started) * 1000)
    return result


def check_all():
    with ThreadPoolExecutor(max_workers=len(CHECKS)) as pool:
        return list(pool.map(check_api, CHECKS))
