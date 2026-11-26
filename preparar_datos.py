"""Une el recuento diario de SINPAD con la precipitación histórica de Open-Meteo."""

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
START = date(2020, 1, 1)
END = date(2025, 12, 31)
PREVIOUS_DAYS = 3
DISTRICT = "090101"
LOCATION = {"latitude": -12.785, "longitude": -74.971389, "timezone": "America/Lima"}
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_history(start, end, timeout=30):
    query = urlencode({
        **LOCATION,
        "start_date": start,
        "end_date": end,
        "daily": "precipitation_sum",
        "models": "era5",
    })
    with urlopen(f"{ARCHIVE_URL}?{query}", timeout=timeout) as response:
        return json.load(response)["daily"]


def prepare_data():
    history_start = START - timedelta(days=PREVIOUS_DAYS)
    daily = fetch_history(history_start, END)

    history_dates = [(history_start + timedelta(days=offset)).isoformat()
                     for offset in range((END - history_start).days + 1)]
    rain = daily["precipitation_sum"]
    if daily["time"] != history_dates or len(rain) != len(history_dates) or None in rain:
        raise ValueError("Open-Meteo no devolvió toda la serie diaria solicitada.")

    with (ROOT / "sinpad_huancavelica.csv").open(encoding="utf-8", newline="") as source:
        reports = {row["fecha"]: int(row["reportes_lluvia_intensa"]) for row in csv.DictReader(source)}
    if not reports.keys() <= set(history_dates[PREVIOUS_DAYS:]):
        raise ValueError("La fuente SINPAD contiene fechas fuera del período del estudio.")

    output = ROOT / "base_diaria.csv"
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow([
            "fecha", "cod_distrito", "precipitacion_mm", "precipitacion_previa_3d_mm",
            "reportes_lluvia_intensa", "hubo_reporte",
        ])
        for index in range(PREVIOUS_DAYS, len(history_dates)):
            day = history_dates[index]
            count = reports.get(day, 0)
            previous_rain = sum(rain[index - PREVIOUS_DAYS:index])
            writer.writerow([day, DISTRICT, rain[index], round(previous_rain, 3), count, int(count > 0)])

    print(f"{output.name}: {len(history_dates) - PREVIOUS_DAYS} días, "
          f"{len(reports)} días con reporte y {sum(reports.values())} reportes.")


if __name__ == "__main__":
    prepare_data()
