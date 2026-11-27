"""Tablero web de lluvia y emergencias: predicción, simulador, historial, desempeño y APIs."""

import json
import os
from datetime import date, timedelta
from html import escape
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

import altair as alt
import httpx
import pandas as pd
import streamlit as st
from pydantic import ValidationError
from sklearn.metrics import precision_recall_curve

from preparar_datos import ARCHIVE_URL, DISTRICT, LOCATION, fetch_history
from modelo_reportes import ALERT_LABELS, HISTORY_DAYS, RAIN_OLDER, RAIN_ONE, alert_level
from monitor_apis import CHECKS, check_all
from prediccion import (
    DISCLAIMER, NO_ALERT, PredictionRequest, RainVariables, load_artifact, predict, score_rows,
    feature_row,
)
from servicios import (
    ELEVATION_URL, FORECAST_URL, GEOCODING_URL, NASA_URL, estimate_tomorrow,
    get_elevation, get_forecast, get_nasa_rainfall, get_place, today_in_lima,
)


ROOT = Path(__file__).resolve().parent
RAIN = "precipitacion_previa_3d_mm"
REPORTS = "reportes_lluvia_intensa"
TEAL = "#00796F"
BLUE = "#2B5E91"
INK = "#192E45"
MUTED = "#52677C"
GOLD = "#A34E11"
GRID = "#E2E9F0"
LEVEL_STYLES = {
    None: ("green", "Sin alerta", "#AADFCB"),
    "amarilla": ("amber", "Alerta amarilla · estar atentos", "#F3CC74"),
    "naranja_roja": ("red", "Alerta naranja/roja · prioridad alta", "#EEA8AB"),
}
MEANINGS = {
    None: ("Las condiciones se parecen poco a las de días con emergencias reportadas.",
           "Seguir con la vigilancia habitual. No significa riesgo cero."),
    "amarilla": ("Las condiciones empiezan a parecerse a las de días con emergencias reportadas.",
                 "Revisar avisos oficiales, drenajes y puntos críticos."),
    "naranja_roja": ("Las condiciones se parecen bastante a las de días con emergencias reportadas.",
                     "Coordinar con Defensa Civil y preparar la capacidad de respuesta."),
}
API_ERRORS = (OSError, HTTPException, KeyError, TypeError, ValueError)
LOCAL_API = os.environ.get("API_URL", "https://api-lluvia-x2s7.onrender.com").rstrip("/")
API_COMMAND = "uvicorn api:app --reload"
VARIABLE_NAMES = (RAIN_ONE, "precipitacion_previa_3d_mm", RAIN_OLDER)


def of_ten(share):
    return f"{share * 10:.1f} de cada 10"


def index_100(score):
    return f"{score * 100:.1f}"


@st.cache_data(ttl=1800, show_spinner=False)
def forecast_for_dashboard(today):
    return get_forecast(today)


@st.cache_data(ttl=86400, show_spinner=False)
def historical_sample():
    payload = fetch_history("2020-01-01", "2020-01-07", timeout=10)
    sample = pd.DataFrame({"Fecha": payload["time"], "Precipitación histórica (mm)": payload["precipitation_sum"]})
    if len(sample) != 7 or sample.isna().any().any():
        raise ValueError("Serie histórica incompleta")
    return sample


def chart_style(chart, height):
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, titleColor=INK, gridColor=GRID, domain=False,
                        tickColor=GRID, labelPadding=7, titlePadding=10)
        .configure_legend(labelColor=MUTED, titleColor=INK, labelLimit=220, symbolSize=95)
    )


def show_sidebar(artifact, daily):
    first, last = daily["fecha"].min(), daily["fecha"].max()
    with st.sidebar:
        st.markdown("### Sobre este tablero")
        st.write("Estima, a partir de la lluvia reciente y la época del año, si mañana se parece a los días en que "
                 "se reportaron emergencias por lluvia intensa.")
        with st.container(border=True, key="sidebar_model"):
            st.caption("MODELO ACTIVO")
            if artifact is None:
                st.write("Modelo pendiente de generar")
            else:
                st.markdown(f"**{artifact['nombre']}**")
                thresholds = artifact["umbrales"]
                st.html(f"""
                    <dl class="threshold-list">
                        <div><dt><span class="threshold-dot amber"></span> Amarilla desde</dt><dd>{index_100(thresholds['amarilla'])} de 100</dd></div>
                        <div><dt><span class="threshold-dot red"></span> Naranja/roja desde</dt><dd>{index_100(thresholds['naranja_roja'])} de 100</dd></div>
                    </dl>
                """)
                with st.expander("Valores exactos"):
                    st.json(thresholds)
        with st.container(border=True, key="sidebar_record"):
            st.caption("DATOS HISTÓRICOS USADOS")
            st.markdown(f"**{first:%d/%m/%Y} – {last:%d/%m/%Y}**",
                     help="Reportes de emergencias SINPAD (INDECI) y lluvia estimada ERA5.")
        if st.button("Actualizar datos en vivo", key="refresh_live", on_click=st.cache_data.clear, width="stretch",
                     help="Borra los datos guardados en memoria y vuelve a consultar los servicios."):
            st.toast("Datos actualizados")
        st.caption(DISCLAIMER)


def show_historical_query():
    with st.expander("Consulta a la API histórica"):
        st.caption("Muestra de siete días, del 1 al 7 de enero de 2020, con el mismo modelo ERA5 que alimenta la base diaria.")
        if st.button("Consultar muestra histórica en vivo", key="fetch_history_sample"):
            try:
                with st.spinner("Consultando el histórico…"):
                    sample = historical_sample()
            except API_ERRORS:
                st.warning("No se pudo consultar la API histórica. La base del tablero sigue disponible.")
            else:
                st.dataframe(sample, hide_index=True, width="stretch")


def show_history(daily):
    first = daily["fecha"].min().date()
    last = daily["fecha"].max().date()
    st.subheader("¿Cuándo hubo emergencias y cuánto había llovido?")
    st.write("Elige un período. Un *día con emergencia* es un día con al menos un reporte por lluvia intensa en el distrito.")
    periods = {
        "Todo (2020–2025)": (first, last),
        "Aprendizaje (2020–2023)": (first, date(2023, 12, 31)),
        "Comprobación (2024–2025)": (date(2024, 1, 1), last),
        "Último año (2025)": (date(2025, 1, 1), last),
    }
    with st.container(border=True, key="history_filter"):
        period = st.radio("Período", list(periods), horizontal=True, key="periodo_historico",
                          help="El modelo aprendió con 2020–2023 y se comprobó con 2024–2025.")
        dates = st.date_input("Rango de fechas", periods[period], min_value=first, max_value=last,
                              format="DD/MM/YYYY", key=f"rango_{list(periods).index(period)}")
    if len(dates) != 2:
        st.info("Selecciona ambas fechas para actualizar el análisis.")
        return

    selected = daily[daily["fecha"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    with_reports = selected[selected["hubo_reporte"].eq(1)]
    without_reports = selected[selected["hubo_reporte"].eq(0)]
    with st.container(key="history_kpis"):
        days, reports, rain = st.columns(3)
        days.metric("Días con emergencia", f"{len(with_reports)} de {len(selected)}", border=True,
                    help="Días con al menos un reporte SINPAD por lluvia intensa.")
        reports.metric("Reportes registrados", int(selected[REPORTS].sum()), border=True,
                       help="Un mismo día puede tener varios reportes.")
        rain.metric("Lluvia promedio por día", f"{selected['precipitacion_mm'].mean():.1f} mm", border=True,
                    help="1 mm equivale a 1 litro de agua por metro cuadrado. Estimación ERA5.")
    if len(with_reports) and len(without_reports):
        wet, dry = with_reports[RAIN].mean(), without_reports[RAIN].mean()
        st.info(f"En los 3 días previos llovió en promedio **{wet:.1f} mm** antes de un día con emergencia y "
                f"**{dry:.1f} mm** antes de un día sin reporte.")

    st.subheader("Lluvia acumulada y emergencias reportadas")
    timeline = alt.Chart(selected).encode(
        x=alt.X("fecha:T", title="Fecha"),
        y=alt.Y(f"{RAIN}:Q", title="Lluvia de los 3 días anteriores (mm)"),
        tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d/%m/%Y"),
                 alt.Tooltip(f"{RAIN}:Q", title="Precipitación previa (mm)", format=".1f"),
                 alt.Tooltip(f"{REPORTS}:Q", title="Reportes")],
    )
    area = timeline.mark_area(color=TEAL, opacity=0.1)
    line = timeline.mark_line(color=TEAL, strokeWidth=1.35, point=len(selected) == 1)
    points = timeline.transform_filter(alt.datum.hubo_reporte == 1).mark_circle(
        color=GOLD, size=65, opacity=0.96, stroke="#FFFFFF", strokeWidth=0.75,
    )
    st.altair_chart(chart_style(area + line + points, 330), width="stretch")
    st.caption("**Línea verde:** lluvia sumada de los 3 días anteriores. **Punto naranja:** día con emergencia reportada. "
               "Acerca el cursor para ver el detalle. Hay emergencias con poca lluvia y lluvias fuertes sin reporte.")


@st.cache_resource
def load_alert_model(path, modified_at):
    return load_artifact(path)


def show_model_choice(artifact):
    st.subheader("¿Por qué se eligió este modelo?")
    results, winner = artifact["comparacion"], artifact["nombre"]
    st.write(f"Se compararon **{len(results)} modelos** pidiéndoles estimar los años 2021, 2022 y 2023 usando solo "
             f"los años anteriores. **{winner}** obtuvo la nota más alta ordenando los días de mayor a menor riesgo.")
    table = pd.DataFrame([
        {"Modelo": name, "Nota": item["validacion"]["ap"] * 100,
         "Elegido": "Elegido" if name == winner else "Otros"} for name, item in results.items()
    ])
    base = alt.Chart(table).encode(
        y=alt.Y("Modelo:N", sort="-x", title=None, axis=alt.Axis(labelLimit=230)),
        x=alt.X("Nota:Q", title="Nota en la selección 2021–2023 (precisión promedio, %)",
                scale=alt.Scale(domain=[0, table["Nota"].max() * 1.18])),
        tooltip=["Modelo:N", alt.Tooltip("Nota:Q", format=".2f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=5).encode(
        color=alt.condition(alt.datum.Elegido == "Elegido", alt.value(TEAL), alt.value("#A9BED1")))
    values = base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text("Nota:Q", format=".2f"))
    st.altair_chart(chart_style(bars + values, 210), width="stretch")
    chosen = results[winner]["prueba"]
    best_name = max(results, key=lambda name: results[name]["prueba"]["ap"])
    scores = sorted((item["validacion"]["ap"] for item in results.values()), reverse=True)
    st.warning(
        f"**La ventaja es muy pequeña** ({(scores[0] - scores[1]) * 100:.2f} puntos sobre el segundo). En la comprobación "
        f"2024–2025, el modelo elegido obtuvo {chosen['ap']:.1%} de precisión promedio y {best_name} obtuvo "
        f"{results[best_name]['prueba']['ap']:.1%}. La elección se mantiene porque se fijó antes de mirar esos años."
    )
    with st.expander("Detalle técnico para el jurado: comparación completa"):
        st.caption("AP: precisión promedio (resume la curva precisión–recobrado). ROC-AUC: capacidad de ordenar un día "
                   "con reporte por encima de uno sin reporte. El ganador se decide por AP de validación; ROC-AUC desempata.")
        comparison = pd.DataFrame([
            {"Modelo": name, "AP en validación": item["validacion"]["ap"],
             "ROC-AUC en validación": item["validacion"]["roc_auc"],
             "AP en prueba": item["prueba"]["ap"], "ROC-AUC en prueba": item["prueba"]["roc_auc"]}
            for name, item in results.items()
        ])
        st.dataframe(comparison, hide_index=True, width="stretch", column_config={
            column: st.column_config.NumberColumn(format="percent") for column in comparison.columns[1:]
        })


def show_alert_evaluation(artifact):
    st.subheader("¿Qué tan bien avisa? · comprobación 2024–2025")
    entries = artifact["metricas_umbrales"]
    first = entries["amarilla"]["prueba"]
    positives = first["tp"] + first["fn"]
    total = positives + first["fp"] + first["tn"]
    st.write(f"En {total} días que el modelo no usó para aprender hubo **{positives} días con emergencia reportada**.")
    with st.container(key="evaluation_cards"):
        for column, (level, entry) in zip(st.columns(len(entries)), entries.items(), strict=True):
            test, validation = entry["prueba"], entry["validacion"]
            style = LEVEL_STYLES[level][0]
            found = round(test["recall"] * 10)
            dots = "".join(f'<span class="case-dot {style if i < found else ""}"></span>' for i in range(10))
            with column.container(border=True, key=f"eval_{level}"):
                st.html(f"""
                    <p class="eval-title"><span class="threshold-dot {style}"></span> Alerta {escape(ALERT_LABELS[level].lower())}</p>
                    <p class="eval-big">{of_ten(test['recall'])}</p>
                    <p class="eval-text">días con emergencia fueron detectados</p>
                    <div class="case-dots" aria-hidden="true">{dots}</div>
                """)
                st.metric("Avisos que coincidieron con un reporte", of_ten(test["precision"]),
                          help=f"Precisión en prueba: {test['precision']:.1%}.")
                st.metric("Avisos sin reporte ese día", f"{test['fp']} de {test['tp'] + test['fp']}",
                          help="Falsas alarmas (falsos positivos) en 2024–2025.")
                st.metric("Días con emergencia sin aviso", f"{test['fn']} de {positives}",
                          help="Días con reporte omitidos (falsos negativos).")
                st.caption(f"En 2021–2023 detectó {of_ten(validation['recall'])}.")
    st.info("**Cómo leerlo:** la alerta amarilla deja pasar menos emergencias, pero avisa muchas más veces en vano. "
            "La naranja/roja avisa menos y omite más. La amarilla incluye también los días naranja/rojo.")
    with st.expander("Detalle técnico para el jurado: umbrales y métricas"):
        active = artifact["comparacion"][artifact["nombre"]]["prueba"]
        with st.container(key="evaluation_kpis"):
            average_precision, roc_auc = st.columns(2)
            average_precision.metric("Precisión promedio (AP)", f"{active['ap']:.1%}", border=True)
            roc_auc.metric("Área bajo la curva ROC", f"{active['roc_auc']:.1%}", border=True)
        rows = []
        for level, entry in entries.items():
            validation, test = entry["validacion"], entry["prueba"]
            rows.append({"Alerta": ALERT_LABELS[level], "Umbral": entry["umbral"],
                         "Recobrado en validación": validation["recall"], "Recobrado en prueba": test["recall"],
                         "Precisión en prueba": test["precision"], "F1 en prueba": test["f1"],
                         "Falsas alarmas": test["fp"], "Días con reporte omitidos": test["fn"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Umbral": st.column_config.NumberColumn(format="%.6f"),
            **{name: st.column_config.NumberColumn(format="percent") for name in (
                "Recobrado en validación", "Recobrado en prueba", "Precisión en prueba", "F1 en prueba",
            )},
        })


def show_evaluation(metrics, predictions, artifact):
    st.subheader("Detectar más emergencias cuesta más avisos en vano")
    st.markdown("Cada línea es una forma de estimar. Hacia la derecha se detectan más emergencias; hacia arriba, "
             "los avisos aciertan más. **Mientras más alta la línea, mejor.**",
             help="Curva precisión–recobrado sobre 2024–2025.")

    labels = {"modelo": "Logística v1", "original": "Logística de 3 días", "estacional": "Solo estacionalidad"}
    series = {label: predictions[f"puntaje_{kind}"] for kind, label in labels.items()}
    colors = [TEAL, BLUE, "#68788C"]
    if artifact is not None and set(artifact["variables"]).issubset(predictions.columns):
        scores = artifact["modelo"].predict_proba(predictions[list(artifact["variables"])])[:, 1]
        series = {artifact["nombre"]: scores, **series}
        colors = [INK, *colors]
    curves = []
    for label, scores in series.items():
        precision, recall, _ = precision_recall_curve(predictions["hubo_reporte"], scores)
        curves.append(pd.DataFrame({"recobrado": recall, "precision": precision, "orden": range(len(recall)), "modelo": label}))
    line = alt.Chart(pd.concat(curves, ignore_index=True)).mark_line(strokeWidth=2).encode(
        x=alt.X("recobrado:Q", title="Emergencias detectadas (recobrado)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("precision:Q", title="Avisos que aciertan (precisión)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("modelo:N", title=None, scale=alt.Scale(domain=list(series), range=colors),
                        legend=alt.Legend(orient="top", columns=2)),
        order="orden:Q",
        tooltip=["modelo:N", alt.Tooltip("recobrado:Q", title="Recobrado", format=".1%"),
                 alt.Tooltip("precision:Q", title="Precisión", format=".1%")],
    )
    rule = alt.Chart(pd.DataFrame({"referencia": [metrics["ap_referencia"]]})).mark_rule(
        color=GOLD, strokeDash=[6, 4]
    ).encode(y="referencia:Q", tooltip=[alt.Tooltip("referencia:Q", title="Referencia", format=".1%")])
    st.altair_chart(chart_style(line + rule, 310), width="stretch")
    st.caption(f"Línea punteada ({metrics['ap_referencia']:.1%}): referencia que da a todos los días el mismo puntaje. "
               f"Comprobación con {metrics['prueba']['dias_con_reporte']} días con reporte de {metrics['prueba']['dias']}.")
    with st.expander("Detalle técnico para el jurado: modelos de comparación (logísticas)"):
        gain = metrics["ap_modelo"] - metrics["ap_original"]
        model, original, seasonal = st.columns(3)
        model.metric("AP de la logística v1", f"{metrics['ap_modelo']:.1%}", delta=f"{gain * 100:+.1f} p. p.", border=True)
        original.metric("AP de la logística de 3 días", f"{metrics['ap_original']:.1%}", border=True)
        seasonal.metric("AP con solo estacionalidad", f"{metrics['ap_estacional']:.1%}", border=True)
        priority = metrics["prioridad_10_pct"]
        st.write(f"Con la **logística v1**, al revisar el 10 % de días con mayor puntaje hubo reporte en "
                 f"**{priority['dias_con_reporte']} de {priority['dias_priorizados']} fechas** (precisión "
                 f"{priority['precision']:.1%}, recobrado {priority['recobrado']:.1%}).")
        annual = pd.DataFrame.from_dict(metrics["ap_por_anio"], orient="index").rename(
            columns={**labels, "referencia": "Referencia constante"}
        )
        st.dataframe(annual.rename_axis("Año").reset_index(), width="stretch", hide_index=True,
                     column_config={name: st.column_config.NumberColumn(format="percent") for name in annual.columns})
        st.caption(f"Variante logística seleccionada: {metrics['variante']}. La selección usó validaciones anuales de "
                   "2021 a 2023, entrenando siempre con años anteriores.")


def show_signal(level, artifact, day, caption="Estimación para mañana"):
    style, headline, _ = LEVEL_STYLES[level]
    meaning, action = MEANINGS[level]
    if level is None:
        test = artifact["metricas_umbrales"]["amarilla"]["prueba"]
        context = (f"En 2024–2025, {test['fn']} de {test['tp'] + test['fn']} días con emergencia "
                   "también quedaron sin alerta.")
    else:
        test = artifact["metricas_umbrales"][level]["prueba"]
        context = (f"En 2024–2025 este nivel detectó {of_ten(test['recall'])} días con emergencia, y "
                   f"{of_ten(test['precision'])} avisos coincidieron con un reporte.")
    lamps = "".join(f'<span class="lamp {color} {"on" if color == style else ""}"></span>'
                    for color in ("red", "amber", "green"))
    st.html(f"""
        <section class="signal-card {style}" role="status">
            <div class="traffic-light" aria-hidden="true">{lamps}</div>
            <div><p class="signal-date">{escape(caption)} · {day:%d/%m/%Y}</p>
                <h2>{headline}</h2><p>{meaning}</p><p><strong>Qué hacer:</strong> {action}</p>
                <p class="signal-context">{context}</p></div>
        </section>
    """)


def show_risk_gauge(score, thresholds):
    yellow, orange = (thresholds[key] * 100 for key in ("amarilla", "naranja_roja"))
    zones = pd.DataFrame({
        "inicio": [0, yellow, orange], "fin": [yellow, orange, 100],
        "zona": ["Sin alerta", "Amarilla", "Naranja/roja"],
    })
    cuts = pd.DataFrame({"valor": [yellow, orange], "corte": ["Corte amarillo", "Corte naranja/rojo"],
                         "etiqueta": [f"{value:.1f}" for value in (yellow, orange)]})
    scale = alt.Scale(domain=[0, 100], nice=False)
    scale_axis = alt.Axis(title=None, grid=False, values=[0, 25, 50, 75, 100])
    bands = alt.Chart(zones).mark_rect().encode(
        x=alt.X("inicio:Q", scale=scale, axis=scale_axis), x2="fin:Q", y=alt.value(24), y2=alt.value(51),
        color=alt.Color("zona:N", scale=alt.Scale(domain=zones["zona"].tolist(),
                       range=[value[2] for value in LEVEL_STYLES.values()]), legend=None),
        tooltip=["zona:N", alt.Tooltip("inicio:Q", format=".1f"), alt.Tooltip("fin:Q", format=".1f")],
    )
    cutoff = alt.Chart(cuts).encode(x=alt.X("valor:Q", scale=scale, axis=scale_axis),
                                  tooltip=["corte:N", alt.Tooltip("valor:Q", title="Desde", format=".4f")])
    rules = cutoff.mark_rule(color=INK, strokeWidth=1.3, strokeDash=[3, 2]).encode(y=alt.value(19), y2=alt.value(56))
    labels = cutoff.mark_text(color=MUTED, fontSize=11).encode(y=alt.value(10), text="etiqueta:N")
    marker = alt.Chart(pd.DataFrame({"valor": [score * 100]})).mark_point(
        color=INK, fill=INK, filled=True, stroke="#FFFFFF", strokeWidth=2, opacity=1, size=230,
    ).encode(x=alt.X("valor:Q", scale=scale, axis=scale_axis), y=alt.value(37),
             tooltip=[alt.Tooltip("valor:Q", title="Índice calculado", format=".4f")])
    st.altair_chart(chart_style(bands + rules + labels + marker, 59), width="stretch")
    st.html("""
        <ul class="risk-legend" aria-label="Zonas del medidor">
            <li><span class="threshold-dot green"></span>Sin alerta</li>
            <li><span class="threshold-dot amber"></span>Amarilla</li>
            <li><span class="threshold-dot red"></span>Naranja/roja</li>
            <li><span class="threshold-dot ink"></span>Punto negro: índice calculado</li>
        </ul>
    """)


INDEX_HELP = ("Puntaje del modelo multiplicado por 100. Sirve para comparar días y aplicar los cortes; "
              "NO es la probabilidad de que ocurra una emergencia.")


def show_live_prediction(artifact):
    """Muestra la alerta de mañana y devuelve la lluvia usada, o None si no hay pronóstico."""
    thresholds = artifact["umbrales"]
    today = today_in_lima()
    try:
        with st.spinner("Consultando el pronóstico de Open-Meteo…"):
            weather = forecast_for_dashboard(today)
        tomorrow, accumulated, score = estimate_tomorrow(weather, today, artifact)
        forecast = weather[weather["fecha"] >= today]
        tomorrow_rain = float(forecast.loc[forecast["fecha"].eq(tomorrow), "precipitacion_mm"].iloc[0])
    except (*API_ERRORS, IndexError):
        st.warning("**No pudimos obtener el pronóstico en vivo**, así que no hay alerta para mañana. Puedes usar el "
                   "simulador de abajo o revisar la conexión en la pestaña *APIs y Pruebas en Vivo*.")
        return None

    level = alert_level(score, thresholds)
    show_signal(level, artifact, tomorrow)
    with st.container(key="forecast_kpis"):
        score_card, accumulation_card, today_card, forecast_card = st.columns(4)
        score_card.metric("Índice de riesgo (0 a 100)", index_100(score), border=True, help=INDEX_HELP)
        accumulation_card.metric("Lluvia de los últimos 7 días", f"{accumulated:.1f} mm", border=True,
                                 help="Seis días pasados más la estimación de hoy.")
        today_rain = float(forecast.loc[forecast["fecha"].eq(today), "precipitacion_mm"].iloc[0])
        today_card.metric("Lluvia estimada hoy", f"{today_rain:.1f} mm", border=True)
        forecast_card.metric("Lluvia prevista mañana", f"{tomorrow_rain:.1f} mm", border=True,
                             help="Es informativa: la alerta de mañana no la usa.")

    with st.container(border=True, key="risk_panel"):
        st.markdown("#### Medidor de riesgo")
        show_risk_gauge(score, thresholds)

    with st.container(border=True, key="forecast_panel"):
        st.markdown("#### Lluvia prevista: hoy y los próximos días")
        names = {today: "Hoy", tomorrow: "Mañana"}
        forecast = forecast.assign(dia=forecast["fecha"].map(lambda day: names.get(day, f"{day:%d/%m}")))
        bars = alt.Chart(forecast).encode(
            x=alt.X("dia:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("precipitacion_mm:Q", title="Lluvia (mm)", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("fecha:T", title="Fecha", format="%d/%m/%Y"),
                     alt.Tooltip("precipitacion_mm:Q", title="Lluvia (mm)", format=".1f")],
        )
        bars_layer = bars.mark_bar(cornerRadiusEnd=6, size=48).encode(
            color=alt.condition(alt.datum.dia == "Mañana", alt.value(TEAL), alt.value("#9CB8D0")),
        )
        totals = bars.mark_text(dy=-9, color=INK, fontSize=12).encode(text=alt.Text("precipitacion_mm:Q", format=".1f"))
        st.altair_chart(chart_style(bars_layer + totals, 205), width="stretch")
        st.caption("La alerta de mañana se calcula con la lluvia de los 6 días anteriores, la estimación de hoy y la "
                   "época del año. El desempeño con pronósticos en vivo todavía no se ha medido.")
    with st.expander("Detalle técnico: consulta de pronóstico y puntaje exacto"):
        st.write(f"Puntaje: `{score!r}`")
        st.code(FORECAST_URL, language=None)
        st.dataframe(weather.rename(columns={"fecha": "Fecha", "precipitacion_mm": "Precipitación (mm)"}),
                     hide_index=True, width="stretch")

    previous = weather[weather["fecha"].between(tomorrow - timedelta(days=HISTORY_DAYS), today)]
    return tomorrow, previous["precipitacion_mm"].tolist()


def starting_point(live, daily):
    """Valores iniciales del simulador: el pronóstico en vivo o, sin él, la última semana de la base."""
    if live is not None:
        day, rain = live
        source = "el pronóstico en vivo para mañana"
    else:
        day = today_in_lima() + timedelta(days=1)
        rain = daily["precipitacion_mm"].tail(HISTORY_DAYS).tolist()
        source = f"un ejemplo con la lluvia de la semana que terminó el {daily['fecha'].max():%d/%m/%Y}"
    values = {"sim_today": rain[-1], "sim_recent": sum(rain[-3:-1]), "sim_older": sum(rain[:-3])}
    return day, {key: round(float(value), 1) for key, value in values.items()}, source


def set_scenario(values):
    st.session_state.update(values)


@st.fragment
def show_simulator(artifact, day, base, source):
    st.divider()
    st.subheader("Simulador: ¿qué pasaría si llueve más?")
    st.write(f"Mueve los controles y la alerta cambia al instante. Punto de partida: {source}.")
    limits = {"sim_today": 40.0, "sim_recent": 60.0, "sim_older": 80.0}
    limits = {key: max(limit, base[key] + 20) for key, limit in limits.items()}
    # Si cambia el punto de partida (nuevo pronóstico), los controles vuelven a él.
    signature = (day, *base.values())
    if st.session_state.get("sim_signature") != signature:
        st.session_state["sim_signature"] = signature
        set_scenario({**base, "sim_date": day})
    for key, value in base.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("sim_date", day)

    controls, result = st.columns([1, 1.25], gap="large")
    with controls:
        st.slider("Lluvia de hoy (mm)", 0.0, limits["sim_today"], step=0.1, format="%.1f", key="sim_today",
                  help="El día anterior a la fecha evaluada.")
        st.slider("Lluvia de los 2 días previos, sumada (mm)", 0.0, limits["sim_recent"], step=0.1, format="%.1f", key="sim_recent")
        st.slider("Lluvia de los 4 días anteriores a esos, sumada (mm)", 0.0, limits["sim_older"], step=0.1, format="%.1f",
                  key="sim_older")
        st.date_input("Fecha que se evalúa", key="sim_date", format="DD/MM/YYYY",
                      min_value=date(2000, 1, 1), max_value=date(2100, 12, 31),
                      help="La época del año influye mucho en el resultado.")
        reset, wetter = st.columns(2)
        reset.button("Volver al inicio", on_click=set_scenario, args=({**base, "sim_date": day},), width="stretch")
        wetter.button("Semana lluviosa", on_click=set_scenario,
                      args=({"sim_today": 10.0, "sim_recent": 20.0, "sim_older": 30.0},), width="stretch",
                      help="Carga un ejemplo con 60 mm en siete días.")

    def request_for(today_rain, recent, older, target):
        return PredictionRequest(fecha_objetivo=target, variables=RainVariables(
            precipitacion_previa_1d_mm=today_rain, precipitacion_previa_3d_mm=round(today_rain + recent, 3),
            precipitacion_dias_4_a_7_mm=older))

    target = st.session_state["sim_date"]
    today_rain, recent, older = (st.session_state[key] for key in ("sim_today", "sim_recent", "sim_older"))
    outcome = predict(request_for(today_rain, recent, older, target), artifact)
    initial = predict(request_for(base["sim_today"], base["sim_recent"], base["sim_older"], day), artifact)
    level = None if outcome.nivel_alerta == NO_ALERT else outcome.nivel_alerta
    with result:
        style, headline, _ = LEVEL_STYLES[level]
        st.html(f"""
            <section class="signal-card compact {style}" role="status">
                <span class="signal-dot" aria-hidden="true"></span>
                <div><p class="signal-date">Escenario simulado · {target:%d/%m/%Y}</p>
                    <h2>{headline}</h2><p>{MEANINGS[level][0]}</p></div>
            </section>
        """)
        change = (outcome.puntaje - initial.puntaje) * 100
        left, right = st.columns(2)
        left.metric("Índice simulado", index_100(outcome.puntaje), border=True, help=INDEX_HELP,
                    delta=f"{change:+.1f} frente al inicio" if abs(change) >= 0.05 else None, delta_color="inverse")
        right.metric("Lluvia total simulada (7 días)", f"{today_rain + recent + older:.1f} mm", border=True)
        show_risk_gauge(outcome.puntaje, artifact["umbrales"])

    st.markdown("#### Si solo cambia la lluvia de hoy")
    amounts = [value / 2 for value in range(int(limits["sim_today"] * 2) + 1)]
    rows = [feature_row(request_for(amount, recent, older, target)) for amount in amounts]
    curve = pd.DataFrame({"lluvia": amounts, "indice": score_rows(rows, artifact) * 100})
    cuts = pd.DataFrame({"indice": [artifact["umbrales"][key] * 100 for key in ("amarilla", "naranja_roja")],
                         "corte": ["Amarilla", "Naranja/roja"]})
    x = alt.X("lluvia:Q", title="Lluvia de hoy (mm)")
    y = alt.Y("indice:Q", title="Índice de riesgo", scale=alt.Scale(domain=[0, 100]))
    line = alt.Chart(curve).mark_line(color=INK, strokeWidth=2.2).encode(
        x=x, y=y, tooltip=[alt.Tooltip("lluvia:Q", title="Lluvia de hoy (mm)", format=".1f"),
                           alt.Tooltip("indice:Q", title="Índice", format=".1f")])
    rules = alt.Chart(cuts).mark_rule(strokeDash=[6, 4], strokeWidth=1.6).encode(
        y=y, color=alt.Color("corte:N", title="Cortes", legend=alt.Legend(orient="top"),
                             scale=alt.Scale(domain=cuts["corte"].tolist(), range=["#B57608", "#BA4651"])))
    here = alt.Chart(pd.DataFrame({"lluvia": [today_rain], "indice": [outcome.puntaje * 100]})).mark_point(
        filled=True, size=140, color=TEAL, opacity=1).encode(x=x, y=y)
    st.altair_chart(chart_style(line + rules + here, 230), width="stretch")
    st.info("**Más lluvia no siempre sube el índice.** El modelo aprendió de pocos casos y avanza por escalones: "
            "a partir de cierta cantidad se estanca o baja un poco. Con lluvias extremas, guíate por los avisos oficiales.")


def show_api_monitor():
    st.subheader("1. Las 5 APIs externas")
    st.write("Son los servicios de internet que alimentan el tablero. El botón hace una consulta real a cada uno.")
    if st.button("Probar las 5 APIs ahora", type="primary", key="check_apis"):
        with st.spinner("Consultando los cinco servicios…"):
            st.session_state["api_results"] = (check_all(), pd.Timestamp.now(tz=LOCATION["timezone"]))
    if "api_results" not in st.session_state:
        st.caption("Aún no se ha ejecutado la prueba: " + " · ".join(check["nombre"] for check in CHECKS))
        return
    results, checked_at = st.session_state["api_results"]
    working = sum(item["ok"] for item in results)
    summary = f"{working} de {len(results)} conectadas · prueba del {checked_at:%d/%m/%Y a las %H:%M:%S}"
    (st.success if working == len(results) else st.warning if working else st.error)(summary)
    columns = st.columns(2)
    for position, item in enumerate(results):
        with columns[position % 2].container(border=True, key=f"api_card_{position}"):
            if item["ok"]:
                badge, style = "Conectada · 200 OK", "ok"
            else:
                badge = f"Error · HTTP {item['codigo']}" if item["codigo"] else "Sin conexión"
                style = "fail"
            st.html(f"""
                <div class="api-head"><strong>{item['nombre']}</strong>
                    <span class="api-badge {style}">{badge}</span></div>
                <p class="api-meta">{item['proveedor']} · {item['para']}</p>
                <p class="api-time">{item['ms']:.0f} ms</p>
            """)
            if item["ok"]:
                st.caption("Datos recibidos (vista previa)")
                st.dataframe(pd.DataFrame(item["vista"]).head(4), hide_index=True, width="stretch")
            else:
                st.text(item["detalle"])
            with st.expander("Consulta enviada"):
                st.code(item["url"], language=None, wrap_lines=True)


def call_prediction_api(payload, artifact):
    """Envía la consulta a la API local. Si no responde, calcula aquí mismo y lo dice."""
    started = perf_counter()
    try:
        # trust_env=False: una dirección local no debe pasar por el proxy del sistema.
        response = httpx.post(f"{LOCAL_API}/predecir", json=payload, timeout=8, trust_env=False)
        elapsed = (perf_counter() - started) * 1000
        try:
            body = response.json()
        except ValueError:
            body = {"respuesta_no_json": response.text[:2000]}
        return {"origen": "api", "codigo": response.status_code, "cuerpo": body, "ms": elapsed}
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        reason = type(error).__name__
    started = perf_counter()
    try:
        body = predict(PredictionRequest.model_validate(payload), artifact).model_dump(mode="json")
        code = 200
    except ValidationError as error:
        body = {"detail": [{"campo": ".".join(map(str, item["loc"])), "mensaje": item["msg"]}
                           for item in error.errors()]}
        code = 422
    return {"origen": "local", "codigo": code, "cuerpo": body, "ms": (perf_counter() - started) * 1000,
            "motivo": reason}


def show_api_tester(artifact, daily):
    st.subheader("2. Nuestra API de predicción · POST /predecir")
    st.write("Envía una consulta al servidor propio y mira exactamente qué se envía y qué responde.")
    st.link_button("Abrir documentación Swagger (/docs)", f"{LOCAL_API}/docs",
                   help="Funciona cuando el servidor de la API está levantado en este equipo.")
    mode = st.radio("¿Cómo quieres enviar la lluvia?", ["Siete días, uno por uno", "Tres totales ya calculados"],
                    horizontal=True, key="api_mode")
    example = [round(float(value), 1) for value in daily["precipitacion_mm"].tail(HISTORY_DAYS)]
    with st.form("api_form"):
        target = st.date_input("Fecha objetivo", today_in_lima() + timedelta(days=1), key="api_date",
                               min_value=date(2000, 1, 1), max_value=date(2100, 12, 31), format="DD/MM/YYYY")
        if mode.startswith("Siete"):
            st.caption("Lluvia en mm. De izquierda a derecha: del día más antiguo al más reciente.")
            rain = [column.number_input(f"{HISTORY_DAYS - position} d antes", 0.0, 1000.0, example[position], 0.5,
                                        key=f"api_day_{position}")
                    for position, column in enumerate(st.columns(HISTORY_DAYS))]
            payload = {"lluvias_diarias_previas": rain}
        else:
            defaults = (example[-1], round(sum(example[-3:]), 1), round(sum(example[:-3]), 1))
            labels = ("Día anterior (mm)", "Días 1 a 3, sumados (mm)", "Días 4 a 7, sumados (mm)")
            values = [column.number_input(label, 0.0, 1000.0, default, 0.5, key=f"api_total_{name}")
                      for column, label, default, name in zip(st.columns(3), labels, defaults, VARIABLE_NAMES)]
            payload = {"variables": dict(zip(VARIABLE_NAMES, values))}
        sent = st.form_submit_button("Enviar consulta", type="primary")
    if sent:
        payload = {"fecha_objetivo": target.isoformat(), **payload}
        with st.spinner("Enviando…"):
            st.session_state["api_exchange"] = (payload, call_prediction_api(payload, artifact))
    if "api_exchange" not in st.session_state:
        return
    payload, answer = st.session_state["api_exchange"]
    if answer["origen"] == "local":
        st.warning(f"**El servidor de la API no respondió** ({answer['motivo']}). El resultado de abajo es un "
                   "**respaldo calculado dentro del tablero** con la misma lógica; no pasó por la red. "
                   "Para levantar el servidor, abre otra terminal en la carpeta del proyecto y ejecuta:")
        st.code(API_COMMAND, language="bash")
    elif answer["codigo"] == 200:
        st.success("Respondió el servidor FastAPI · 200 OK")
    else:
        st.error(f"El servidor respondió con el código {answer['codigo']}.")
    if answer["codigo"] == 200 and "etiqueta_alerta" in answer["cuerpo"]:
        body = answer["cuerpo"]
        st.markdown(f"**Resultado:** {body['etiqueta_alerta']} · índice {index_100(body['puntaje'])} de 100. "
                    f"{body['mensaje_operativo']}")
    elif answer["codigo"] == 422:
        st.error("Los datos enviados no son válidos. El motivo aparece en el campo `mensaje` de la respuesta.")
    elapsed = f"{answer['ms']:.0f} ms"
    st.metric("Latencia del servidor" if answer["origen"] == "api" else "Tiempo del cálculo local", elapsed, border=True)
    request_column, response_column = st.columns(2)
    with request_column:
        st.markdown("**Request (JSON enviado)**" if answer["origen"] == "api" else "**Request (JSON preparado)**")
        st.caption(f"POST {LOCAL_API}/predecir")
        st.json(payload)
    with response_column:
        st.markdown("**Response (JSON de respuesta)**" if answer["origen"] == "api" else "**Respaldo local (JSON)**")
        st.caption(f"Código {answer['codigo']}" if answer["origen"] == "api" else "Sin respuesta HTTP")
        st.json(answer["cuerpo"])


def show_sources(daily):
    st.markdown("#### Datos geográficos")
    location_col, elevation_col = st.columns(2)
    with location_col.container(border=True, key="source_location"):
        st.markdown("#### Ubicación")
        try:
            place = get_place()
            st.metric("Localidad", place["name"])
            st.write(f"{place['admin1']} · {place['timezone']}")
        except API_ERRORS:
            st.warning("No se pudo consultar la referencia geográfica.")
        st.caption(f"Punto de análisis INEI · {LOCATION['latitude']:.5f}, {LOCATION['longitude']:.5f}")
    with elevation_col.container(border=True, key="source_elevation"):
        st.markdown("#### Altitud del terreno")
        try:
            st.metric("Altitud del punto", f"{get_elevation():.0f} m s. n. m.")
        except API_ERRORS:
            st.warning("No se pudo consultar la altitud.")
        st.caption("Modelo digital Copernicus DEM para el punto del análisis.")

    with st.container(border=True, key="source_comparison"):
        st.markdown("#### Precipitación mensual de 2025")
        st.caption("NASA POWER (MERRA-2) y Open-Meteo (ERA5) estiman la precipitación con diferentes resoluciones.")
        try:
            with st.spinner("Consultando NASA POWER…"):
                nasa_monthly = get_nasa_rainfall().resample("MS").sum()
        except API_ERRORS:
            st.warning("No se pudo consultar la serie de NASA POWER.")
        else:
            era5 = daily[daily["fecha"].dt.year.eq(2025)].set_index("fecha")["precipitacion_mm"].resample("MS").sum()
            comparison = pd.DataFrame({"Open-Meteo (ERA5)": era5, "NASA POWER (MERRA-2)": nasa_monthly})
            comparison = comparison.rename_axis("mes").reset_index().melt(
                id_vars="mes", var_name="fuente", value_name="precipitacion_mm"
            )
            comparison["mes_numero"] = comparison["mes"].dt.strftime("%m")
            chart = alt.Chart(comparison).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("mes_numero:O", title="Mes de 2025", axis=alt.Axis(labelAngle=0)),
                xOffset="fuente:N",
                y=alt.Y("precipitacion_mm:Q", title="Precipitación mensual (mm)"),
                color=alt.Color("fuente:N", title=None, scale=alt.Scale(range=[BLUE, TEAL]),
                                legend=alt.Legend(orient="top", columns=2)),
                tooltip=[alt.Tooltip("mes:T", title="Mes", format="%m/%Y"), "fuente:N",
                         alt.Tooltip("precipitacion_mm:Q", title="Acumulado (mm)", format=".1f")],
            )
            st.altair_chart(chart_style(chart, 300), width="stretch")

    st.markdown("#### Direcciones técnicas")
    for label, endpoint in (
        ("Pronóstico · Open-Meteo", FORECAST_URL), ("Histórico ERA5 · Open-Meteo", ARCHIVE_URL),
        ("Geocodificación · Open-Meteo", GEOCODING_URL), ("Elevación · Open-Meteo", ELEVATION_URL),
        ("Precipitación · NASA POWER", NASA_URL),
    ):
        st.markdown(f"**{label}**")
        st.code(endpoint, language=None)


def main():
    st.set_page_config(page_title="Lluvia y emergencias | Huancavelica", page_icon="🌧️", layout="wide",
                       initial_sidebar_state="auto")
    st.html(ROOT / "estilos.css")
    st.html(f"""
        <header class="rain-header">
            <div class="rain-header-copy">
                <p class="rain-kicker">Huancavelica, Perú</p>
                <h1>Lluvia y emergencias</h1>
                <p>¿Se parece mañana a los días en que la lluvia causó emergencias? Herramienta experimental.</p>
            </div>
            <div class="rain-ubigeo"><span>UBIGEO distrital</span><strong>{DISTRICT}</strong></div>
        </header>
    """)
    daily = pd.read_csv(ROOT / "base_diaria.csv", parse_dates=["fecha"])
    metrics = json.loads((ROOT / "metricas_modelo.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(ROOT / "predicciones_prueba.csv")
    model_path = ROOT / "modelo_ganador.joblib"
    artifact = load_alert_model(model_path, model_path.stat().st_mtime_ns) if model_path.is_file() else None
    show_sidebar(artifact, daily)

    forecast, history, evaluation, apis = st.tabs(
        ["Predicción y Simulador", "Histórico de Emergencias", "Desempeño del Modelo", "APIs y Pruebas en Vivo"],
        key="vistas", on_change="rerun",
    )
    missing_model = "Ejecuta `python comparar_modelos.py` para generar el modelo y los umbrales de alerta."
    if forecast.open:
        with forecast:
            if artifact is None:
                st.info(missing_model)
            else:
                live = show_live_prediction(artifact)
                show_simulator(artifact, *starting_point(live, daily))
    with history:
        show_history(daily)
        show_historical_query()
    with evaluation:
        if artifact is not None:
            show_model_choice(artifact)
            show_alert_evaluation(artifact)
        show_evaluation(metrics, predictions, artifact)
    if apis.open:
        with apis:
            show_api_monitor()
            st.divider()
            if artifact is None:
                st.info(missing_model)
            else:
                show_api_tester(artifact, daily)
            st.divider()
            if st.toggle("Ver datos geográficos, comparación con NASA y direcciones", key="show_sources"):
                show_sources(daily)


if __name__ == "__main__":
    main()
