"""Compara clasificadores y calibra dos niveles de alerta en bloques temporales."""

from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)

from evaluar_modelo import TARGET, VALIDATION_YEARS, load_model_data, logistic
from modelo_reportes import ALERT_LABELS, V1_FEATURES


ROOT = Path(__file__).resolve().parent
FEATURES = list(V1_FEATURES)
BANDS = {"amarilla": (0.75, 0.80), "naranja_roja": (0.65, 0.70)}


def candidates():
    return {
        "Logística original (C=1)": logistic(1.0),
        **{f"Logística L2 (C={c:g})": logistic(c) for c in (0.05, 0.1, 0.5)},
        "Random Forest podado": RandomForestClassifier(
            n_estimators=300, max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=42,
        ),
    }


def validation_scores(estimator, training):
    years = training["fecha"].dt.year
    scores = []
    for year in VALIDATION_YEARS:
        earlier, later = training.loc[years.lt(year)], training.loc[years.eq(year)]
        fitted = clone(estimator).fit(earlier[FEATURES], earlier[TARGET])
        scores.append(later[[TARGET]].assign(puntaje=fitted.predict_proba(later[FEATURES])[:, 1]))
    return pd.concat(scores)


def rank_metrics(target, scores):
    return {"ap": float(average_precision_score(target, scores)), "roc_auc": float(roc_auc_score(target, scores))}


def choose_threshold(target, scores, band):
    """Minimiza falsos positivos dentro de la banda o alcanza su mínimo viable."""
    minimum, maximum = band
    fpr, recall, thresholds = roc_curve(target, scores, drop_intermediate=False)
    feasible = [(false_rate, -sensitivity, -threshold)
                for false_rate, sensitivity, threshold in zip(fpr, recall, thresholds, strict=True)
                if sensitivity >= minimum]
    in_band = [candidate for candidate in feasible if -candidate[1] <= maximum]
    if not feasible:
        raise ValueError("No hay un corte con el recobrado mínimo pedido.")
    return float(-min(in_band or feasible)[2])


def measure(target, flags):
    tn, fp, fn, tp = confusion_matrix(target, flags, labels=[0, 1]).ravel().tolist()
    return {
        "recall": float(recall_score(target, flags, zero_division=0)),
        "precision": float(precision_score(target, flags, zero_division=0)),
        "f1": float(f1_score(target, flags, zero_division=0)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def measure_nearby(dates, target, flags):
    """Empareja alertas y fechas con reporte uno a uno, hasta un día de distancia."""
    reports = list(dates[target.eq(1)])
    alerts = list(dates[flags])
    tolerance = pd.Timedelta(days=1)
    report_index = alert_index = matches = 0
    while report_index < len(reports) and alert_index < len(alerts):
        offset = alerts[alert_index] - reports[report_index]
        if offset < -tolerance:
            alert_index += 1
        elif offset > tolerance:
            report_index += 1
        else:
            matches += 1
            alert_index += 1
            report_index += 1
    return {"coincidencias": matches, "alertas": len(alerts), "dias_con_reporte": len(reports),
            "recall": matches / len(reports) if reports else 0, "precision": matches / len(alerts) if alerts else 0}


def summary(results, winner, threshold_metrics):
    rows = [{"Modelo": name, "AP validación": item["validacion"]["ap"],
             "ROC-AUC validación": item["validacion"]["roc_auc"], "AP prueba": item["prueba"]["ap"],
             "ROC-AUC prueba": item["prueba"]["roc_auc"]} for name, item in results.items()]

    lines = [
        "Comparación de modelos para reportes por lluvia intensa en Huancavelica",
        "",
        "Variables v1: lluvia de los días previos 1, 1–3 y 4–7, seno y coseno del ciclo anual.",
        "ERA5 solo aporta lluvia previa al día objetivo. El pronóstico archivado del día objetivo requeriría una serie emitida antes de cada corte.",
        "Entrenamiento 2020–2023. Selección y umbrales con predicciones fuera de muestra por año en 2021–2023.",
        "C se compara como hiperparámetro fijo por candidato. La selección prioriza AP y usa ROC-AUC para desempatar.",
        "2024–2025 se usa para evaluar modelos y cortes ya fijados. Es una prueba retrospectiva ya informada en versiones anteriores.",
        "",
        pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "",
        f"Ganador de validación: {winner}",
    ]
    for level, item in threshold_metrics.items():
        check, test, nearby = item["validacion"], item["prueba"], item["prueba_mas_menos_un_dia"]
        low, high = BANDS[level]
        lines.extend([
            "",
            f"Alerta {ALERT_LABELS[level]} · umbral {item['umbral']:.6f} · banda de validación {low:.0%}–{high:.0%}",
            f"Validación: recobrado {check['recall']:.1%}, {check['fp']} falsas alarmas.",
            f"Prueba: recobrado {test['recall']:.1%}, precisión {test['precision']:.1%}, F1 {test['f1']:.3f}, "
            f"{test['fp']} falsas alarmas y {test['fn']} días con reporte omitidos.",
            "Matriz 2024–2025, filas reales y columnas predichas, orden 0, 1:",
            f"[[{test['tn']:3d}, {test['fp']:3d}],",
            f" [{test['fn']:3d}, {test['tp']:3d}]]",
            f"Con ±1 día calendario: recobrado {nearby['recall']:.1%}, precisión {nearby['precision']:.1%}.",
        ])
    lines.append("\nEl corte amarillo incluye las fechas que también superan el corte naranja/rojo en su matriz acumulada.")
    lines.append("La tolerancia de ±1 día es retrospectiva e incluye alertas posteriores al reporte.")
    return "\n".join(lines) + "\n"


def main():
    _, days = load_model_data()
    training = days[days["fecha"].between("2020-01-01", "2023-12-31")]
    test = days[days["fecha"].between("2024-01-01", "2025-12-31")]
    estimators = candidates()
    validations = {name: validation_scores(estimator, training) for name, estimator in estimators.items()}
    results = {name: {"validacion": rank_metrics(rows[TARGET], rows["puntaje"])} for name, rows in validations.items()}
    winner = max(results, key=lambda name: (results[name]["validacion"]["ap"], results[name]["validacion"]["roc_auc"]))
    validation = validations[winner]
    thresholds = {level: choose_threshold(validation[TARGET], validation["puntaje"], band) for level, band in BANDS.items()}
    if thresholds["amarilla"] >= thresholds["naranja_roja"]:
        raise ValueError("Los puntajes de validación no separan los dos niveles de alerta.")

    for name, model in estimators.items():
        model.fit(training[FEATURES], training[TARGET])
        scores = model.predict_proba(test[FEATURES])[:, 1]
        results[name]["prueba"] = rank_metrics(test[TARGET], scores)

    scores = estimators[winner].predict_proba(test[FEATURES])[:, 1]
    threshold_metrics = {}
    for level, threshold in thresholds.items():
        flags = scores >= threshold
        threshold_metrics[level] = {
            "umbral": threshold, "banda_recall_validacion": BANDS[level],
            "validacion": measure(validation[TARGET], validation["puntaje"] >= threshold),
            "prueba": measure(test[TARGET], flags),
            "prueba_mas_menos_un_dia": measure_nearby(test["fecha"], test[TARGET], flags),
        }

    report = summary(results, winner, threshold_metrics)
    (ROOT / "resumen_comparativo.txt").write_text(report, encoding="utf-8")
    joblib.dump({
        "nombre": winner, "modelo": estimators[winner], "variables": V1_FEATURES, "umbrales": thresholds,
        "sklearn_version": sklearn.__version__, "comparacion": results, "metricas_umbrales": threshold_metrics,
    }, ROOT / "modelo_ganador.joblib", compress=3)
    print(report, end="")


if __name__ == "__main__":
    main()
