# Precipitación y reportes por lluvia intensa en Huancavelica

El piloto estudia cómo se relaciona la precipitación acumulada durante los tres días anteriores con los reportes por lluvia intensa del distrito de Huancavelica (`090101`) entre 2020 y 2025.

## Generar la base diaria

Con Python 3.10 o posterior, ejecuta este comando desde la carpeta del proyecto. La consulta requiere conexión a internet y usa la biblioteca estándar de Python.

```text
python preparar_datos.py
```

El script genera `base_diaria.csv`, con una fila por día calendario, precipitación diaria, acumulado de los tres días anteriores y cantidad de reportes SINPAD. Un cero en reportes significa que ese día no aparece un registro de lluvia intensa en el extracto. Los tres últimos días de 2019 se solicitan para calcular el primer acumulado de 2020.

## Repetir el modelado y la evaluación

Los comandos se verificaron con Python 3.13. Una vez instaladas las dependencias, la evaluación puede ejecutarse sin internet con la copia incluida de `base_diaria.csv`.

```text
python -m pip install -r requirements.txt
python evaluar_modelo.py
```

El objetivo toma valor 1 cuando ese día figura al menos un reporte de lluvia intensa en SINPAD. La selección compara variantes de regresión logística usando cada año de 2021 a 2023 como validación y los años anteriores como entrenamiento. La variante elegida combina la lluvia de 1, 3 y 7 días previos y la estacionalidad anual. Las ventanas de 3 y 7 días se representan mediante dos tramos, días 1–3 y días 4–7. El ajuste final usa 2020–2023 (desde el 8 de enero para tener siete días previos completos) y la comparación usa 2024–2025.

Los puntos de comparación son la regresión original con precipitación previa de tres días, una regresión con solo época del año y un puntaje constante basado en la frecuencia de reportes del entrenamiento. Se muestran la AP global y por año junto con la precisión y el recobrado al inspeccionar el 10 % de días con mayor puntaje. El período 2024–2025 ya se había usado para informar el resultado del modelo original. Esta comparación es retrospectiva.

La precisión promedio (AP) resume la curva precisión–recobrado y mide cómo el orden de los puntajes prioriza los días que tienen reporte. La evaluación guarda los períodos, ambas AP y los parámetros de la regresión en `metricas_modelo.json`. `predicciones_prueba.csv` contiene los puntajes y resultados observados de cada día de prueba.

## Comparar clasificadores y generar los dos niveles de alerta

```text
python comparar_modelos.py
```

Todos los candidatos usan las variables de la versión con AP 0,257. Se incluyen la lluvia del día anterior, los acumulados de los días previos 1–3 y 4–7, y el seno y el coseno del ciclo anual. La evaluación histórica usa ERA5 hasta el día anterior a cada fecha objetivo. Para añadir precipitación prevista del día objetivo se necesitaría un historial de pronósticos que ya estuvieran emitidos antes de cada corte.

Se comparan la logística sin pesos con `C=1`, tres logísticas L2 con `C` entre 0,05 y 0,5, y Random Forest con profundidad máxima 3 y al menos 15 muestras por hoja, con pesos balanceados. Cada puntaje de validación de 2021–2023 proviene de un modelo entrenado con años anteriores. El ganador se elige por AP, con ROC-AUC como desempate. Se ajustan dos umbrales sobre esos puntajes, minimizando falsas alarmas en las bandas 75–80 % (amarilla) y 65–70 % (naranja/roja). Luego se reentrena con 2020–2023 y se aplican ambos cortes en 2024–2025.

El comando genera `resumen_comparativo.txt` con la tabla y las dos matrices, y `modelo_ganador.joblib` con el estimador, el orden de las columnas y ambos umbrales. La matriz amarilla es acumulada e incluye los casos naranja/rojo. El informe también conserva la comparación de recobrado y precisión con tolerancia de ±1 día, incluido el día posterior a un reporte.

Streamlit carga el artefacto local y aplica primero el corte más alto. En la vista en vivo, el modelo toma los seis días anteriores y la estimación de lluvia de hoy para puntuar mañana. El desempeño con pronósticos en vivo y la calibración de sus puntajes quedan pendientes de medir.

## Levantar la API y el tablero

Desde la carpeta del proyecto, instala las dependencias una sola vez:

```text
python -m pip install -r requirements.txt
```

Abre **dos terminales** en esa carpeta.

Terminal 1, la API (http://127.0.0.1:8000, documentación Swagger en http://127.0.0.1:8000/docs):

```text
python -m uvicorn api:app --reload
```

Terminal 2, el tablero (http://localhost:8501):

```text
python -m streamlit run app.py
```

También sirven las formas cortas `uvicorn api:app --reload` y `streamlit run app.py`. El tablero funciona sin la API: en ese caso el probador calcula la respuesta localmente y lo indica. Si la API usa otra dirección o puerto, define la variable de entorno `API_URL` antes de abrir el tablero.

## Pestañas del tablero

- **Predicción y Simulador.** Semáforo de la alerta para mañana, medidor de riesgo, lluvia prevista y simulador de escenarios. El índice de 0 a 100 es el puntaje del modelo multiplicado por 100; no es una probabilidad calibrada. La alerta de mañana usa la lluvia de los seis días anteriores, la estimación de hoy y la época del año; la lluvia prevista para mañana es informativa. El simulador funciona aunque no haya pronóstico. En este Random Forest, más lluvia no siempre sube el puntaje.
- **Histórico de Emergencias.** Filtro por períodos, lluvia acumulada de 3 días y fechas con reporte SINPAD. Incluye la consulta de muestra a la API histórica.
- **Desempeño del Modelo.** Motivo de la elección, resultados de las alertas amarilla y naranja/roja en 2024–2025 y curva precisión–recobrado. Las métricas técnicas están en los desplegables.
- **APIs y Pruebas en Vivo.** El botón **Probar las 5 APIs ahora** consulta sin caché el pronóstico, el histórico ERA5, la geocodificación y la elevación de [Open-Meteo](https://open-meteo.com/en/docs), y [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/daily/). Muestra estado, tiempo y una vista de los datos. Debajo está el probador de `POST /predecir` y, con un interruptor, los datos geográficos y la comparación mensual de 2025.

## API de predicción

| Método y ruta | Devuelve |
|---|---|
| `GET /salud` | `estado`, `modelo`, `variables` y `umbrales` |
| `POST /predecir` | `puntaje`, `nivel_alerta`, `etiqueta_alerta`, `umbrales_aplicados`, `mensaje_operativo`, `fecha_objetivo`, `modelo`, `variables_usadas` y `aviso` |

`nivel_alerta` toma los valores `sin_alerta`, `amarilla` o `naranja_roja`. La solicitud lleva `fecha_objetivo` y **una** de estas dos opciones.

Siete lluvias diarias en mm, de la más antigua (7 días antes) a la más reciente (1 día antes):

```json
{"fecha_objetivo": "2026-02-15", "lluvias_diarias_previas": [2.0, 4.5, 0.0, 6.1, 8.3, 3.2, 10.4]}
```

O las tres variables de lluvia ya calculadas (las de época del año salen de la fecha):

```json
{"fecha_objetivo": "2026-02-15", "variables": {"precipitacion_previa_1d_mm": 10.4, "precipitacion_previa_3d_mm": 21.9, "precipitacion_dias_4_a_7_mm": 12.6}}
```

Los datos inválidos (cantidad distinta de siete, valores negativos o no numéricos, ambas opciones a la vez, un día mayor que el total de 3 días) reciben un `422`. La API no tiene autenticación y está pensada para uso local.

## Pruebas

```text
python -m pytest
```

o `python test_api.py`. Las pruebas usan `TestClient`, no necesitan internet ni un servidor levantado.

## Archivos principales

- `app.py` y `estilos.css`: tablero.
- `api.py`: servidor FastAPI.
- `prediccion.py`: validación y cálculo compartidos por la API, el simulador y el respaldo local.
- `monitor_apis.py`: comprobación de las cinco APIs externas.
- `test_api.py`: pruebas.

El análisis guardado, la evaluación y el simulador funcionan sin internet después de instalar las dependencias.

## Fuentes y alcance

- `sinpad_huancavelica.csv` contiene los conteos por fecha extraídos de la copia limpia de **Emergencias Perú 2003–2025** en `auditoria_emergencias/fuente_limpia.pkl`. Se filtró el distrito `090101`, el peligro `LLUVIA INTENSA` y las fechas de 2020 a 2025. [Catálogo de INDECI](https://www.datosabiertos.gob.pe/dataset/emergencias-y-da%C3%B1os-nivel-nacional-por-departamento)
- La precipitación es una estimación histórica ERA5 para el punto de referencia de la capital distrital, con fechas en `America/Lima`. [Documentación de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) · [Ubicación según el INEI](https://www.inei.gob.pe/media/MenuRecursivo/publicaciones_digitales/Est/Lib1964/libro.pdf)
- ---

## Fuente de Datos Públicos (SINPAD)

- **Portal Nacional de Datos Abiertos (INDECI - SINPAD):** [Consultar conjuntos de datos de emergencias SINPAD](https://www.datosabiertos.gob.pe/search/type/dataset?query=SINPAD&sort_by=changed&sort_order=DESC)

La base, el script y la evaluación documentan las cinco primeras fases de CRISP-DM. El tablero local implementa la fase de despliegue.
