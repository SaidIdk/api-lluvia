"""API REST de predicción. Levantar con: uvicorn api:app --reload"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from prediccion import PredictionRequest, PredictionResponse, Thresholds, load_artifact, predict


class HealthResponse(BaseModel):
    estado: str
    modelo: str
    variables: list[str]
    umbrales: Thresholds


@asynccontextmanager
async def lifespan(app):
    # Si el modelo falta o es incompatible, el servidor no arranca.
    app.state.artifact = load_artifact()
    yield


app = FastAPI(
    title="Lluvia y emergencias · Huancavelica",
    description="Estimación experimental de reportes SINPAD por lluvia intensa.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    # No se devuelve la entrada recibida: valores como NaN no se pueden escribir en JSON.
    detail = [{"campo": ".".join(str(part) for part in item["loc"]), "mensaje": item["msg"]}
              for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/salud", response_model=HealthResponse, summary="Estado del servicio y del modelo")
def health(request: Request):
    artifact = request.app.state.artifact
    return HealthResponse(estado="ok", modelo=artifact["nombre"], variables=list(artifact["variables"]),
                          umbrales=Thresholds(**artifact["umbrales"]))


@app.post("/predecir", response_model=PredictionResponse, summary="Puntaje y nivel de alerta")
def predict_endpoint(body: PredictionRequest, request: Request):
    return predict(body, request.app.state.artifact)
