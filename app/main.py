"""FastAPI service that serves the trained rebound model."""
import time
import pathlib

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

MODEL_PATH = pathlib.Path("model.pkl")

app = FastAPI(
    title="Model Serving API",
    description="Production endpoint for the rebound prediction model.",
    version="1.0.0",
)

_artifact = None


def get_model():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("model.pkl not found. Run `python train.py` first.")
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


class PredictRequest(BaseModel):
    minutes: float = Field(..., ge=0, le=48)
    team_pace: float = Field(..., ge=80, le=120)
    opp_fg_pct: float = Field(..., ge=0, le=1)
    last10_reb: float = Field(..., ge=0, le=30)
    height_adv: float = Field(..., ge=-15, le=15)


class PredictResponse(BaseModel):
    predicted_rebounds: float
    model_version: str = "1.0.0"


@app.middleware("http")
async def add_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    artifact = get_model()
    model, features = artifact["model"], artifact["features"]
    row = np.array([[getattr(req, f) for f in features]])
    pred = float(model.predict(row)[0])
    return PredictResponse(predicted_rebounds=round(pred, 2))


@app.exception_handler(RuntimeError)
def runtime_error_handler(request: Request, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})
