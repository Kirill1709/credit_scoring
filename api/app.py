from __future__ import annotations

from fastapi import FastAPI

from api.schemas import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ClientFeatures,
    PredictionResponse,
)
from api.service import predict_batch, predict_one


app = FastAPI(
    title="Credit Scoring API",
    version="1.1.0",
    description="API для предсказания вероятности дефолта клиента",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(request: ClientFeatures) -> PredictionResponse:
    result = predict_one(request.model_dump(exclude_none=True))
    return PredictionResponse(**result)


@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch_endpoint(request: BatchPredictionRequest) -> BatchPredictionResponse:
    items = [item.model_dump(exclude_none=True) for item in request.items]
    results = predict_batch(items)

    predictions = [
        BatchPredictionItem(**result)
        for result in results
    ]
    return BatchPredictionResponse(predictions=predictions)