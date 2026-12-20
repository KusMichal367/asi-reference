import time
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request, status

from asi_project.api.config import Settings, get_settings
from asi_project.api.logging import log_prediction
from asi_project.api.schemas import PredictRequest, PredictResponse
from asi_project.api.security import require_api_key
from asi_project.data import normalize_input
from asi_project.model_package import predict as predict_with_package

router = APIRouter(tags=["predict"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(require_api_key)],
)
def predict(
    payload: PredictRequest,
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> PredictResponse:
    model = getattr(request.app.state, "model", None)
    metadata = getattr(request.app.state, "model_metadata", None)
    model_version = getattr(request.app.state, "model_version", None)

    if (
        model is None
        or not isinstance(metadata, dict)
        or not isinstance(model_version, str)
        or not model_version.strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready",
        )

    started_at = time.perf_counter()
    raw_df = pd.DataFrame([payload.model_dump(by_alias=True)])
    normalized_df = normalize_input(raw_df)
    result = predict_with_package(model, metadata, normalized_df)

    prediction = int(result["prediction"].iloc[0])
    probability = float(result["probability"].iloc[0])
    latency_ms = (time.perf_counter() - started_at) * 1000.0

    repository = getattr(request.app.state, "repository", None)
    if repository is not None:
        repository.save(payload.model_dump(by_alias=True), prediction, probability, model_version)

    log_prediction(
        prediction=prediction,
        probability=probability,
        model_version=model_version,
        persistence_mode=settings.persistence_mode,
        latency_ms=latency_ms,
    )

    return PredictResponse(
        prediction=prediction,
        probability=probability,
        model_version=model_version,
    )
