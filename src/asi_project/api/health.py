from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from asi_project.api.config import Settings, get_settings
from asi_project.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
def healthz(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    model_version = getattr(request.app.state, "model_version", None)

    if not isinstance(model_version, str) or not model_version.strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready",
        )

    return HealthResponse(
        status="ok",
        model_version=model_version,
        persistence=settings.persistence_mode,
    )
