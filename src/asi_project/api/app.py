from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from asi_project.api.config import Settings, get_settings
from asi_project.api.health import router as health_router
from asi_project.api.predict import router as predict_router
from asi_project.api.repository import build_repository
from asi_project.model_package import load_package


def format_model_version(metadata: dict[str, Any]) -> str:
    model_name = str(metadata.get("model_name", "")).strip() or "unknown"
    git_sha = str(metadata.get("git_sha", "")).strip()
    if git_sha and git_sha != "unknown":
        return f"{model_name}@{git_sha[:7]}"
    return model_name


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_settings = settings or get_settings()
        model, metadata = load_package(active_settings.model_package_dir)
        application.state.model = model
        application.state.model_metadata = metadata
        application.state.model_version = format_model_version(metadata)
        application.state.repository = build_repository(
            active_settings.persistence_mode, active_settings.database_url
        )
        yield

    application = FastAPI(title="ASI Churn Prediction API", lifespan=lifespan)
    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: settings
    application.include_router(health_router)
    application.include_router(predict_router)
    return application


app = create_app()
