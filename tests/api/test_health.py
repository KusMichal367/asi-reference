import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asi_project.api.config import Settings, get_settings
from asi_project.api.health import router


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.include_router(router)
    application.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, api_key="test-only-key", persistence_mode="disabled"
    )
    application.state.model_version = "model-test-1"
    return application


def test_health_is_public_and_returns_required_fields(app: FastAPI) -> None:
    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "model-test-1",
        "persistence": "disabled",
    }


def test_health_reports_sql_mode(app: FastAPI) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, api_key="test-only-key", persistence_mode="sql"
    )
    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json()["persistence"] == "sql"


def test_health_returns_503_model_not_ready(app: FastAPI) -> None:
    app.state.model_version = ""
    response = TestClient(app).get("/healthz")
    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not ready"
