import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asi_project.api.config import Settings, get_settings
from asi_project.api.schemas import PredictRequest, PredictResponse
from asi_project.api.security import require_api_key


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        api_key="test-only-key",
        persistence_mode="disabled",
    )


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: test_settings

    @app.post(
        "/predict",
        response_model=PredictResponse,
        dependencies=[Depends(require_api_key)],
    )
    def fake_predict(payload: PredictRequest) -> PredictResponse:
        assert len(payload.model_dump(by_alias=True)) == 12

        return PredictResponse(
            prediction=1,
            probability=0.8,
            model_version="fake-model",
        )

    return TestClient(app)


@pytest.fixture
def payload() -> dict[str, int | float]:
    return {
        "Call Failure": 3,
        "Subscription Length": 12,
        "Charge Amount": 5.5,
        "Seconds of Use": 900,
        "Frequency of use": 20,
        "Frequency of SMS": 4,
        "Distinct Called Numbers": 10,
        "Age": 35,
        "Complains": 0,
        "Age Group": 3,
        "Tariff Plan": 1,
        "Status": 1,
    }


def test_predict_without_api_key_401(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post("/predict", json=payload)

    assert response.status_code == 401


def test_predict_with_wrong_api_key_401(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post(
        "/predict",
        json=payload,
        headers={"X-API-Key": "wrong-key"},
    )

    assert response.status_code == 401


def test_predict_with_right_api_key_200(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post(
        "/predict",
        json=payload,
        headers={"X-API-Key": "test-only-key"},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["probability"] == 0.8
    assert response.json()["model_version"] == "fake-model"


def test_bad_payload_returns_422_with_valid_key(
    client: TestClient,
    payload: dict,
) -> None:
    del payload["Age"]

    response = client.post(
        "/predict",
        json=payload,
        headers={"X-API-Key": "test-only-key"},
    )
    assert response.status_code == 422


def test_settings_read_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "from-process-env")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./test.sqlite")
    monkeypatch.setenv("MODEL_PACKAGE_DIR", "temporary-package")

    settings = Settings(_env_file=None)

    assert settings.api_key.get_secret_value() == "from-process-env"
    assert settings.persistence_mode == "sql"
    assert settings.database_url == "sqlite:///./test.sqlite"
    assert str(settings.model_package_dir) == "temporary-package"

    assert "from-process-env" not in repr(settings)


def test_settings_read_dotenv(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "API_KEY",
        "PERSISTENCE_MODE",
        "DATABASE_URL",
        "MODEL_PACKAGE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    dotenv = tmp_path / ".env"

    dotenv.write_text(
        "API_KEY=from-test-file\nPERSISTENCE_MODE=disabled\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=dotenv)

    assert settings.api_key.get_secret_value() == "from-test-file"
    assert settings.persistence_mode == "disabled"


def test_missing_api_key_is_rejected(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("API_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_unknown_persistence_mode_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "test-only-key")
    monkeypatch.setenv("PERSISTENCE_MODE", "wrong-mode")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_settings.cache_clear()

    try:
        monkeypatch.setenv("API_KEY", "first-value")

        first = get_settings()

        monkeypatch.setenv("API_KEY", "second-value")

        assert get_settings() is first
        assert get_settings().api_key.get_secret_value() == "first-value"

    finally:
        get_settings.cache_clear()
