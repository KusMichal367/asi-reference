import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asi_project.api.app import create_app, format_model_version
from asi_project.api.config import Settings, get_settings
from asi_project.api.logging import PREDICTION_LOGGER_NAME
from asi_project.api.predict import router as predict_router

FEATURES = [
    "Call Failure",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age",
    "Complains",
    "Age Group",
    "Tariff Plan",
    "Status",
]


class DummyModel:
    def __init__(self, label: int = 1, positive_prob: float = 0.82) -> None:
        self.label = label
        self.positive_prob = positive_prob
        self.calls: list[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.calls.append(X.copy())
        return np.array([self.label] * len(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        neg = 1.0 - self.positive_prob
        return np.array([[neg, self.positive_prob]] * len(X))


@pytest.fixture
def valid_payload() -> dict[str, int | float]:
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


@pytest.fixture
def sample_metadata() -> dict[str, Any]:
    return {
        "package_version": 1,
        "model_name": "logreg_baseline",
        "model_format": "sklearn",
        "features": FEATURES,
        "target": "Churn",
        "positive_class": "1",
        "metrics": {"pr_auc": 0.9},
        "git_sha": "abcdef1234567890",
        "data_fingerprint": "deadbeef",
        "library_versions": {"python": "3.11.0"},
    }


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        api_key="super-secret-test-key",
        persistence_mode="disabled",
        model_package_dir=tmp_path / "package",
    )


def test_format_model_version() -> None:
    assert format_model_version({"model_name": "rf", "git_sha": "1234567890abcdef"}) == "rf@1234567"
    assert format_model_version({"model_name": "rf", "git_sha": "unknown"}) == "rf"
    assert format_model_version({"model_name": "rf"}) == "rf"


def test_model_loaded_once_on_startup_and_serves_predictions(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
    sample_metadata: dict[str, Any],
    valid_payload: dict[str, int | float],
) -> None:
    dummy = DummyModel(label=1, positive_prob=0.77)
    load_mock = MagicMock(return_value=(dummy, sample_metadata))
    monkeypatch.setattr("asi_project.api.app.load_package", load_mock)

    app = create_app(settings=test_settings)
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "model_version": "logreg_baseline@abcdef1",
            "persistence": "disabled",
        }

        headers = {"X-API-Key": "super-secret-test-key"}
        first = client.post("/predict", json=valid_payload, headers=headers)
        second = client.post("/predict", json=valid_payload, headers=headers)

    assert load_mock.call_count == 1
    assert load_mock.call_args.args == (test_settings.model_package_dir,)
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == {
        "prediction": 1,
        "probability": 0.77,
        "model_version": "logreg_baseline@abcdef1",
    }
    assert len(dummy.calls) == 2


def test_predict_runs_input_normalization(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
    sample_metadata: dict[str, Any],
    valid_payload: dict[str, int | float],
) -> None:
    dummy = DummyModel(label=0, positive_prob=0.12)
    monkeypatch.setattr(
        "asi_project.api.app.load_package",
        lambda _path: (dummy, sample_metadata),
    )

    called_with: list[pd.DataFrame] = []

    def spy_normalize(df: pd.DataFrame) -> pd.DataFrame:
        called_with.append(df.copy())
        return df

    monkeypatch.setattr("asi_project.api.predict.normalize_input", spy_normalize)

    app = create_app(settings=test_settings)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=valid_payload,
            headers={"X-API-Key": "super-secret-test-key"},
        )

    assert response.status_code == 200
    assert len(called_with) == 1
    assert list(called_with[0].columns) == FEATURES


def test_predict_logs_single_json_line_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    test_settings: Settings,
    sample_metadata: dict[str, Any],
    valid_payload: dict[str, int | float],
) -> None:
    dummy = DummyModel(label=1, positive_prob=0.65)
    monkeypatch.setattr(
        "asi_project.api.app.load_package",
        lambda _path: (dummy, sample_metadata),
    )

    app = create_app(settings=test_settings)
    with caplog.at_level(logging.INFO, logger=PREDICTION_LOGGER_NAME):
        with TestClient(app) as client:
            response = client.post(
                "/predict",
                json=valid_payload,
                headers={"X-API-Key": "super-secret-test-key"},
            )

    assert response.status_code == 200
    records = [r for r in caplog.records if r.name == PREDICTION_LOGGER_NAME]
    assert len(records) == 1

    raw_message = records[0].getMessage()
    assert "\n" not in raw_message
    assert "super-secret-test-key" not in raw_message

    parsed = json.loads(raw_message)
    assert parsed["event"] == "prediction"
    assert parsed["prediction"] == 1
    assert parsed["probability"] == 0.65
    assert parsed["model_version"] == "logreg_baseline@abcdef1"
    assert parsed["persistence"] == "disabled"
    assert isinstance(parsed["latency_ms"], float)
    assert parsed["latency_ms"] >= 0
    assert "timestamp" in parsed


def test_predict_auth_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
    sample_metadata: dict[str, Any],
    valid_payload: dict[str, int | float],
) -> None:
    dummy = DummyModel()
    monkeypatch.setattr(
        "asi_project.api.app.load_package",
        lambda _path: (dummy, sample_metadata),
    )

    app = create_app(settings=test_settings)
    with TestClient(app) as client:
        assert client.post("/predict", json=valid_payload).status_code == 401
        assert (
            client.post(
                "/predict",
                json=valid_payload,
                headers={"X-API-Key": "wrong-key"},
            ).status_code
            == 401
        )

        bad_payload = dict(valid_payload)
        del bad_payload["Age"]
        assert (
            client.post(
                "/predict",
                json=bad_payload,
                headers={"X-API-Key": "super-secret-test-key"},
            ).status_code
            == 422
        )


def test_predict_returns_503_when_model_not_ready(
    test_settings: Settings,
    valid_payload: dict[str, int | float],
) -> None:
    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.include_router(predict_router)

    response = TestClient(app).post(
        "/predict",
        json=valid_payload,
        headers={"X-API-Key": "super-secret-test-key"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not ready"


@pytest.mark.parametrize("mode, expected_rows", [("sql", 2), ("disabled", 0)])
def test_predict_saves_through_repository_only_in_sql_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_metadata: dict[str, Any],
    valid_payload: dict[str, int | float],
    mode: str,
    expected_rows: int,
) -> None:
    from asi_project.api.repository import SqlPredictionRepository

    db_path = tmp_path / "predictions.sqlite"
    settings = Settings(
        _env_file=None,
        api_key="super-secret-test-key",
        persistence_mode=mode,
        database_url=f"sqlite:///{db_path}",
        model_package_dir=tmp_path / "package",
    )
    monkeypatch.setattr(
        "asi_project.api.app.load_package", MagicMock(return_value=(DummyModel(), sample_metadata))
    )

    with TestClient(create_app(settings=settings)) as client:
        headers = {"X-API-Key": "super-secret-test-key"}
        for _ in range(2):
            assert client.post("/predict", json=valid_payload, headers=headers).status_code == 200
        # błędny request (422) nie może trafić do bazy
        assert client.post("/predict", json={}, headers=headers).status_code == 422

    if mode == "disabled":
        assert not db_path.exists()
        return
    records = SqlPredictionRepository(f"sqlite:///{db_path}").list_recent()
    assert len(records) == expected_rows
    assert records[0].payload == valid_payload
    assert records[0].model_version == "logreg_baseline@abcdef1"
