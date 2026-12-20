import json
import logging
from datetime import UTC, datetime
from typing import Any

PREDICTION_LOGGER_NAME = "asi_project.api.predictions"


def get_prediction_logger() -> logging.Logger:
    logger = logging.getLogger(PREDICTION_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def log_prediction(
    *,
    prediction: int,
    probability: float,
    model_version: str,
    persistence_mode: str,
    latency_ms: float,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "event": "prediction",
        "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "prediction": prediction,
        "probability": probability,
        "model_version": model_version,
        "persistence": persistence_mode,
        "latency_ms": round(latency_ms, 2),
    }
    get_prediction_logger().info(json.dumps(record, ensure_ascii=False))
    return record
