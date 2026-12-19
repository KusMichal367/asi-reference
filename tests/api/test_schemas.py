import pytest
from pydantic import ValidationError

from asi_project.api.schemas import HealthResponse, PredictRequest, PredictResponse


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


def test_valid_request_has_12_model_features(
    valid_payload: dict,
) -> None:
    request = PredictRequest.model_validate(valid_payload)

    assert request.model_dump(by_alias=True) == valid_payload
    assert len(request.model_dump()) == 12


@pytest.mark.parametrize(
    "missing_feature",
    ["Call Failure", "Age Group"],
)
def test_missing_required_feature_is_rejected(
    valid_payload: dict,
    missing_feature: str,
) -> None:
    del valid_payload[missing_feature]

    with pytest.raises(ValidationError):
        PredictRequest.model_validate(valid_payload)


@pytest.mark.parametrize(
    "forbidden",
    ["Churn", "Customer Value", "unlisted"],
)
def test_unknown_or_excluded_feature_is_rejected(
    valid_payload: dict,
    forbidden: str,
) -> None:
    valid_payload[forbidden] = 1

    with pytest.raises(ValidationError):
        PredictRequest.model_validate(valid_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Call Failure", "3"),
        ("Age", -1),
        ("Complains", "0"),
        ("Charge Amount", float("inf")),
    ],
)
def test_invalid_feature_value_is_rejected(
    valid_payload: dict,
    field: str,
    value: object,
) -> None:
    valid_payload[field] = value
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(valid_payload)


def test_valid_prediction_response() -> None:
    response = PredictResponse(
        prediction=1,
        probability=0.9,
        model_version="model-1",
    )

    assert response.model_dump() == {
        "prediction": 1,
        "probability": 0.9,
        "model_version": "model-1",
    }


@pytest.mark.parametrize(
    "probability",
    [-0.01, 1.01, float("nan")],
)
def test_invalid_probability_is_rejected(
    probability: float,
) -> None:
    with pytest.raises(ValidationError):
        PredictResponse(
            prediction=1,
            probability=probability,
            model_version="model-1",
        )


def test_invalid_prediction_class_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PredictResponse(
            prediction=2,
            probability=0.5,
            model_version="model-1",
        )


def test_health_response_contract() -> None:
    response = HealthResponse(
        status="ok",
        model_version="model-1",
        persistence="disabled",
    )

    assert response.model_dump()["persistence"] == "disabled"

    with pytest.raises(ValidationError):
        HealthResponse(
            status="ok",
            model_version="model-1",
            persistence="memory",
        )
