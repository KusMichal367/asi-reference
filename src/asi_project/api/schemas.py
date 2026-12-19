from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # numeryczne
    call_failure: int = Field(alias="Call Failure", strict=True, ge=0)
    subscription_length: int = Field(alias="Subscription Length", strict=True, ge=0)
    charge_amount: float = Field(alias="Charge Amount", strict=True, ge=0, allow_inf_nan=False)
    seconds_of_use: int = Field(alias="Seconds of Use", strict=True, ge=0)
    frequency_of_use: int = Field(alias="Frequency of use", strict=True, ge=0)
    frequency_of_sms: int = Field(alias="Frequency of SMS", strict=True, ge=0)
    distinct_called_numbers: int = Field(alias="Distinct Called Numbers", strict=True, ge=0)
    age: int = Field(alias="Age", strict=True, ge=0)

    # kategoryczne
    complains: int = Field(alias="Complains", strict=True)
    age_group: int = Field(alias="Age Group", strict=True)
    tariff_plan: int = Field(alias="Tariff Plan", strict=True)
    status: int = Field(alias="Status", strict=True)


class PredictResponse(BaseModel):
    prediction: Literal[0, 1]
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: str = Field(min_length=1)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str = Field(min_length=1)
    persistence: Literal["sql", "disabled"]
