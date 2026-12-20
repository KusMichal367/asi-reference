from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_key: SecretStr = Field(min_length=1)
    persistence_mode: Literal["sql", "disabled"] = "disabled"
    database_url: str = Field(default="sqlite:///./data/predictions.sqlite", min_length=1)
    model_package_dir: Path = Path("data/06_models/package")


@lru_cache
def get_settings() -> Settings:
    return Settings()
