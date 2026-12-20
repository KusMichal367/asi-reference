"""Persistence predykcji (Sprint 4): repository z trybami ``sql`` i ``disabled``."""

from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

PERSISTENCE_MODES = ("sql", "disabled")


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    prediction: Mapped[int] = mapped_column(Integer)
    probability: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(100))


class PredictionRepository(Protocol):
    mode: str

    def save(
        self, payload: dict[str, Any], prediction: int, probability: float, model_version: str
    ) -> None: ...


class SqlPredictionRepository:
    mode = "sql"

    def __init__(self, database_url: str) -> None:
        self.engine = create_engine(database_url)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def save(
        self, payload: dict[str, Any], prediction: int, probability: float, model_version: str
    ) -> None:
        record = PredictionRecord(
            created_at=datetime.now(UTC),
            payload=payload,
            prediction=int(prediction),
            probability=float(probability),
            model_version=model_version,
        )
        with self._session.begin() as session:
            session.add(record)

    def list_recent(self, limit: int = 10) -> list[PredictionRecord]:
        with Session(self.engine) as session:
            query = select(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit)
            return list(session.scalars(query))


class DisabledPredictionRepository:
    mode = "disabled"

    def save(
        self, payload: dict[str, Any], prediction: int, probability: float, model_version: str
    ) -> None:
        return None


def build_repository(mode: str, database_url: str | None = None) -> PredictionRepository:
    if mode == "disabled":
        return DisabledPredictionRepository()
    if mode == "sql":
        if not database_url:
            raise ValueError("Tryb persistence 'sql' wymaga DATABASE_URL")
        return SqlPredictionRepository(database_url)
    raise ValueError(f"Nieznany tryb persistence: {mode!r}; dozwolone: {PERSISTENCE_MODES}")
