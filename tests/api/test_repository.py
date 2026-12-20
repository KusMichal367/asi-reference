import pytest

pytest.importorskip("sqlalchemy")

from asi_project.api.repository import (  # noqa: E402
    DisabledPredictionRepository,
    SqlPredictionRepository,
    build_repository,
)

PAYLOAD = {"Age": 30, "Complains": 0, "Tariff Plan": 1}


@pytest.fixture
def sql_repo(tmp_path):
    return build_repository("sql", f"sqlite:///{tmp_path / 'predictions.db'}")


def test_sql_mode_saves_prediction(sql_repo):
    sql_repo.save(PAYLOAD, prediction=1, probability=0.87, model_version="churn-model:v4")

    records = sql_repo.list_recent()
    assert len(records) == 1
    record = records[0]
    assert record.payload == PAYLOAD
    assert record.prediction == 1
    assert record.probability == pytest.approx(0.87)
    assert record.model_version == "churn-model:v4"
    assert record.created_at is not None


def test_each_prediciton_is_a_new_record(sql_repo):
    for probability in (0.1, 0.2, 0.3):
        sql_repo.save(PAYLOAD, prediction=0, probability=probability, model_version="v4")
    assert len(sql_repo.list_recent()) == 3


def test_database_survives_new_repository(tmp_path):
    url = f"sqlite:///{tmp_path / 'predictions.db'}"
    build_repository("sql", url).save(PAYLOAD, 1, 0.9, "v4")

    reopened = build_repository("sql", url)
    assert len(reopened.list_recent()) == 1


def test_disabled_mode_saves_nothing(tmp_path):
    repo = build_repository("disabled")

    repo.save(PAYLOAD, prediction=1, probability=0.87, model_version="v4")

    assert isinstance(repo, DisabledPredictionRepository)
    assert repo.mode == "disabled"
    assert list(tmp_path.iterdir()) == []


def test_factory_returns_sql_repository(sql_repo):
    assert isinstance(sql_repo, SqlPredictionRepository)
    assert sql_repo.mode == "sql"


def test_sql_mode_requires_database_url():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        build_repository("sql")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Nieznany tryb"):
        build_repository("postgres-ale-jeszcze-nie")
