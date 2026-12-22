# Obraz API (Sprint 4): FastAPI + model produkcyjny ze Sprintu 3, bez condy.
#
# Build (z katalogu głównego repozytorium, pakiet modelu w data/06_models/package):
#   docker build -f docker/api.Dockerfile -t asi-api:s4 .
# Cloud Run (S6) wymaga linux/amd64:
#   docker buildx build --platform=linux/amd64 -f docker/api.Dockerfile -t <obraz> .
#
# Konfiguracja (API_KEY, PERSISTENCE_MODE, DATABASE_URL) przychodzi z env przy `docker run`;
# w obrazie nie ma sekretów ani .env.

FROM python:3.11-slim

# LightGBM potrzebuje OpenMP (libgomp), którego nie ma w obrazie slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Zależności osobno od kodu, żeby zmiana kodu nie przebudowywała tej warstwy.
# Wersje bibliotek modelu muszą być takie jak w data/06_models/package/metadata.json
# (library_versions): numpy, pandas, scikit-learn z constraints.txt, AutoGluon 1.6.3.
COPY requirements/preflight-s4.txt constraints.txt /tmp/req/
RUN pip install -c /tmp/req/constraints.txt \
        -r /tmp/req/preflight-s4.txt \
        "autogluon.tabular[lightgbm]==1.6.3" \
        "pyyaml==6.0.2" \
    && rm -rf /tmp/req

COPY pyproject.toml project.yaml ./
COPY src/ src/
RUN pip install --no-deps .

# Model produkcyjny wbudowany w obraz (ADR-3): tag obrazu = konkretna wersja modelu.
COPY data/06_models/package/ data/06_models/package/

# Użytkownik bez uprawnień roota; /data to miejsce na wolumen z SQLite.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown app:app /data
USER app

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn asi_project.api.app:app --host 0.0.0.0 --port ${PORT}"]
