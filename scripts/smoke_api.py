"""Wspólny smoke test API (Sprint 4 → 6): ten sam skrypt na kontenerze, compose i Cloud Run.

Kroki:
  1. GET /healthz → 200, status ok, wersja modelu, tryb persistence;
  2. POST /predict bez tokenu i ze złym tokenem → 401;
  3. POST /predict z poprawnym tokenem → 200 i kontrakt odpowiedzi;
  4. persistence = sql → przybył dokładnie jeden rekord w tabeli ``predictions``
     (potrzebny --db-path do pliku SQLite z wolumenu);
     persistence = disabled → brak wymogu zapisu.

Token jest czytany ze zmiennej środowiskowej API_KEY (albo z pliku .env), nigdy z argumentu,
żeby nie trafił do historii poleceń. Skrypt używa tylko biblioteki standardowej.

Przykłady:
    python scripts/smoke_api.py --base-url http://localhost:8080 --db-path data/db/predictions.sqlite
    python scripts/smoke_api.py --base-url https://<usluga>.run.app
"""

import argparse
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Jeden rekord z data/01_raw/sample.csv (wyłącznie ALLOWED FEATURES, typy jak w kontrakcie API).
PAYLOAD: dict[str, int | float] = {
    "Call Failure": 25,
    "Subscription Length": 38,
    "Charge Amount": 3.0,
    "Seconds of Use": 15140,
    "Frequency of use": 225,
    "Frequency of SMS": 54,
    "Distinct Called Numbers": 32,
    "Age": 30,
    "Complains": 0,
    "Age Group": 3,
    "Tariff Plan": 1,
    "Status": 1,
}
PERSISTENCE_MODES = ("sql", "disabled")
TIMEOUT_S = 60


def read_api_key(env_file: Path) -> str | None:
    if os.environ.get("API_KEY"):
        return os.environ["API_KEY"]
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "API_KEY":
                return value.strip().strip("'\"")
    return None


def request(
    base_url: str, method: str, path: str, body: dict | None = None, api_key: str | None = None
) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if api_key is not None:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        return status, json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return status, raw.decode("utf-8", errors="replace")


def count_records(db_path: Path) -> int:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        return connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]


def check_health(body: Any) -> list[str]:
    if not isinstance(body, dict):
        return [f"/healthz: odpowiedź nie jest obiektem JSON: {body!r}"]
    problems = []
    if body.get("status") != "ok":
        problems.append(f"/healthz: status {body.get('status')!r} zamiast 'ok'")
    if not isinstance(body.get("model_version"), str) or not body["model_version"].strip():
        problems.append("/healthz: brak model_version")
    if body.get("persistence") not in PERSISTENCE_MODES:
        problems.append(f"/healthz: nieznany tryb persistence {body.get('persistence')!r}")
    return problems


def check_prediction(body: Any, model_version: str) -> list[str]:
    if not isinstance(body, dict):
        return [f"/predict: odpowiedź nie jest obiektem JSON: {body!r}"]
    problems = []
    if body.get("prediction") not in (0, 1):
        problems.append(f"/predict: prediction {body.get('prediction')!r} poza {{0, 1}}")
    probability = body.get("probability")
    if not isinstance(probability, int | float) or not 0 <= probability <= 1:
        problems.append(f"/predict: probability {probability!r} poza [0, 1]")
    if body.get("model_version") != model_version:
        problems.append(
            f"/predict: model_version {body.get('model_version')!r} "
            f"inna niż w /healthz ({model_version!r})"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--base-url", required=True, help="np. http://localhost:8080")
    parser.add_argument("--db-path", type=Path, help="plik SQLite z wolumenu (wymagany dla sql)")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="domyślnie .env")
    args = parser.parse_args(argv)
    base_url = args.base_url.rstrip("/")

    api_key = read_api_key(args.env_file)
    if not api_key:
        print("SMOKE FAILED: brak API_KEY w zmiennych środowiskowych i w pliku .env")
        return 1

    problems: list[str] = []

    status, health = request(base_url, "GET", "/healthz")
    print(f"GET /healthz -> {status} {health}")
    if status != 200:
        print(f"SMOKE FAILED: /healthz zwrócił {status}")
        return 1
    problems += check_health(health)
    if problems:
        print("SMOKE FAILED: " + "; ".join(problems))
        return 1
    model_version, persistence = health["model_version"], health["persistence"]

    for label, key in (("bez tokenu", None), ("zły token", api_key + "-wrong")):
        status, _ = request(base_url, "POST", "/predict", PAYLOAD, api_key=key)
        print(f"POST /predict ({label}) -> {status}")
        if status != 401:
            problems.append(f"/predict {label}: {status} zamiast 401")

    before = None
    if persistence == "sql":
        if args.db_path is None:
            problems.append("persistence = sql, ale nie podano --db-path")
        elif not args.db_path.is_file():
            problems.append(f"brak pliku bazy {args.db_path}")
        else:
            before = count_records(args.db_path)

    status, prediction = request(base_url, "POST", "/predict", PAYLOAD, api_key=api_key)
    print(f"POST /predict (poprawny token) -> {status} {prediction}")
    if status != 200:
        problems.append(f"/predict z poprawnym tokenem: {status} zamiast 200")
    else:
        problems += check_prediction(prediction, model_version)

    if persistence == "sql" and before is not None:
        after = count_records(args.db_path)
        print(f"rekordy w predictions: {before} -> {after}")
        if after != before + 1:
            problems.append(f"persistence = sql: oczekiwano {before + 1} rekordów, jest {after}")
    elif persistence == "disabled":
        print("persistence = disabled: zapis nie jest wymagany")

    if problems:
        print("SMOKE FAILED: " + "; ".join(problems))
        return 1
    print(f"SMOKE OK (model {model_version}, persistence {persistence})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
