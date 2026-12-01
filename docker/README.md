# docker/ — obrazy kontenerów

> Scaffold do rozwijania w Sprintach 4 i 5. Dockerfile i Compose piszą zespoły.

| Plik | Sprint | Kontrakt |
|---|---|---|
| `docker/api.Dockerfile` | S4 | obraz API bez condy; wersje bibliotek modelu jak w treningu; port z `$PORT`; bez sekretów i adresów w obrazie |
| `.dockerignore` (katalog główny) | S4 | do obrazu nie trafiają dane, sekrety ani lokalne artefakty |
| `.env.example` (katalog główny) | S4, uzupełniany w S5 | nazwy zmiennych bez prawdziwych wartości |
| `docker/ui.Dockerfile` | S5 | obraz UI bez zależności ML |
| `docker-compose.yml` (katalog główny) | S5 | usługi `api`, `ui` i `db` (Postgres z nazwanym wolumenem), konfiguracja z `.env`, healthchecki |

Na potrzeby Cloud Run obraz API budujemy jako `linux/amd64` (pre-flight w S5, wdrożenie w S6).

## Sprint 4 — lokalna weryfikacja kontenera API

Po przygotowaniu `docker/api.Dockerfile` można zbudować obraz poleceniem:

```bash
docker build -f docker/api.Dockerfile -t asi-api:s4 .
```

Następnie zespół uruchamia kontener z `PORT`, konfiguracją `API_KEY`, trybem `sql`
i **wolumenem na bazę SQLite**. Ścieżka wolumenu i zmienna `DATABASE_URL` muszą
odpowiadać zaimplementowanej konfiguracji. Do obrazu nie kopiujcie `.env`,
sekretów, pełnych danych ani lokalnych artefaktów nieprzeznaczonych do wdrożenia.

Sprawdźcie wspólnym smoke testem `/healthz`, `/predict`, zapis rekordu i brak
publicznego dostępu do `/predict` bez tokenu. Powtórzcie uruchomienie z limitem
`docker run --memory ...`. Konkretny limit dobierzcie do waszego modelu i zanotujcie
wynik. **Pełny trening i pobieranie W&B nie są częścią smoke testu API.**

Obraz musi umieć wczytać wybrany model ze Sprintu 3, dlatego wersje bibliotek
modelowych muszą być zgodne z pakietem modelu; sam `preflight-s4.txt` nie wystarczy.

## Obraz API — jak uruchomić

Obraz zawiera kod `src/`, pakiet modelu z `data/06_models/package/` i zależności
w wersjach z `metadata.json` pakietu (Python 3.11, AutoGluon 1.6.3 z LightGBM, numpy 2.2.6,
pandas 2.3.3, scikit-learn 1.7.2). Konfiguracja i `API_KEY` przychodzą z env przy starcie.

1. Pakiet modelu musi leżeć w `data/06_models/package/` (pobrany z W&B
   `churn-model:production` albo zbudowany `scripts/package_model.py`).
2. Build:

   ```bash
   docker build -f docker/api.Dockerfile -t asi-api:s4 .
   ```

3. Uruchomienie w trybie `sql` z SQLite na wolumenie (`.env` z `API_KEY`, bez spacji wokół `=`):

   ```bash
   mkdir -p data/db
   docker run --rm -p 8080:8080 --env-file .env \
     -e PERSISTENCE_MODE=sql -e DATABASE_URL=sqlite:////data/predictions.sqlite \
     -v "$(pwd)/data/db:/data" asi-api:s4
   ```

   PowerShell: zamiast `$(pwd)` użyj `${PWD}`, a `\` na końcu linii zamień na `` ` ``.
   Plik bazy powstaje na hoście w `data/db/predictions.sqlite` i przetrwa usunięcie kontenera.

4. Smoke (w drugim terminalu):

   ```bash
   python scripts/smoke_api.py --base-url http://localhost:8080 --db-path data/db/predictions.sqlite
   ```

5. Test pamięci: ten sam `docker run` z `--memory=<limit>` (np. 512m, 384m, 256m),
   w drugim terminalu `docker stats --no-stream` po smoke'u. Za mały limit kończy się
   kodem 137 i `docker inspect <id> --format "{{.State.OOMKilled}}"` = `true`.

### Wyniki testu pamięci

Pomiar 2026-12-21, Docker Desktop na Windows (WSL2), obraz `asi-api:s4`, model
`autogluon_good_quality_120s@b0c27c7`, tryb `sql` z SQLite na wolumenie.

| Limit `--memory` | Start i `/healthz` | Smoke | `MEM USAGE` po smoke'u |
|---|---|---|---|
| brak (15,47 GiB) | ✅ | ✅ `SMOKE OK` | 172 MiB |
| 256m | ✅ | ✅ `SMOKE OK` | 171,7 MiB (67%) |
| 192m | ✅ | ✅ `SMOKE OK` | — |
| 160m | ✅ | ✅ `SMOKE OK` | — |
| 128m | ✅ | ✅ `SMOKE OK` | — |

Wniosek: usługa z wczytanym modelem mieści się w 128 MiB; bez limitu zajmuje ok. 172 MiB
(część to pamięć podręczna plików, którą jądro oddaje przy ciasnym limicie). Liczba rekordów
w SQLite rosła między kolejnymi uruchomieniami (0 → 5), więc baza na wolumenie przetrwała
usunięcie kontenerów.

Rozmiar obrazu (`docker images asi-api:s4`): 1,2 GB na dysku, 280 MB skompresowanej zawartości
(głównie AutoGluon z zależnościami). Pakiet modelu: 0,61 MB. Build od zera: ok. 2 min.
## Sprint 5 — wskazówki do Compose (bez gotowego rozwiązania)

Zespół sam przygotowuje `docker-compose.yml`, `docker/ui.Dockerfile` i `.env.example`.
W Compose mają działać usługi `api`, `ui`, `db` (PostgreSQL). Używajcie nazw usług
jako hostów w sieci Compose, a nie `localhost` do komunikacji między kontenerami.

- API: `DATABASE_URL` wskazuje host `db`; obraz API musi instalować sterownik
  `psycopg` z `requirements/preflight-s5.txt` lub równoważnie przypiętą wersję.
- UI: adres API wskazuje usługę `api`; obraz instaluje tylko `ui/requirements.txt`.
- DB: nazwany wolumen i healthcheck gotowości PostgreSQL; ustawienia z env.
- API: healthcheck `/healthz`; zależności startu Compose uwzględniają gotowość DB.
- Sekrety i hasła w lokalnym `.env`, a w repo wyłącznie `.env.example` bez sekretów.

Na lokalnym komputerze zespół uruchamia `docker compose up --build`, następnie
wspólny smoke API (w trybie `sql` z zapisem do PostgreSQL) i manualny UI check.
Po weryfikacji można użyć `docker compose down` (bez `-v`, jeśli dane mają zostać).

W CI referencyjnym sprawdzane są biblioteki UI i PostgreSQL, ale **nie jest
uruchamiany Docker Compose ani prawdziwa baza**. `docker compose config` w CI
jest OPTIONAL zgodnie z wymaganiami Sprintu 5.
