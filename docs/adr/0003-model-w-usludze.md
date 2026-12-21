# ADR-3: Jak model trafia do usługi i obrazu

- **Status:** proponowany (szkic Sprintu 4; uzupełniany w S5 i S6)
- **Sprint:** S4 → S5 → S6
- **Autor:** Igor Bukowski
- **Recenzent:** _do uzupełnienia (inna osoba niż autor)_

## Kontekst

W Sprincie 3 wybraliśmy model produkcyjny: AutoGluon `good_quality_120s`
(`LightGBM_BAG_L1_FULL`), zapisany jako pakiet modelu (`model/` + `metadata.json`) i wysłany
do W&B jako `churn-model` z aliasem `production` (ADR-2).

W Sprincie 4 model działa jako usługa FastAPI w kontenerze, a w Sprincie 6 ma działać
w Cloud Run. Trzeba zdecydować, skąd usługa bierze pakiet modelu i jak obraz zapewnia
biblioteki zgodne z treningiem.

Ograniczenia:

- API wczytuje model raz przy starcie (`load_package` z `model_package.py`) z katalogu
  `MODEL_PACKAGE_DIR`; nie zna W&B ani sposobu treningu;
- wersje bibliotek w obrazie muszą być takie jak w `metadata.json` pakietu
  (`library_versions`: Python 3.11, AutoGluon 1.6.3, numpy 2.2.6, pandas 2.3.3,
  scikit-learn 1.7.2);
- Cloud Run nie ma prostego trwałego dysku, ma limit pamięci i zimne starty;
- w obrazie nie może być sekretów (`API_KEY`, `WANDB_API_KEY`).

## Rozważone opcje

1. **Pakiet wbudowany w obraz przy buildzie** — `COPY data/06_models/package/` w
   `docker/api.Dockerfile`; przed buildem pakiet `production` jest pobierany lokalnie.
2. **Pobranie z W&B przy starcie kontenera** — kontener przy starcie pobiera
   `churn-model:production` i dopiero wtedy wczytuje model.
3. **Pakiet montowany wolumenem** — obraz bez modelu, pakiet podawany z hosta przez `-v`.

## Decyzja

Wybieramy **opcję 1: pakiet modelu wbudowany w obraz API**. Obraz bazuje na
`python:3.11-slim` (bez condy), instaluje `autogluon.tabular[lightgbm]==1.6.3` z
`constraints.txt` i `preflight-s4.txt`, a konfigurację (`API_KEY`, `PERSISTENCE_MODE`,
`DATABASE_URL`) dostaje z env przy uruchomieniu. Tag obrazu odpowiada więc jednej, konkretnej
wersji modelu.

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar pakietu modelu | 0,61 MB | `metadata.json` (`artifact_size_mb`), ADR-2 |
| Rozmiar obrazu | 1,2 GB na dysku, 280 MB skompresowany | `docker images asi-api:s4` |
| Pamięć usługi po smoke'u | 172 MiB bez limitu; działa przy `--memory=128m` | `docker stats`, `docker/README.md` |
| Czas wczytania modelu | 1,65 s | `metadata.json` (`load_time_s`) |
| Smoke w kontenerze (`sql`, SQLite na wolumenie) | `SMOKE OK`, rekordy 0 → 5 w 5 uruchomieniach | `scripts/smoke_api.py` |

Uzasadnienie:

- Pakiet jest mały (0,61 MB), więc nie powiększa obrazu w zauważalny sposób; o rozmiarze
  obrazu decydują biblioteki (AutoGluon), które i tak muszą być w obrazie.
- Kontener startuje bez sieci i bez sekretu W&B. Nie ma ryzyka, że alias `production` zmieni się
  między buildem a startem i usługa po cichu zacznie serwować inny model.
- Wersja modelu jest widoczna w `/healthz` (`autogluon_good_quality_120s@b0c27c7`) i w każdej
  linii logu predykcji, a tag obrazu wskazuje, który model jest wdrożony.

## Odrzucone alternatywy

- **Opcja 2 (pobieranie z W&B przy starcie)** — wymaga `WANDB_API_KEY` w działającej usłudze
  (drugi sekret w Secret Managerze), dostępu do sieci i wydłuża zimny start Cloud Run o
  pobranie artefaktu. Dwa starty tego samego obrazu mogą dać różne modele, jeśli w międzyczasie
  przesunięto alias.
- **Opcja 3 (wolumen z pakietem)** — wygodne lokalnie, ale Cloud Run nie ma prostego trwałego
  dysku; obraz przestaje być samowystarczalny, a wersja modelu zależy od tego, co leży na hoście.

## Konsekwencje

- Zmiana modelu = nowy build i nowy tag obrazu. Przed buildem trzeba pobrać pakiet
  `production` do `data/06_models/package/` (W&B albo `scripts/package_model.py`).
- `.dockerignore` wpuszcza do kontekstu tylko `data/06_models/package/`; dane, `.env` i
  artefakty lokalne nie trafiają do obrazu.
- Obraz jest duży (1,2 GB) przez AutoGluon — świadomy koszt za F1 0,888 (ADR-2).
- Pamięć: lokalnie wystarcza 128 MiB, w Cloud Run (S6) ustawimy limit z zapasem i potwierdzimy
  go pomiarem na platformie.
- Ostrzeżenie AutoGluona `System mismatch (original=Windows, current=Linux)` przy starcie jest
  oczekiwane (model trenowany na Windows) i nie wpływa na predykcje.

**Do uzupełnienia w S5:** stan i persistence w systemie wielousługowym (Postgres w compose,
konfiguracja z `.env`).
**Do uzupełnienia w S6:** `API_KEY` z Secret Managera, tryb `disabled` w Cloud Run bez
zewnętrznej bazy, limit pamięci i zimny start na platformie.

## Historia

| Data | Zmiana |
|---|---|
| 2026-12-21 | utworzenie (szkic S4: model w obrazie) |
