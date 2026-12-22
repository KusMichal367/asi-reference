# Pre-flight GCP zespołu (Sprint 4)

- **Data:** 2026-12-21
- **Wykonał:** Igor Bukowski (konto studenckie `s31489@pjwstk.edu.pl`)
- **Projekt:** `asi-churn-s31489` (nazwa „ASI churn”)
- **Region:** `europe-central2` (Warszawa)
- **Konto rozliczeniowe:** „Konto rozliczeniowe na potrzeby edukacyjne” (`012F99-9A7F62-049304`)

Wpisane są tylko sprawdzenia faktycznie wykonane. Pozostałe są oznaczone jako niewykonane.

| # | Sprawdzenie | Polecenie | Wynik | Uwagi |
|---|---|---|---|---|
| 1 | Logowanie i konfiguracja CLI | `gcloud init`, `gcloud config list` | ✅ konto `s31489@pjwstk.edu.pl` aktywne | gcloud SDK 596.0.1 (winget); na Windows trzeba było dodać `…\Google\Cloud SDK\google-cloud-sdk\bin` do PATH |
| 2 | Utworzenie projektu | `gcloud projects create asi-churn-s31489 --name="ASI churn"` | ✅ projekt istnieje | konto miało tylko automatyczny „My First Project” bez billingu |
| 3 | Billing / kredyty | `gcloud billing projects link … --billing-account=012F99-9A7F62-049304` | ✅ `billingEnabled: true` | konto edukacyjne było dostępne, ale niepodpięte do żadnego projektu |
| 4 | Włączenie API | `gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com logging.googleapis.com` | ✅ wszystkie cztery włączone | |
| 5 | Uprawnienia IAM | `gcloud projects get-iam-policy …` | ✅ `roles/owner` | właściciel projektu, który sam założył |
| 6 | Viewer dla prowadzącej (warunkowe) | `gcloud projects add-iam-policy-binding … --role=roles/viewer` | ❌ nie udało się: `INVALID_ARGUMENT: User … does not exist` | podany adres prowadzącej nie jest kontem Google; nie jest DoD |
| 7 | Repozytorium Artifact Registry | `gcloud artifacts repositories create asi-repo --repository-format=docker --location=europe-central2` | ✅ `asi-repo` (DOCKER) istnieje | |
| 8 | Push obrazu `linux/amd64` | `gcloud auth configure-docker europe-central2-docker.pkg.dev`, `docker tag asi-api:s4 …`, `docker push europe-central2-docker.pkg.dev/asi-churn-s31489/asi-repo/asi-api:s4` | ✅ obraz API w rejestrze, digest `sha256:8c22ad7f…`, ok. 280 MB | architektura `amd64` (`docker image inspect`); obraz z `docker/api.Dockerfile` (2026-12-21) |
| 9 | Publiczny deploy Cloud Run | `gcloud run deploy hello --image=us-docker.pkg.dev/cloudrun/container/hello --region=europe-central2 --allow-unauthenticated` | ✅ usługa wdrożona, URL `https://hello-815917625605.europe-central2.run.app` | polityka organizacji nie blokuje `--allow-unauthenticated` |
| 10 | Ustawienia usługi (`--memory`, `--timeout`, …) | | ⬜ niewykonane | do sprawdzenia przy deployu w S6 |
| 11 | Sekret w Secret Manager | `gcloud secrets create asi-api-key-test --data-file=-`, `gcloud secrets versions access latest …` | ✅ utworzony i odczytany | sekret testowy, usunięty |
| 12 | Dostęp usługi Cloud Run do sekretu | `--set-secrets=API_KEY=…` | ⬜ niewykonane | do sprawdzenia w S6 |
| 13 | Odczyt logów | `gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="hello"' --limit=3` | ✅ logi usługi widoczne | |
| 14 | Budżet i alert | | ⬜ niewykonane | |
| 15 | Sprzątanie | `gcloud run services delete hello`, `gcloud secrets delete asi-api-key-test` | ✅ usługa i sekret testowy usunięte | `asi-repo` zostaje na obraz API |

## Wnioski dla Sprintów 5–6

- Konto studenckie ma dostęp do wszystkich usług wymaganych w CORE: Artifact Registry, Cloud Run (także dostęp publiczny), Secret Manager i Cloud Logging.
- Kredyty edukacyjne trzeba ręcznie podpiąć do projektu. Domyślny „My First Project” ich nie ma.
- Obraz API jest w `europe-central2-docker.pkg.dev/asi-churn-s31489/asi-repo/asi-api:s4`;
  kolejne wersje pushujemy tam z nowym tagiem.
- Do ustalenia w zespole: czy w S6 wdrażamy do tego projektu, czy do wspólnego projektu zespołu (wtedy trzeba nadać role pozostałym osobom).
