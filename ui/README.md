# ui/ — interfejs użytkownika

> Scaffold Sprintu 5: implementacja Streamlit należy do zespołu.

`ui/requirements.txt` zawiera minimalne zależności **samego obrazu UI**.
Nie instalujcie tam Kedro, AutoGluona, sterownika PostgreSQL ani zależności modelu.
Model działa po stronie API, a UI jest wyłącznie klientem HTTP.

Kontrakt UI:

- Formularz odpowiada cechom oczekiwanym przez `POST /predict`.
- Wynik prezentuje etykietę i prawdopodobieństwo klasy pozytywnej.
- Adres API i token dostępu pochodzą ze zmiennych środowiskowych (nazwy ustala zespół).
- W sieci Compose UI wywołuje API po nazwie usługi `api`, nie `localhost`.
- Klucz API ma pozostać po stronie procesu serwera Streamlit; nie wyświetlajcie go w UI ani logach.
- UI nie importuje `asi_project`, modelu ani bibliotek ML.
- Manualny UI check: otwarcie strony, wypełnienie formularza, predykcja i wynik.
- Automatyczny smoke testuje API i zapis w PostgreSQL, nie interfejs Streamlit.

Zespół tworzy aplikację Streamlit i `docker/ui.Dockerfile` we własnym repozytorium.
W obrazie UI instalujcie tylko `ui/requirements.txt`.
