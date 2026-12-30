# Wyjaśnianie decyzji sieci neuronowych metodą CAV/TCAV w klasyfikacji syntetycznych obrazów histopatologicznych (Architektura V4.3)

Repozytorium badawcze do pracy dyplomowej magisterskiej realizowanej na Uniwersytecie Zielonogórskim:
- **Temat (PL):** *Opracowanie i ocena metod wyjaśniania decyzji sieci neuronowych opartych na pojęciach interpretowalnych w klasyfikacji obrazów histopatologicznych*
- **Temat (EN):** *Development and Evaluation of Neural Network Decision Explanation Methods Based on Interpretable Concepts for Histopathological Image Classification*
- **Promotor:** dr hab. inż. Marek Kowal, prof. UZ
- **Aktualny etap:** **Architektura V4.3** — kompletny, prowadzony menu potok badawczy obejmujący kontrolę pozytywną (Etap 1), audyt swoistości na 6 pojęciach (Etap 2A), testy odporności na pojedyncze i łączone zaburzenia obrazu (Etap 2B), detekcję skrótów decyzyjnych w planie kontrfaktycznym $2 \times 2$ (Etap 3) oraz analizę wieloziarnową (`mean ± std`).

---

## 1. Szybki start (bez wpisywania długich komend)

Projekt wyposażono w interaktywny przewodnik (`URUCHOM.bat` / `run_experiments.py`), który sam sprawdza wymagane dane oraz modele, wyjaśnia cel każdego kroku prostym językiem i chroni bazowe wyniki przed przypadkowym nadpisaniem.

### Uruchomienie w systemie Windows (najprostsze)
1. Kliknij dwukrotnie plik **`URUCHOM.bat`** w głównym katalogu projektu.
   *(Jeśli uruchamiasz projekt po raz pierwszy i nie masz jeszcze folderu `.venv`, skrypt sam zaproponuje automatyczne utworzenie środowiska wirtualnego i instalację bibliotek z `requirements.txt`).*
2. Wybierz numer scenariusza z menu `[1]`–`[7]` i zatwierdzaj podpowiadane kroki klawiszem `ENTER`.

### Uruchomienie z poziomu PyCharm lub terminala
Uruchom przyciskiem **Run** plik **`run_experiments.py`** albo wpisz w terminalu:
```powershell
python run_experiments.py
```

**Zalecana kolejność poznawania projektu:**
- Zacznij od opcji **`[1]` (Etap 1)** — zapewnia ona wygenerowanie czystego zbioru odniesienia (`datasets_v4/`) oraz wytrenowanego modelu bazowego (`models_v4/custom_cnn_v4_best.pth`).
- Następnie w dowolnej kolejności uruchamiaj **`[2]` (Audyt 6 pojęć)**, **`[3]` (Zaburzenia pojedyncze lub wszystkie naraz)**, **`[4]` (Skrót decyzyjny $2 \times 2$)**, **`[5]` (Test wieloziarnowy)** lub **`[6]` (Własny eksperyment „od A do Z”)**.

---

## 2. Mapa plików — za co odpowiada każdy program?

| Plik w repozytorium | Rola w projekcie | Co dokładnie robi? |
| :--- | :--- | :--- |
| **`URUCHOM.bat`** | **Skrót startowy (Windows)** | Ustawia kodowanie UTF-8, sprawdza/instaluje środowisko `.venv` i otwiera interaktywny przewodnik `run_experiments.py`. |
| **`run_experiments.py`** | **Przewodnik po badaniach** | Wyświetla opisy wszystkich eksperymentów, pilnuje spójności katalogów danych i modeli, uruchamia właściwe moduły z odpowiednimi flagami (wypisując każdą komendę na ekranie) i drukuje zbiorcze tabele wniosków. |
| **`generator_v4.py`** | **KROK 1 — Generator tkanek** | Dwuwarstwowy generator syntetycznych preparatów H&E (`128×128 px`). Tworzy obrazy klas (`train`/`val`/`test`) oraz zbiory pojęć (`concepts/`), liczy dokładne pokrycie jądrami maską binarną `LINE_8` i zapisuje `manifest_v4.json`. |
| **`model_v4.py`** | **Architektura sieci CNN** | Definiuje sieć `CustomHistologyCNN` (4 bloki splotowe bez `AdaptiveAvgPool2d`, spłaszczenie `Flatten = 4096` oraz głowa MLP `4096 → 32 → 2`). |
| **`train_v4.py`** | **KROK 2 — Trening / ocena CNN** | Trenuje nowy model CNN od zera (`--auto`) z izolacją wag i logów (`--model-name`) ALBO ocenia zamrożony model na nowym, trudniejszym zbiorze testowym bez ponownego uczenia (`--eval-only`). |
| **`cav_v4.py`** | **KROK 3 — Wyjaśnianie CAV/TCAV** | Zamraża sieć CNN, dopina po warstwie `Flatten` pojedynczy neuron liniowy uczony rozpoznawać badane pojęcie, wyznacza wrażliwość $\text{TCAV}_Q$, zgodność cosinusową $\cos$ z gradientem decyzji w `float64`, pułap podprzestrzeni $\cos_{\max}$ oraz test permutacyjny ($K = 100$). |
| **`config_v4.json`** | **Konfiguracja Etapu 1** | Czyste tło, proste okrągłe komórki różniące się wyłącznie promieniem (`3.5 px` vs `7.5 px`). |
| **`config_stage2_multiconcept.json`** | **Konfiguracja Etapu 2A** | Definicje 6 par pojęć interpretowalnych do audytu swoistości modelu bazowego. |
| **`config_stage3_shortcut.json`** | **Konfiguracja Etapu 3** | Trudniejsza morfologia (`4.5 px` vs `6.2 px`) ze sztucznym artefaktem skrótu w rogu obrazu (`corner_marker`, `95%` w klasie chorej). |

---

## 3. Opis merytoryczny eksperymentów — co badamy i jak zbudowany jest każdy etap?

### 3.1. Etap 1 (`[1]` w menu) — Czym jest „kontrola pozytywna” i dlaczego od niej zaczynamy?
W naukach eksperymentalnych **kontrola pozytywna** to test sprawdzający samą aparaturę pomiarową (tutaj: metodę wyjaśniania CAV/TCAV) w warunkach, w których **z góry znamy prawidłową odpowiedź**.
- **Budowa danych:** Generujemy syntetyczne obrazy na jednolitym różowym tle (eozyna) z fioletowymi okrągłymi jądrami (hematoksylina) rozmieszczonymi losowo procesem Poissona ($\lambda = 40$ komórek na obraz). Klasa zdrowa (`class_0_healthy`) zawiera wyłącznie małe jądra (średni promień `3.5 px`), a klasa chora (`class_1_tumor`) duże jądra (`7.5 px`). Brak szumu, plam i artefaktów. Osobno generujemy parę zbiorów pojęciowych: małe komórki (`3.0 px`) oraz duże komórki (`8.0 px`).
- **Budowa modelu i sondy:** Sieć `CustomHistologyCNN` uczy się odróżniać klasę zdrową od chorej (nie mając dostępu do zbioru pojęć). Następnie zamrażamy jej wagi, po warstwie `Flatten (4096D)` dopinamy pojedynczy neuron liniowy uczony odróżniać pojęcie małych i dużych komórek i sprawdzamy, czy przesunięcie cech obrazu w kierunku „dużych komórek” faktycznie zwiększa pewność diagnozy choroby.
- **Po co to robimy?** Skoro jedyną różnicą między klasami jest wielkość jąder, poprawnie działająca metoda XAI musi wykazać wysoką trafność neuronu pojęciowego, dodatni wpływ $\text{TCAV}_Q$ bliski `100%` oraz istotny statystycznie cosinus zgodności ($p < 0{,}05$ w teście permutacyjnym na 100 losowych przetasowaniach etykiet). Potwierdza to sprawność całego potoku przed przejściem do trudniejszych badań.

---

### 3.2. Etap 2A (`[2]` w menu) — Czym jest „audyt 6 pojęć” i jak działa?
W Etapie 1 badaliśmy tylko jedno pojęcie. Rodzi to naturalne pytanie krytyczne: **skąd wiemy, że metoda CAV nie zwraca wysokiego wyniku dla dowolnej zmiany na obrazie?**
- **Zasada działania audytu:** Bierzemy **ten sam, zamrożony model bazowy z Etapu 1** (niczego nie trenujemy od nowa!) i przepuszczamy przez niego 6 zupełnie różnych par pojęć wygenerowanych w osobnym katalogu `datasets_v4_stage2_multiconcept/`. W pojęciach kontrolnych wielkość jąder jest wyrównana (`5.5 px`), a zmienia się wyłącznie jedna cecha:
  1. **`concept_cell_size` (Kontrola pozytywna — wielkość jąder `3.0` vs `8.0 px`):** prawdziwa cecha, na której uczono model — punkt odniesienia.
  2. **`concept_cell_irregularity` (Kształt komórek — koła vs wydłużone elipsy):** półosie elipsy wynoszą $r \cdot s$ oraz $r / s$, co zachowuje **dokładnie to samo pole powierzchni pojedynczego jądra** ($\pi (r \cdot s)(r / s) = \pi r^2$), a więc identyczną ilość fioletowego barwnika na obrazie. Sprawdza, czy model nie myli wydłużenia kształtu z powiększeniem jądra.
  3. **`concept_cell_density` (Gęstość komórek — $\lambda = 20$ vs $\lambda = 75$ przy stałym promieniu `5.5 px`):** celowo wprowadzona **zmienna współzależna (zakłócająca)**. Większa liczba komórek zwiększa łączną powierzchnię fioletowego barwnika na obrazie dokładnie tak samo, jak większy promień jąder. Dodatni wynik dla tego pojęcia ujawnia ważną właściwość sieci CNN: model wspomaga decyzję globalnym udziałem fioletowych pikseli hematoksyliny.
  4. **`concept_stain_background_shift` (Przesunięcie odcienia barwienia H&E)**, **5. `concept_contrast_change` (Zmiana kontrastu)** oraz **6. `concept_gaussian_noise` (Szum Gaussa):** zakłócenia techniczne nieobecne podczas treningu modelu bazowego. Pokazują, czy niezaugmentowana sieć jest obojętna, czy przypadkowo wrażliwa na nieznane zmiany kolorymetryczne.

---

### 3.3. Etap 2B (`[3]` w menu) — Test odporności na zaburzenia (pojedyncze, łączone oraz wszystkie 4 naraz)
Ten etap bada, jak pogorszenie jakości preparatu wpływa na **trafność zamrożonego modelu z Etapu 1** oraz na **stabilność wyjaśnień CAV**.
- **Dostępne zaburzenia w przewodniku:**
  - pojedynczo: **szum Gaussa** (`gaussian_noise`), **rozmycie optyczne** (`gaussian_blur`), **zmiana kontrastu** (`contrast`) lub **przesunięcie barwienia H&E** (`stain_shift`),
  - **kombinacja wielu lub wszystkich 4 zaburzeń jednocześnie** na tym samym preparacie — nakładana kaskadowo w fizycznej kolejności powstawania obrazu mikroskopowego: `stain_shift` (chemia barwienia) $\to$ `contrast` (oświetlenie) $\to$ `gaussian_blur` (optyka obiektywu) $\to$ `gaussian_noise` (szum matrycy kamery),
  - **automatyczna seria porównawcza** — uruchamia po kolei każde z 4 zaburzeń oraz wariant ze wszystkimi 4 zaburzeniami naraz i zestawia wyniki we wspólnej tabeli.
- **Jak chronione są dane i model?** Dzięki odseparowanym strumieniom losowym (`STREAM_SCENE` i `STREAM_TILES`) komórki leżą w dokładnie tych samych miejscach co w zbiorze czystym, każdy zestaw trafia do osobnego katalogu `datasets_v4_<tag>/`, a sieć jest wyłącznie oceniana (`--eval-only`).
- **Dwa warianty analizy CAV dla każdego zaburzenia:**
  - *Wariant A (czyste pojęcia wzorcowe z `datasets_v4` + zaburzony zbiór testowy)* — mierzy **dryf reprezentacji** (czy wektor pojęcia wyznaczony na czystych wzorcach nadal działa, gdy obraz testowy jest zaszumiony).
  - *Wariant B (zaburzone pojęcia + zaburzony zbiór testowy)* — mierzy **separowalność w domenie zaburzonej** (czy po pokazaniu sondzie zaszumionych przykładów pojęcia nadal wykrywa ona wpływ wielkości jąder na decyzję sieci).

---

### 3.4. Etap 3 (`[4]` w menu) — Detekcja skrótu decyzyjnego (*Shortcut Learning*) i plan kontrfaktyczny $2 \times 2$
W diagnostyce obrazowej groźnym zjawiskiem jest tzw. efekt „Mądrego Hansa” (*shortcut learning*): jeśli preparaty chorych pacjentów mają drobny artefakt techniczny (np. znacznik skanera lub kreskę markera w rogu), sieć uczy się tego łatwego znacznika zamiast trudnej morfologii komórek.
- **Jak skonstruowano pułapkę skrótu?**
  1. Cechę biologiczną utrudniono: promienie jąder w klasie zdrowej (`4.5 ± 0.7 px`) i chorej (`6.2 ± 0.8 px`) częściowo się nakładają i mają lekką nieregularność (`0.15`).
  2. Do `95%` obrazów klasy chorej dodano w lewym górnym rogu mały ciemny kwadrat `14×14 px` (`corner_marker`), natomiast w klasie zdrowej nie ma go wcale (`0%`).
  3. Na takich danych trenujemy od zera **osobny model skrótowy** (`models_v4/custom_cnn_v4_shortcut.pth`), nie ruszając modelu z Etapu 1.
- **Behawioralny plan kontrfaktyczny $2 \times 2$ (dowód, czym naprawdę kieruje się sieć):**
  Generator tworzy trzy bliźniacze zbiory o identycznym układzie komórek, różniące się wyłącznie obecnością kwadratu w rogu:

  | Rzeczywista klasa tkanki | Zbiór czysty BEZ znacznika (`--no-shortcut`, 0%) | Zbiór z WYMUSZONYM znacznikiem (`--force-shortcut`, 100%) | Co udowadnia porównanie? |
  | :--- | :--- | :--- | :--- |
  | **Zdrowa (`class_0_healthy`)** | Punkt odniesienia (prawidłowo rozpoznane zdrowe) | **Test wystarczalności skrótu:** ile zdrowych tkanek model błędnie uzna za chore tylko przez doklejony znacznik? | Czy sam znacznik wystarcza do wywołania fałszywej diagnozy choroby. |
  | **Chora (`class_1_tumor`)** | **Test konieczności skrótu:** ile chorych tkanek model przeoczy (uzna za zdrowe), gdy zabierzemy im znacznik? | Punkt odniesienia (chore tkanki ze znacznikiem) | Czy po usunięciu znacznika model potrafi jeszcze rozpoznać chorobę po samych komórkach. |

- **Weryfikacja metodą CAV + kontrola krzyżowa:**
  Analiza CAV porównuje na modelu skrótowym wpływ trzech pojęć: biologicznego rozmiaru jąder (`shortcut_biological_cell_size`), artefaktu w rogu (`shortcut_artifact_corner_marker`) oraz nieistotnej zmiany kształtu (`shortcut_negative_control_irregularity`). Następnie wykonujemy **kontrolę krzyżową**: dokładnie te same 3 pojęcia badamy na uczciwym modelu z Etapu 1 (ocenianym na czystym zbiorze `datasets_v4_stage3_clean`). Silny, istotny wpływ `corner_marker` w modelu skrótowym przy wyniku losowym w modelu bazowym stanowi bezpośredni dowód skuteczności metody CAV w wykrywaniu skrótów decyzyjnych.

---

### 3.5. Test wieloziarnowy (`[5]` w menu) — Powtarzalność statystyczna dla 3–5 losowań `seed`
Pojedynczy przebieg uczenia maszynowego zależy od ziarna losowości (`seed = 42`). Aby wyniki w tabelach końcowych pracy dyplomowej były odporne na zarzut przypadkowego losowania:
- Program powtarza wybrany scenariusz (Etap 1 lub Etap 3) dla kilku niezależnych ziaren (np. `42, 43, 44`), za każdym razem tworząc odizolowany folder danych (`datasets_v4_*_seed<N>/`), trenując od zera osobny model (`custom_cnn_v4_*_seed<N>.pth`) i wykonując pełny test CAV.
- Po zakończeniu serii przewodnik automatycznie wylicza **średnią arytmetyczną oraz odchylenie standardowe (`mean ± std`)** dla skuteczności CNN, trafności sondy CAV, $\text{TCAV}_Q$ i cosinusa zgodności, zapisując gotowe zestawienie w `logs_v4/multiseed_summary_*_v4.json`.

---

### 3.6. Tryb własny (`[6]` w menu) — Jak bezpiecznie przeprowadzić własny eksperyment „od A do Z”?
Chcąc przetestować własne ustawienia (np. inną gęstość komórek $\lambda$, inne promienie jąder, własne kolory lub własną kombinację szumu), najlepiej wybrać w opcji `[6]` **Kreator „od A do Z” (ścieżka `[1]`)**:
1. **Krok A (Dane):** Otwiera 5-punktowe menu generatora (wciśnięcie `ENTER` zachowuje wartość domyślną) i zapisuje wygenerowane obrazy w nowym katalogu, nie nadpisując `datasets_v4/`.
2. **Krok B (Model):** Kreator automatycznie podchwytuje nazwę świeżo utworzonego katalogu i pyta, czy **wytrenować dla niego nowy, osobny model CNN** (właściwe, gdy zmieniono cechy klas), czy **zbadać na nim zamrożony model bazowy z Etapu 1** (właściwe, gdy dodano tylko nowe zaburzenie obrazu).
3. **Krok C (Wyjaśnienie CAV):** Kreator sam przekazuje właściwą parę *(Twój folder danych + Twój model)* do `cav_v4.py` i zapisuje wykresy pod wybraną etykietą.

---

## 4. Ręczna instalacja środowiska i ściągawka komend CLI (dla zaawansowanych)

### 4.1. Przygotowanie środowiska w terminalu (Python 3.11+ / opcjonalnie GPU CUDA `cu126`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# (Linux / macOS: source .venv/bin/activate)

pip install --upgrade pip
# Opcjonalnie dla kart NVIDIA z obsługą CUDA 12.6 (na samym CPU ten wiersz można pominąć):
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)

pip install -r requirements.txt
```

### 4.2. Równoważne wywołania wiersza poleceń (wykonywane pod spodem przez `run_experiments.py`)
```powershell
# Test kontrolny wymiarów sieci CNN:
python model_v4.py

# Etap 1 — Kontrola pozytywna:
python generator_v4.py --auto
python train_v4.py --auto
python cav_v4.py

# Etap 2A — Audyt 6 pojęć na zamrożonym modelu bazowym:
python generator_v4.py --config config_stage2_multiconcept.json --auto
python cav_v4.py --config config_stage2_multiconcept.json --tag stage2_6concepts

# Etap 2B — Pojedyncze zaburzenie (szum) oraz wszystkie 4 zaburzenia nałożone jednocześnie:
python generator_v4.py --auto --tile gaussian_noise:std=12.0 --out-dir datasets_v4_noise12 --apply-tiles-to-concepts
python train_v4.py --eval-only --datasets-dir datasets_v4_noise12 --tag noise_std12
python cav_v4.py --datasets-dir datasets_v4_noise12 --concepts-dir datasets_v4 --tag noise12_clean_concepts
python cav_v4.py --datasets-dir datasets_v4_noise12 --tag noise12_matched_concepts

python generator_v4.py --auto --tile stain_shift:dr=-15,dg=12,db=-15 --tile contrast:factor=0.8 --tile gaussian_blur:ksize=3 --tile gaussian_noise:std=10.0 --out-dir datasets_v4_all4 --apply-tiles-to-concepts
python train_v4.py --eval-only --datasets-dir datasets_v4_all4 --tag all4_combined
python cav_v4.py --datasets-dir datasets_v4_all4 --concepts-dir datasets_v4 --tag all4_clean_concepts
python cav_v4.py --datasets-dir datasets_v4_all4 --tag all4_matched_concepts

# Etap 3 — Skrót decyzyjny, plan kontrfaktyczny 2x2 i kontrola krzyżowa na modelu bazowym:
python generator_v4.py --config config_stage3_shortcut.json --auto
python generator_v4.py --config config_stage3_shortcut.json --auto --no-shortcut --out-dir datasets_v4_stage3_clean
python generator_v4.py --config config_stage3_shortcut.json --auto --force-shortcut --out-dir datasets_v4_stage3_artifact
python train_v4.py --config config_stage3_shortcut.json --auto
python train_v4.py --config config_stage3_shortcut.json --eval-only --datasets-dir datasets_v4_stage3_clean --tag shortcut_on_clean_counterfactual
python train_v4.py --config config_stage3_shortcut.json --eval-only --datasets-dir datasets_v4_stage3_artifact --tag shortcut_on_artifact_counterfactual
python cav_v4.py --config config_stage3_shortcut.json --tag stage3_shortcut
python cav_v4.py --config config_stage3_shortcut.json --checkpoint models_v4/custom_cnn_v4_best.pth --datasets-dir datasets_v4_stage3_clean --concepts-dir datasets_v4_stage3_shortcut --tag stage3_concepts_on_baseline
```

---

## 5. Podsumowanie architektury technicznej V4.3

| Element potoku | Rozwiązanie zastosowane w V4.3 | Uzasadnienie badawcze i inżynierskie |
| :--- | :--- | :--- |
| **Generator (`generator_v4.py`)** | Dwie warstwy (abstrakcyjny model RGB + renderer OpenCV), wspólny margines `14.0 px`, 3 strumienie `PCG64` i maska binarna `LINE_8`. | Wspólny margines zapobiega zdradzaniu wielkości jąder przez odległość od krawędzi obrazu; osobne strumienie losowe pozwalają dokładać szum i artefakty na identyczny układ komórek; maska `LINE_8` usuwa zawyżanie powierzchni małych jąder przez antyaliasing `LINE_AA`. |
| **Sieć CNN (`model_v4.py`)** | 4 bloki `Conv2d → BatchNorm2d → ReLU → MaxPool2d` (`32→64→128→64`), brak `AdaptiveAvgPool2d`, `Flatten (4096)` i głowa MLP (`4096→32→2`). | Zachowanie informacji przestrzennej w `Flatten (4096)` umożliwia zarówno wykrywanie cech lokalnych (np. znacznika w rogu), jak i jednoznaczne wpięcie liniowej sondy pojęciowej. |
| **Trening i ocena (`train_v4.py`)** | Wspólna normalizacja `[-1, 1]`, *Early Stopping*, `strict=True`, `validate_class_order` i izolacja logów per `--model-name`. | Chroni przed rozjazdem statystyk `BatchNorm2d`, cichą zamianą etykiet `ImageFolder` oraz nadpisaniem modelu bazowego podczas treningu modeli skrótowych i wieloziarnowych. |
| **Sonda XAI (`cav_v4.py`)** | 1 neuron liniowy (`Sigmoid`/`Tanh`, próg `0.5`), podział pojęć `80/20`, gradient różnicy logitów $\nabla_h (z_{c_1}-z_{c_0})$ w `float64`, SVD pułapu $\cos_{\max}$ (`32D`) i test permutacyjny $K=100$. | Różniczkowanie logitów zapobiega zanikaniu gradientu przy pewności bliskiej `1.0`; automatyczny odczyt definicji pojęć z `manifest_v4.json` wyklucza pomyłki konfiguracyjne; test permutacyjny weryfikuje istotność na realnej strukturze aktywacji. |

---

## 6. Zweryfikowane wyniki bazowe Etapu 1 (`seed = 42`, $\lambda = 40$)

| Nr | Wskaźnik na ekranie / w raporcie | Wynik (Etap 1) | Prosta interpretacja merytoryczna |
| :-: | :--- | :---: | :--- |
| **—** | **Skuteczność głównej sieci CNN (`test`)** | **`100.0%`** (`300/300`) | Sieć bez `AdaptiveAvgPool2d` bezbłędnie rozróżnia proste preparaty na czystym tle (`150/150` poprawnych w klasie `class_1_tumor`). |
| **1** | **Trafność neuronu CAV (walidacja 20%)** | **`100.0%`** (`40/40`) | Pojedynczy neuron po warstwie `Flatten` znajduje liniową granicę `0.5` rozdzielającą małe i duże jądra na nieznanych przykładach walidacyjnych. |
| **2** | **Aktywacja neuronu CAV na zbiorze `test`** | **`1.00` vs `0.00`** | Na głównym zbiorze testowym odpowiedź neuronu wynosi średnio `1.00` dla klasy chorej oraz `0.00` dla klasy zdrowej (próg `0.50`). |
| **3** | **Udział obrazów z dodatnim wpływem (`TCAV_Q`)** | **`100.0%`** (`150/150`) | Dla badanych obrazów klasy chorej przesunięcie reprezentacji w kierunku pojęcia „duże jądra” ($v_C$) zwiększa ocenę klasy chorobowej ($\nabla_h \Delta z \cdot v_C > 0$). |
| **4** | **Siła zgodności kierunkowej (`cos`) i test losowy** | **`+0.261`** (`p = 0.0099`) | Kierunek pojęcia jest statystycznie istotnie zgodny z kierunkiem decyzji sieci, podczas gdy dla $K = 100$ sond z pomieszanymi etykietami średni cosinus wynosi `+0.003`. |
| **5** | **Zgodność względem maksimum podprzestrzeni 32D** | **`57.5%`** (`cos_max = 0.454`) | Wobec przewężenia 4096-wymiarowej warstwy `Flatten` do 32-wymiarowej głowy MLP uzyskany cosinus osiąga `57.5%` maksymalnego pułapu geometrycznego dla tego wektora pojęcia. |

### Wykresy diagnostyczne generowane w katalogu `logs_v4/`
1. **`preview_v4.png`** — siatka podglądowa 2×2 prezentująca wygenerowane obrazy obu klas oraz przykłady ze zbiorów pojęciowych CAV.
   ![Podgląd preparatów V4](logs_v4/preview_v4.png)
2. **`learning_curves_v4.png`** — przebieg funkcji straty i dokładności (`train` vs `val`) wraz ze znacznikiem optymalnej epoki wybranej przez *Early Stopping*.
   ![Krzywe uczenia V4](logs_v4/learning_curves_v4.png)
3. **`cav_positive_control_cell_size_v4.png`** — rozdzielenie odpowiedzi pojedynczego neuronu CAV wokół progu `0.5` oraz zestawienie zgodności kierunkowej (`+0.261`) z histogramem 100 sond permutacyjnych.
   ![Analiza CAV V4](logs_v4/cav_positive_control_cell_size_v4.png)