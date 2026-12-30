# Wyjaśnianie decyzji sieci neuronowych metodą CAV/TCAV w klasyfikacji syntetycznych obrazów histopatologicznych (Architektura V4.3)

Repozytorium badawcze do pracy dyplomowej magisterskiej realizowanej na Uniwersytecie Zielonogórskim:
- **Temat (PL):** *Opracowanie i ocena metod wyjaśniania decyzji sieci neuronowych opartych na pojęciach interpretowalnych w klasyfikacji obrazów histopatologicznych*
- **Temat (EN):** *Development and Evaluation of Neural Network Decision Explanation Methods Based on Interpretable Concepts for Histopathological Image Classification*
- **Autor:** [Imię i Nazwisko]
- **Promotor:** dr hab. inż. Marek Kowal, prof. UZ
- **Zakres repozytorium:** **Pełna architektura rozwojowa V4.3** — sterowany interaktywnym przewodnikiem potok badawczy obejmujący kontrolę pozytywną (Etap 1), audyt swoistości na 6 pojęciach interpretowalnych (Etap 2A), testy odporności na pojedyncze i łączone zaburzenia obrazu (Etap 2B), detekcję skrótów decyzyjnych w planie kontrfaktycznym $2 \times 2$ (Etap 3) oraz analizę wieloziarnową (`mean ± std`).

---

## 1. Uruchomienie programu (krok po kroku z menu)

Projekt nie wymaga ręcznego wpisywania wieloargumentowych poleceń w terminalu. Całością steruje interaktywny przewodnik, który wyjaśnia cel każdego badania, pilnuje spójności katalogów danych oraz modeli i wyświetla zestawienia wyników.

### Sposób 1 — System Windows (dwukrotne kliknięcie)
1. Kliknij dwukrotnie plik **`URUCHOM.bat`** w głównym folderze projektu.
   *(Przy pierwszym uruchomieniu na komputerze bez środowiska `.venv` skrypt sam zaproponuje utworzenie wirtualnego środowiska i automatyczną instalację bibliotek z `requirements.txt`).*
2. Wybierz numer eksperymentu z menu **`[1]`–`[7]`** i zatwierdzaj kolejne kroki klawiszem `ENTER`.

### Sposób 2 — Środowisko PyCharm / Linux / macOS
Uruchom przyciskiem **Run** plik **`run_experiments.py`** (lub w aktywnym środowisku `.venv` wpisz krótko `python run_experiments.py`).

> **Opcjonalna akceleracja GPU NVIDIA (CUDA 12.6):** Automatyczna instalacja z `requirements.txt` pobiera standardową wersję CPU biblioteki PyTorch, wystarczającą do uruchomienia projektu na dowolnym komputerze. Aby przyspieszyć trening na karcie NVIDIA, wystarczy jednorazowo wykonać w aktywnym środowisku `.venv`:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`

---

## 2. Mapa plików w repozytorium

| Plik / Katalog | Rola w projekcie | Zakres działania |
| :--- | :--- | :--- |
| **`URUCHOM.bat`** | **Skrót startowy (Windows)** | Ustawia kodowanie UTF-8, sprawdza lub tworzy środowisko `.venv` i otwiera menu przewodnika. |
| **`run_experiments.py`** | **Przewodnik po badaniach** | Prowadzi przez opcje `[1]`–`[7]`, opisuje budowę każdego testu, wywołuje odpowiednie moduły z właściwymi ścieżkami i drukuje zbiorcze tabele wyników. |
| **`generator_v4.py`** | **Generator obrazów** | Dwuwarstwowy generator syntetycznych preparatów H&E (`128×128 px`). Tworzy zbiory klas (`train`, `val`, `test`) oraz pojęć (`concepts/`), wyznacza dokładne pokrycie jądrami maską binarną `LINE_8` i zapisuje `manifest_v4.json`. |
| **`model_v4.py`** | **Architektura sieci CNN** | Sieć `CustomHistologyCNN`: 4 bloki splotowe bez `AdaptiveAvgPool2d`, spłaszczenie `Flatten` do wektora $h \in \mathbb{R}^{4096}$ oraz głowa MLP (`4096 → 32 → 2`). |
| **`train_v4.py`** | **Trening i ewaluacja CNN** | Trenuje odizolowane modele CNN z *Early Stoppingiem* lub ocenia zamrożony model na nowych zbiorach testowych bez modyfikacji zapisanych wag. |
| **`cav_v4.py`** | **Wyjaśnianie CAV/TCAV** | Dopina po warstwie `Flatten` zamrożonej sieci pojedynczy neuron liniowy (`Sigmoid`/`Tanh`, próg `0.5`), oblicza $\text{TCAV}_Q$ i cosinus zgodności z różnicą logitów w `float64`, pułap $\cos_{\max}$ (SVD) oraz test permutacyjny ($K = 100$). |
| **`config_*.json`** | **Konfiguracje etapów** | Deklaratywne parametry dla Etapu 1 (`config_v4.json`), Etapu 2A (`config_stage2_multiconcept.json`) oraz Etapu 3 (`config_stage3_shortcut.json`). |
| **`logs_v4/`** | **Raporty i wykresy** | Lekkie podsumowania JSON/CSV oraz wykresy PNG (ciężkie foldery `datasets_*/`, `models_*/` i `.venv/` są wykluczone przez `.gitignore`). |

---

## 3. Co robią poszczególne opcje w menu przewodnika?

### Opcja `[1]` — Etap 1: Eksperyment bazowy („kontrola pozytywna” na prostych komórkach)
Weryfikuje poprawność metody wyjaśniającej w prostych warunkach, w których cecha różnicująca klasy jest z góry znana:
- **Dane:** Czyste różowe tło eozyny (`RGB: [245, 130, 195]`) z fioletowymi okrągłymi jądrami hematoksyliny (`RGB: [75, 25, 105]`) losowanymi jednorodnym procesem Poissona ($\lambda = 40$ komórek/obraz, wspólny margines `14.0 px`). Klasa zdrowa (`class_0_healthy`) ma małe jądra (`3.5 ± 0.5 px`), a klasa chora (`class_1_tumor`) duże jądra (`7.5 ± 0.8 px`). Osobno powstaje zbiór pojęcia wielkości komórek (`3.0 px` vs `8.0 px`).
- **Model i sonda CAV:** Sieć `CustomHistologyCNN` uczy się klasyfikacji bez dostępu do zbioru pojęć. Następnie przy zamrożonych wagach sieci pojedynczy neuron liniowy uczy się pojęcia wielkości jąder (`80% train / 20% val`), a zgodność jego wektora $v_C$ z gradientem decyzji sieci jest weryfikowana na tle 100 losowych permutacji etykiet.

### Opcja `[2]` — Etap 2A: Audyt swoistości na 6 pojęciach interpretowalnych
Sprawdza na **zamrożonym modelu z Etapu 1** (bez douczania sieci), czy metoda CAV reaguje selektywnie na cechy faktycznie używane przez klasyfikator. Badanych jest 6 par pojęć (w parach kontrolnych promień jest wyrównany do `5.5 px`):
1. **`concept_cell_size` (`3.0` vs `8.0 px`):** kontrola pozytywna — rzeczywista cecha różnicująca klasy.
2. **`concept_cell_irregularity` (koła vs elipsy `irregularity = 0.55`):** półosie $r \cdot s$ oraz $r / s$ zachowują stałe pole powierzchni jądra ($\pi (r \cdot s)(r / s) = \pi r^2$) i stałą ilość fioletowego barwnika — sprawdza, czy model odróżnia kształt od rozmiaru.
3. **`concept_cell_density` ($\lambda = 20$ vs $\lambda = 75$):** celowa zmienna współzależna — większa liczba komórek zwiększa łączną powierzchnię fioletu na obrazie podobnie jak większy promień jąder, pozwalając ocenić wrażliwość sieci na globalną ilość barwnika.
4. **`concept_stain_background_shift`**, **5. `concept_contrast_change`**, **6. `concept_gaussian_noise`:** zakłócenia kolorymetryczne i szumowe nieobecne podczas treningu modelu bazowego.

### Opcja `[3]` — Etap 2B: Odporność na zaburzenia jakości obrazu (pojedyncze i łączone)
Ocenia zachowanie zamrożonego modelu bazowego oraz stabilność wyjaśnień CAV po nałożeniu zakłóceń na ten sam układ komórek (odseparowane strumienie losowe `PCG64`, zapis do osobnych katalogów):
- Pozwala badać pojedyncze zaburzenia (**szum Gaussa**, **rozmycie optyczne**, **zmianę kontrastu**, **przesunięcie barwy H&E**), **dowolną kombinację lub wszystkie 4 zaburzenia naraz** (w fizycznej kolejności toru optycznego: barwa $\to$ kontrast $\to$ rozmycie $\to$ szum), albo uruchomić **automatyczną serię porównawczą** ze zbiorczą tabelą.
- Dla każdego zaburzenia automatycznie zestawia *Wariant A* (czyste pojęcia wzorcowe — pomiar dryfu reprezentacji) z *Wariantem B* (pojęcia z tym samym zaburzeniem — pomiar separowalności w trudnej domenie).

### Opcja `[4]` — Etap 3: Detekcja skrótu decyzyjnego (*Shortcut Learning*) i plan kontrfaktyczny $2 \times 2$
Symuluje zjawisko „Mądrego Hansa”: cecha biologiczna jest utrudniona (`4.5 ± 0.7 px` vs `6.2 ± 0.8 px`), a w `95%` obrazów klasy chorej w lewym górnym rogu pojawia się ciemny znacznik `14×14 px` (`corner_marker`, brak w klasie zdrowej). Przewodnik trenuje osobny model `custom_cnn_v4_shortcut.pth` i generuje trzy bliźniacze zbiory o identycznym rozmieszczeniu komórek:

| Rzeczywista klasa tkanki | Zbiór czysty BEZ znacznika (`0%`) | Zbiór z WYMUSZONYM znacznikiem we wszystkich obrazach | Co weryfikuje porównanie? |
| :--- | :--- | :--- | :--- |
| **Zdrowa (`class_0_healthy`)** | Odniesienie dla zdrowej tkanki bez artefaktu | **Test wystarczalności skrótu:** ile zdrowych tkanek model uzna za chore wyłącznie przez dodany znacznik | Czy sam artefakt wystarcza do wywołania fałszywie dodatniej diagnozy. |
| **Chora (`class_1_tumor`)** | **Test konieczności skrótu:** ile chorych tkanek model przeoczy po usunięciu znacznika | Odniesienie dla chorej tkanki ze znacznikiem | Czy bez obecności artefaktu model potrafi jeszcze rozpoznać chorobę po samych komórkach. |

Następnie przewodnik porównuje metodą CAV wpływ wielkości jąder, artefaktu `corner_marker` oraz kontroli negatywnej kształtu na modelu skrótowym i zestawia wynik z **kontrolą krzyżową** na modelu bazowym z Etapu 1 (który nie był uczony na obrazach ze znacznikiem).

### Opcje `[5]`, `[6]` i `[7]` — Powtarzalność wieloziarnowa, Tryb własny i Podgląd wyników
- **`[5]` Test wieloziarnowy:** powtarza wybrany eksperyment od zera dla kilku niezależnych ziaren losowości (np. `42, 43, 44`) i wylicza średnią oraz odchylenie standardowe (`mean ± std`) do tabel pracy magisterskiej.
- **`[6]` Tryb własny „od A do Z”:** prowadzi za rękę przez dobór własnych parametrów generatora, zapis do nowego folderu, trening nowego modelu lub ocenę modelu bazowego oraz analizę CAV.
- **`[7]` Podgląd stanu i wyników:** wyświetla listę zapisanych na dysku zbiorów, modeli `.pth` oraz raportów w `logs_v4/`.

---

## 4. Podsumowanie rozwiązań architektonicznych V4.3

| Moduł | Mechanizm w V4.3 | Uzasadnienie badawcze |
| :--- | :--- | :--- |
| **`generator_v4.py`** | Dwie warstwy (model sceny RGB + renderer OpenCV), wspólny margines `14.0 px`, 3 strumienie `PCG64` i maska binarna `LINE_8`. | Wspólny margines ogranicza ryzyko niezamierzonego skrótu brzegowego; osobne strumienie losowe pozwalają nakładać zaburzenia na ten sam układ komórek; maska `LINE_8` mierzy powierzchnię jąder bez obwódki antyaliasingu `LINE_AA`. |
| **`model_v4.py`** | 4 bloki `Conv2d → BatchNorm2d → ReLU → MaxPool2d` (`32→64→128→64`), brak `AdaptiveAvgPool2d`, `Flatten (4096)` i głowa MLP (`4096→32→2`). | Zachowanie informacji przestrzennej w warstwie `Flatten (4096)` umożliwia badanie zarówno wielkości struktur komórkowych, jak i lokalnych artefaktów brzegowych. |
| **`train_v4.py`** | Wspólna normalizacja `[-1, 1]`, *Early Stopping*, `strict=True`, walidacja kolejności klas i izolacja logów per model. | Chroni przed rozjazdem statystyk `BatchNorm2d`, zamianą etykiet w `ImageFolder` oraz nadpisywaniem modelu bazowego przez kolejne eksperymenty. |
| **`cav_v4.py`** | 1 neuron liniowy (`Sigmoid`/`Tanh`, próg `0.5`), podział `80/20`, gradient $\nabla_h (z_1-z_0)$ w `float64`, SVD pułapu $\cos_{\max}$ (`32D`) i test permutacyjny $K=100$. | Różniczkowanie logitów zapobiega nasyceniu gradientu przy wysokiej pewności klasyfikacji; odczyt par pojęć z `manifest_v4.json` utrzymuje spójność metadanych; test permutacyjny ocenia istotność na rzeczywistym rozkładzie aktywacji. |

---

## 5. Wyniki przebiegu odniesienia Etapu 1 (`seed = 42`, $\lambda = 40$)

Poniższa tabela dokumentuje wartości uzyskane dla pojedynczego przebiegu bazowego `config_v4.json` (`seed = 42`); dla innych ziaren losowości oraz w scenariuszach z zaburzeniami wartości metryk podlegają naturalnej zmienności ocenianej w opcji `[5]`:

| Nr | Wskaźnik w raporcie | Wynik (`seed = 42`) | Interpretacja w przebiegu odniesienia |
| :-: | :--- | :---: | :--- |
| **—** | **Skuteczność sieci CNN (`test`)** | **`100.0%`** (`300/300`) | Poprawna klasyfikacja badanych próbek obu klas na czystym tle (`150/150` w klasie `class_1_tumor`, odrzucono błędnych: `0`). |
| **1** | **Trafność neuronu CAV (walidacja 20%)** | **`100.0%`** (`40/40`) | Pojedynczy neuron po warstwie `Flatten` rozdzielił małe i duże jądra na wydzielonych próbkach walidacyjnych. |
| **2** | **Aktywacja neuronu CAV na zbiorze `test`** | **`1.00` vs `0.00`** | Średnia odpowiedź neuronu wyniosła `1.00` dla klasy docelowej oraz `0.00` dla klasy referencyjnej (próg `0.50`). |
| **3** | **Udział obrazów z dodatnim wpływem (`TCAV_Q`)** | **`100.0%`** (`150/150`) | Dla badanych obrazów klasy docelowej przesunięcie cech w kierunku pojęcia „duże jądra” ($v_C$) zwiększało różnicę logitów na korzyść klasy chorobowej. |
| **4** | **Zgodność kierunkowa (`cos`) i test losowy** | **`+0.261`** (`p = 0.0099`) | Dodatnia zgodność kierunku pojęcia z gradientem decyzji sieci względem 100 sond uczonych na przetasowanych etykietach (średnia tła `+0.003`). |
| **5** | **Udział względem maksimum podprzestrzeni 32D** | **`57.5%`** (`cos_max = 0.454`) | Stosunek uzyskanego cosinusa do górnego ograniczenia wynikającego z rzutowania 4096 cech na 32 neurony głowy MLP. |

### Wykresy diagnostyczne w katalogu `logs_v4/`
1. **`preview_v4.png`** — siatka podglądowa 2×2 prezentująca wygenerowane obrazy obu klas oraz przykłady ze zbiorów pojęciowych CAV.
   ![Podgląd preparatów V4](logs_v4/preview_v4.png)
2. **`learning_curves_v4.png`** — przebieg funkcji straty i dokładności (`train` vs `val`) wraz ze znacznikiem epoki wybranej przez *Early Stopping*.
   ![Krzywe uczenia V4](logs_v4/learning_curves_v4.png)
3. **`cav_positive_control_cell_size_v4.png`** — rozdzielenie odpowiedzi pojedynczego neuronu CAV wokół progu `0.5` oraz zestawienie zgodności kierunkowej (`+0.261`) z histogramem 100 sond permutacyjnych.
   ![Analiza CAV V4](logs_v4/cav_positive_control_cell_size_v4.png)