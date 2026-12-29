# Wyjaśnianie decyzji sieci neuronowych metodą CAV/TCAV w klasyfikacji syntetycznych obrazów histopatologicznych (Architektura V4)

Repozytorium badawcze do pracy dyplomowej magisterskiej realizowanej na Uniwersytecie Zielonogórskim:
* **Temat (PL):** *Opracowanie i ocena metod wyjaśniania decyzji sieci neuronowych opartych na pojęciach interpretowalnych w klasyfikacji obrazów histopatologicznych*
* **Temat (EN):** *Development and Evaluation of Neural Network Decision Explanation Methods Based on Interpretable Concepts for Histopathological Image Classification*
* **Promotor:** dr hab. inż. Marek Kowal, prof. UZ
* **Aktualny etap:** `v4.0-stage1-baseline` — weryfikacja bazowego potoku badawczego (kontrola pozytywna na czystym tle bez szumu i artefaktów)

---

## 1. Stos technologiczny — czego użyliśmy i dlaczego?

Projekt zrealizowano w języku **Python 3.11+** z wykorzystaniem wydzielonego środowiska wirtualnego `.venv`. Dobór bibliotek oraz wzorców projektowych podporządkowano odtwarzalności obliczeń oraz separacji warstw kodu (*decoupling*):

| Narzędzie / Mechanizm | Rola w projekcie | Uzasadnienie badawcze i inżynierskie |
| :--- | :--- | :--- |
| **PyTorch & Torchvision** | Budowa i trening sieci `CustomHistologyCNN`, ekstrakcja aktywacji po `Flatten`, trening sondy CAV oraz różniczkowanie `autograd`. | Pełna kontrola nad dynamicznym grafem obliczeniowym pozwala odciąć głowę klasyfikatora po warstwie `Flatten(4096)` i obliczyć dokładne pochodne kierunkowe w precyzji `float64`. |
| **NumPy (`PCG64` / `SeedSequence`)** | Hierarchiczne generowanie liczb pseudolosowych dla rozkładu Poissona, promieni elips i szumów. | Niezależne strumienie losowe dla pojedynczego obrazu sprawiają, że włączenie szumu lub artefaktu nie przesuwa położeń wygenerowanych wcześniej komórek. |
| **OpenCV (`cv2`)** | Rasteryzacja elips z wygładzaniem krawędzi (`LINE_AA`) oraz zapis plików PNG. | Szybkie renderowanie macierzowe zamknięte wyłącznie w Warstwie 2 generatora (brak zależności OpenCV w abstrakcyjnym modelu sceny). |
| **scikit-learn** | Wyznaczanie macierzy pomyłek oraz metryk `precision`, `recall` i `F1-score`. | Standaryzowana weryfikacja jakości klasyfikatora na niezależnym zbiorze testowym. |
| **Matplotlib & Pillow** | Generowanie siatek podglądowych preparatów, krzywych uczenia oraz histogramów CAV. | Bezpośrednia wizualizacja separacji pojęć wokół progu `0.5` oraz rozkładu testu permutacyjnego. |
| **Wzorce: Strategia, Rejestr, Fabryka** | Dekoratory `@register_tile` oraz `@register_spatial` z dynamiczną fabryką obiektów. | Realizacja zasady *Open/Closed*: dodanie nowego kafelka zaburzeń wymaga wyłącznie dopisania klasy z dekoratorem i wpisu w `config_v4.json`, bez edycji pętli generatora. |

---

## 2. Struktura repozytorium i przepływ danych

```text
histopathology_xai_cav/
├── config_v4.json          # Deklaratywna konfiguracja całego eksperymentu (jedno źródło prawdy)
├── generator_v4.py         # KROK 1: Dwuwarstwowy generator obrazów i zbiorów pojęciowych CAV
├── model_v4.py             # Moduł architektury CustomHistologyCNN (bez AdaptiveAvgPool2d, Flatten 4096D)
├── train_v4.py             # KROK 2: Trening sieci CNN, Early Stopping i ewaluacja na zbiorze testowym
├── cav_v4.py               # KROK 3: Pojedynczy neuron CAV po Flatten, TCAV i test permutacyjny
├── requirements.txt        # Przenośna lista zależności Pythona
├── .gitignore              # Wykluczenie ciężkich plików binarnych (datasets_v4/, models_v4/, .venv/)
└── logs_v4/                # Lekkie raporty JSON/CSV oraz wykresy diagnostyczne PNG z eksperymentu
```

Przepływ eksperymentu jest ściśle trójstopniowy i nieinwazyjny (*post-hoc*):
1. `generator_v4.py` tworzy zbiory klasyfikacyjne (`train`, `val`, `test`) oraz pomocnicze zbiory pojęciowe (`concepts/`), zapisując pełny ślad parametrów w `datasets_v4/manifest_v4.json`.
2. `train_v4.py` uczy sieć `CustomHistologyCNN` **wyłącznie** na zbiorach `train`/`val` (sieć nie widzi zbiorów pojęciowych CAV), zamraża najlepsze wagi w `models_v4/custom_cnn_v4_best.pth` i ocenia model na zbiorze `test`.
3. `cav_v4.py` wczytuje zamrożony model, odcina go po warstwie `Flatten` ($\mathbb{R}^{4096}$), dopina pojedynczy neuron pojęciowy i bada wpływ pojęcia „duże jądra” na decyzje klasyfikatora.

---

## 3. Instrukcja uruchomienia krok po kroku

### A. Przygotowanie środowiska
```bash
python -m venv .venv
# Aktywacja w systemie Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Aktywacja w systemie Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```
*(Opcjonalnie dla kart NVIDIA GPU z obsługą CUDA 12.4 przed instalacją `requirements.txt` można zainstalować kompilację GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`).*

### B. Wariant 1 — Pełne, bezobsługowe odtworzenie eksperymentu bazowego (`seed = 42`)
Uruchamia cały potok bezpośrednio z pliku `config_v4.json` bez pytań w terminalu:
```bash
python generator_v4.py --auto
python train_v4.py
python cav_v4.py
```

### C. Wariant 2 — Uruchomienie interaktywne (wybór parametrów przed startem)
Uruchomienie generatora bez flag otwiera w konsoli menu pozwalające zmienić kolor tła i barwienia RGB, średnią gęstość komórek $\lambda$ w rozkładzie Poissona, promienie oraz spłaszczenie jąder, a także dołożyć kafelki szumu, kontrastu, przesunięcia barwy lub artefaktu skrótu (wciśnięcie `Enter` zachowuje wartość domyślną z `config_v4.json`, a zmieniona konfiguracja zapisuje się automatycznie w `datasets_v4/config_v4_used.json`):
```bash
python generator_v4.py
python train_v4.py
python cav_v4.py
```

### D. Przydatne flagi wiersza poleceń (CLI)
```bash
# Szybka zmiana gęstości Poissona (lambda) oraz dołożenie kafelka szumu Gaussa z CLI:
python generator_v4.py --lambda-density 60 --tile gaussian_noise:std=8.0

# Uruchomienie sondy CAV z funkcją aktywacji Tanh zamiast domyślnego Sigmoida:
python cav_v4.py --activation tanh
```
*(Pliku `model_v4.py` nie trzeba uruchamiać ręcznie — jest importowany automatycznie przez `train_v4.py` oraz `cav_v4.py`; jego bezpośrednie wywołanie `python model_v4.py` wykonuje jedynie szybki test kontrolny wymiarów tensorów).*

---

## 4. Opis architektury: jak działają klasy i metody oraz dlaczego je zastosowaliśmy?

### 4.1. Plik `config_v4.json` — deklaratywna definicja eksperymentu
Przechowuje w jednym miejscu ziarno losowości (`seed`), wymiary obrazu, wspólny margines brzegowy, kolory RGB eozyny i hematoksyliny, parametry rozkładu Poissona, definicje klas i par pojęciowych CAV oraz hiperparametry uczenia. Eliminuje parametry zaszyte na sztywno w kodzie (*magic numbers*) i ułatwia archiwizację kolejnych scenariuszy badawczych.

### 4.2. Plik `generator_v4.py` — dwuwarstwowy generator syntetycznych tkanek
Generator rozdzielono na dwie niezależne warstwy abstrakcji, co oddziela matematyczny opis sceny od operacji pikselowych:

* **Warstwa 1 — Abstrakcyjny model sceny w przestrzeni RGB (brak zależności od OpenCV):**
  * `NucleusSpec` *(dataclass)* — przechowuje współrzędne środka $(x, y)$, półosie elipsy (`axis_major`, `axis_minor`), kąt obrotu oraz kolor jądra w formacie RGB.
  * `TileSpec` *(dataclass)* — deklaratywny zapis nazwy kafelka efektu i słownika jego parametrów, przechowywany bezpośrednio wewnątrz modelu sceny (jedno źródło prawdy).
  * `SlideSceneModel` *(dataclass)* — kompletny, niezależny od biblioteki graficznej opis pojedynczego preparatu (wymiary, margines, kolor tła RGB, lista obiektów `NucleusSpec` oraz lista `TileSpec`).
  * `SceneModelBuilder.build_scene(rng_scene, tiles)` — losuje położenia oraz cechy morfologiczne komórek i zwraca gotowy obiekt `SlideSceneModel`.
  * `validate_shared_margin(gen_cfg)` — wyznacza i wymusza **jeden wspólny margines od krawędzi** (`global_margin_px = 14.0 px`) dla wszystkich klas i pojęć. *Dlaczego:* gdyby margines zależał od promienia jądra, duże jądra klasy chorej leżałyby dalej od brzegu obrazu niż małe jądra klasy zdrowej; po usunięciu `AdaptiveAvgPool2d` sieć widzi położenie pikselowe i mogłaby wykorzystać pusty pas przy krawędzi jako niezamierzony skrót przestrzenny.
* **Rozkład przestrzenny komórek:**
  * `SpatialStrategy` oraz `PoissonSpatialStrategy.sample_centers(...)` — realizuje jednorodny przestrzenny proces punktowy Poissona (*Complete Spatial Randomness*, CSR): liczebność komórek $N \sim \text{Poisson}(\lambda)$, a współrzędne środków losowane są jednostajnie w oknie wewnętrznym. *Dlaczego:* proces Poissona naturalnie odtwarza lokalne zagęszczenia i wolne przestrzenie międzykomórkowe, a oddzielenie parametru gęstości $\lambda$ od promienia jądra $r$ pozwala niezależnie badać komórkowość tkanki oraz wielkość pojedynczych jąder.
* **System kafelków (Rejestr i Fabryka):**
  * `ImageTile`, `@register_tile`, `create_tile(spec)` — jednolity interfejs modyfikacji obrazu RGB. W rejestrze zdefiniowano klasy: `GaussianNoiseTile` (szum Gaussa), `GaussianBlurTile` (rozmycie optyczne), `ContrastTile` (skalowanie kontrastu), `StainShiftTile` (przesunięcie wybarwienia RGB) oraz `CornerMarkerArtifactTile` (znacznik w rogu obrazu do badań nad *shortcut learning*). W Etapie 1 lista aktywnych kafelków jest pusta (czyste, jednolite tło).
* **Warstwa 2 — Rasteryzacja i izolacja strumieni losowych:**
  * `OpenCVSlideRenderer.render_rgb(scene, rng_tiles)` — rysuje elipsy z `SlideSceneModel` na czystym płótnie RGB, oblicza rzeczywiste pokrycie powierzchni obrazu jądrami (`clean_coverage`, przed nałożeniem szumu), a następnie przepuszcza obraz przez kafelki utworzone z `TILE_REGISTRY`. Konwersja `RGB -> BGR` następuje wyłącznie w funkcji `save_png_from_rgb` podczas fizycznego zapisu pliku `.png`.
  * `STREAM_SCENE`, `STREAM_GATE`, `STREAM_TILES` — trzy odseparowane strumienie generatora `PCG64` dla każdego obrazu (`[seed, strumień, zadanie, podzbiór, klasa, indeks]`). *Dlaczego:* włączenie kafelka szumu lub losowej bramki artefaktu nie narusza strumienia geometrii komórek, co pozwala wygenerować dokładnie ten sam preparat w wersji czystej oraz z artefaktem.

### 4.3. Plik `model_v4.py` — sieć `CustomHistologyCNN` bez globalnego uśredniania
* `CustomHistologyCNN` — 4 bloki ekstrakcji cech (`Conv2d 3×3, padding=1` $\to$ `BatchNorm2d` $\to$ `ReLU` $\to$ `MaxPool2d 2×2`) o liczbie kanałów `32 → 64 → 128 → 64`. Zgodnie z założeniami projektowymi z architektury **usunięto warstwę `AdaptiveAvgPool2d((1, 1))`**, zastępując ją bezpośrednim spłaszczeniem map cech `nn.Flatten` do wektora $h \in \mathbb{R}^{4096}$ ($64 \text{ kanały} \times 8 \times 8$), po którym następuje głowa klasyfikująca MLP (`Linear(4096, 32)` $\to$ `ReLU` $\to$ `Dropout(0.3)` $\to$ `Linear(32, 2)`). *Dlaczego:* zachowanie siatki przestrzennej $8 \times 8$ w warstwie `Flatten` pozwala badać zarówno cechy morfologiczne, jak i lokalne artefakty przestrzenne, które globalny pooling uśredniałby po całym obrazie.
* `extract_flatten(x)` — wykonuje przejście w przód wyłącznie do warstwy `Flatten` i zwraca wektor reprezentacji ukrytej $h \in \mathbb{R}^{4096}$ (miejsce wpięcia neuronu CAV).
* `forward_from_flatten(h)` — przekazuje wektor $h$ bezpośrednio do głowy MLP, zwracając surowe logity klas $(z_{c_0}, z_{c_1})$. Umożliwia dokładne obliczenie pochodnej decyzji sieci względem warstwy `Flatten`.
* `get_first_head_weight()` — udostępnia macierz wag $W_1 \in \mathbb{R}^{32 \times 4096}$ pierwszej warstwy głowy MLP do analizy podprzestrzeni gradientu.

### 4.4. Plik `train_v4.py` — deterministyczny trening i ocena klasyfikatora
* `set_seed(seed)` oraz `get_dataloaders(...)` — blokują ziarna generatorów `random`, `numpy`, `torch` i `cudnn` oraz stosują lokalny `torch.Generator` przy tasowaniu wsadów uczących.
* `run_epoch(...)` — realizuje pojedynczą epokę uczenia (optymalizator `Adam`, funkcja straty `CrossEntropyLoss`) lub walidacji.
* Mechanizm *Early Stopping* w `main()` — monitoruje stratę walidacyjną `val_loss` (z cierpliwością `patience = 5` po minimum `8` epokach) i zapisuje w pliku `.pth` wyłącznie zestaw wag o najniższej stracie walidacyjnej.
* `evaluate_test_set(...)` oraz `plot_learning_curves(...)` — przeprowadzają końcową weryfikację zamrożonego modelu na zbiorze `test` (`300` nieznanych obrazów) i zapisują raporty w `logs_v4/`.

### 4.5. Plik `cav_v4.py` — jednomodułowa sonda pojęciowa CAV i weryfikacja statystyczna
Realizuje nieinwazyjne wyjaśnianie *post-hoc* przy całkowicie zamrożonych wagach sieci CNN (`requires_grad = False`):

```text
obraz x ──► conv_blocks ──► Flatten ──► h (4096D) ─┬─► głowa MLP (4096→32→2) ──► logity z_0, z_1  [zamrożona sieć CNN]
                                                   └─► SingleNeuronCAVProbe  ──► p_CAV in (0, 1)  [uczony 1 neuron CAV]
```

* `SingleNeuronCAVProbe` — pojedynczy neuron liniowy $z_{\text{CAV}}(h) = w^\top h + b$ dopinany bezpośrednio po `Flatten`, wyposażony w funkcję aktywacji `Sigmoid` $\sigma(z)$ lub przeskalowany `Tanh` $\frac{1}{2}(\tanh(z) + 1) \equiv \sigma(2z)$. W obu wariantach próg decyzyjny $p_{\text{CAV}}(h) = 0{,}5$ odpowiada tej samej hiperpłaszczyźnie granicznej $w^\top h + b = 0$, a metoda `unit_cav()` zwraca znormalizowany wektor pojęcia $v_C = \frac{w}{\|w\|_2}$ prostopadły do tej granicy i skierowany w stronę pojęcia pozytywnego (duże jądra).
* `split_concept_tensors(...)` oraz `train_single_neuron_probe(...)` — dzielą deterministycznie zbiór pojęć w proporcji **80% trening (`160` obrazów) / 20% walidacja (`40` obrazów)** i uczą neuron optymalizatorem `AdamW`. *Dlaczego:* przy wymiarze $D = 4096$ większym od liczby próbek ($N = 200$) ocena na wydzielonym zbiorze walidacyjnym oraz na niezależnym zbiorze `test` chroni przed pozornym dopasowaniem wskutek przeuczenia sondy.
* `compute_filtered_gradients(...)` — filtruje obrazy testowe klasy docelowej do próbek poprawnie sklasyfikowanych przez CNN, a następnie wyznacza w podwójnej precyzji `float64` gradient różnicy logitów $\nabla_h \Delta z = \nabla_h (z_{c_1} - z_{c_0})$. *Dlaczego:* w bardzo pewnym klasyfikatorze ($P(c_1 \mid h) \approx 1$) pochodna funkcji Sigmoid/Softmax $\sigma(\Delta z)\sigma(-\Delta z)$ maleje do wartości rzędu $10^{-10}$, podczas gdy kierunek gradientu różnicy logitów $\nabla_h \Delta z$ jest identyczny geometrycznie i całkowicie odporny na numeryczne nasycenie.
* `train_permuted_label_probes(...)` — uczy równolegle $K = 100$ kontrolnych neuronów CAV na tych samych wektorach aktywacji $X_{\text{tr}}$, lecz z losowo przetasowanymi etykietami pojęcia, wyznaczając empiryczną wartość $p_{\text{perm}}$. *Dlaczego:* w przestrzeni o wymiarze $D = 4096$ porównanie z całkowicie losowymi wektorami jednostkowymi ($\sigma \approx 1/\sqrt{4096} \approx 0{,}0156$) daje sztucznie zawyżoną istotność nawet dla bardzo słabych korelacji; test permutacyjny uwzględnia rzeczywistą strukturę wariancji aktywacji $h$.
* `compute_head_rowspace_basis(model)` — za pomocą rozkładu SVD macierzy $W_1 \in \mathbb{R}^{32 \times 4096}$ oblicza ortonormalną bazę $32$-wymiarowej podprzestrzeni głowy MLP oraz teoretyczny pułap $\cos_{\max} = \|P_{\text{Row}(W_1)} v_C\|_2$ zapisywany w raporcie `cav_summary_v4.json`.

---

## 5. Jak czytać wyniki eksperymentu bazowego? (`seed = 42`, $\lambda = 40$)

Po uruchomieniu `cav_v4.py` konsola wyświetla 4 kluczowe wskaźniki (szczegółowe parametry algebraiczne trafiają do `logs_v4/cav_summary_v4.json`):

| Nr | Wskaźnik na ekranie / w raporcie | Wynik (Etap 1) | Prosta interpretacja merytoryczna |
| :-: | :--- | :---: | :--- |
| **—** | **Skuteczność głównej sieci CNN (`test`)** | **`100.0%`** (`300/300`) | Sieć bez `AdaptiveAvgPool2d` poprawnie rozróżnia syntetyczne preparaty na czystym tle (przy stosunku pokrycia jądrami `39.84%` vs `15.74%`, czyli `2.53×`). |
| **1** | **Trafność neuronu CAV (walidacja 20%)** | **`100.0%`** (`40/40`) | Pojedynczy neuron po warstwie `Flatten` bezbłędnie znajduje liniową granicę `0.5` oddzielającą małe i duże jądra na nowych przykładach. |
| **2** | **Aktywacja neuronu CAV na zbiorze `test`** | **`1.00` vs `0.00`** | Na głównym zbiorze testowym neuron CAV zwraca `1.00` dla obrazów klasy chorej (powyżej progu `0.50`) oraz `0.00` dla obrazów klasy zdrowej. |
| **3** | **Udział obrazów z dodatnim wpływem (`TCAV_Q`)** | **`100.0%`** (`150/150`) | Dla wszystkich badanych obrazów klasy chorej przesunięcie cech w kierunku pojęcia „duże jądra” ($v_C$) zwiększa ocenę klasy chorobowej ($\nabla_h \Delta z \cdot v_C > 0$). |
| **4** | **Siła zgodności kierunkowej (`cos`) i test losowy** | **`+0.304`** (`p = 0.0099`) | Kierunek pojęcia jest wyraźnie zgodny z kierunkiem decyzji sieci (osiąga `58.7%` teoretycznego maksimum `cos_max = 0.517` wynikającego z 32-neuronowego przewężenia głowy MLP), podczas gdy dla 100 prób z pomieszanymi etykietami wynosi średnio `+0.002 ± 0.014`. |

### Wykresy generowane w katalogu `logs_v4/`
1. **`preview_v4.png`** — siatka podglądowa 2×2 prezentująca wygenerowane obrazy obu klas oraz przykłady ze zbiorów pojęciowych CAV.
2. **`learning_curves_v4.png`** — przebieg funkcji straty i dokładności (`train` vs `val`) wraz ze znacznikiem optymalnej epoki wybranej przez *Early Stopping*.
3. **`cav_positive_control_cell_size_v4.png`** — dwupanelowe podsumowanie analizy XAI: lewy panel przedstawia rozdzielenie odpowiedzi pojedynczego neuronu CAV wokół progu `0.5` na zbiorze testowym, natomiast prawy panel zestawia zgodność kierunkową pojęcia dużych jąder (`+0.304`) z histogramem 100 sond wyuczonych na losowo pomieszanych etykietach.