# Wyjaśnianie decyzji sieci neuronowych metodą CAV/TCAV w klasyfikacji syntetycznych obrazów histopatologicznych (Architektura V4.3)

Repozytorium badawcze do pracy dyplomowej magisterskiej realizowanej na Uniwersytecie Zielonogórskim:
- **Temat (PL):** *Opracowanie i ocena metod wyjaśniania decyzji sieci neuronowych opartych na pojęciach interpretowalnych w klasyfikacji obrazów histopatologicznych*
- **Temat (EN):** *Development and Evaluation of Neural Network Decision Explanation Methods Based on Interpretable Concepts for Histopathological Image Classification*
- **Promotor:** dr hab. inż. Marek Kowal, prof. UZ
- **Aktualny etap:** **Architektura V4.3** — zweryfikowana kontrola pozytywna Etapu 1 (`v4.0-stage1-baseline`) oraz pełna gotowość potoku do Etapu 2 (audyt 6 pojęć i test odporności na szum) i Etapu 3 (plan kontrfaktyczny $2 \times 2$ dla detekcji skrótów decyzyjnych)

---

## 1. Co robią poszczególne programy i pliki?

Projekt rozdzielono na cztery niezależne moduły Pythona oraz trzy deklaratywne pliki konfiguracyjne JSON, zapewniając pełną separację generowania danych, treningu/ewaluacji modelu oraz nieinwazyjnej analizy pojęciowej (*post-hoc*):

| Plik w repozytorium | Rola w potoku badawczym | Co dokładnie robi? |
| :--- | :--- | :--- |
| **`generator_v4.py`** | **KROK 1 — Generator danych** | Dwuwarstwowy generator syntetycznych preparatów H&E. Tworzy zbiory klasyfikacyjne (`train`, `val`, `test`) oraz zbiory pojęciowe (`concepts/`), zapisując pełny ślad parametrów i dokładne pokrycie jądrami (maska binarna `LINE_8`) w `manifest_v4.json`. Obsługuje izolację katalogów (`--out-dir`), zaburzenia (`--tile`), ziarna losowości (`--seed`) oraz warianty kontrfaktyczne skrótów (`--no-shortcut`, `--force-shortcut`). |
| **`model_v4.py`** | **Definicja sieci CNN** | Moduł architektury `CustomHistologyCNN`: 4 bloki splotowe bez `AdaptiveAvgPool2d`, bezpośrednie spłaszczenie `Flatten` do wektora $h \in \mathbb{R}^{4096}$ oraz głowa klasyfikująca MLP (`4096 → 32 → 2`). Importowany automatycznie przez `train_v4.py` i `cav_v4.py`. |
| **`train_v4.py`** | **KROK 2 — Trening i ewaluacja CNN** | Dwutrybowy moduł klasyfikacji: (1) pełny trening od zera (`--auto`) z *Early Stoppingiem*, izolacją wag i logów (`--model-name`), zapisem `seed`, `hyperparameters` i `model_config` w checkpoincie/JSON; lub (2) bezpieczna ewaluacja zamrożonego modelu (`--eval-only --datasets-dir`) z zapisem metadanych pochodzenia wag (`checkpoint_seed`, `checkpoint_trained_on`). Weryfikuje kolejność klas między `ImageFolder`, JSON i plikiem `.pth`. |
| **`cav_v4.py`** | **KROK 3 — Wyjaśnianie XAI (CAV/TCAV)** | Wczytuje zamrożony model CNN, odcina go po warstwie `Flatten (4096D)` i dopina pojedynczy neuron liniowy (`Sigmoid`/`Tanh`, próg `0.5`). Automatycznie czyta definicje pojęć z `manifest_v4.json` katalogu `--concepts-dir`, wyznacza wrażliwość $\text{TCAV}_Q$, zgodność kierunkową $\cos$ z różnicą logitów w `float64`, pułap podprzestrzeni $\cos_{\max}$ oraz test permutacyjny ($K = 100$ sond na przetasowanych etykietach). |
| **`config_v4.json`** | **Konfiguracja Etapu 1** | Scenariusz bazowy (kontrola pozytywna): czyste tło, zróżnicowanie wielkości jąder (`3.5 px` vs `7.5 px`), jedna para pojęć wielkości komórek. |
| **`config_stage2_multiconcept.json`** | **Konfiguracja Etapu 2A** | Audyt 6 pojęć interpretowalnych na modelu bazowym (wielkość, nieregularność kształtu, gęstość $\lambda$, przesunięcie barwy, kontrast, szum Gaussa). |
| **`config_stage3_shortcut.json`** | **Konfiguracja Etapu 3** | Scenariusz *shortcut learning*: trudniejsza morfologia (`4.5 px` vs `6.2 px`) ze znacznikiem `corner_marker` (`95%` w klasie chorej) oraz 3 parami pojęć (cecha biologiczna, artefakt, kontrola negatywna). |
| **`logs_v4/`** | **Wyniki i wykresy** | Lekkie raporty JSON/CSV i wykresy diagnostyczne PNG (ciężkie katalogi `datasets_*/`, `models_*/` i `.venv/` są wykluczone w `.gitignore`). |

---

## 2. Przygotowanie środowiska (Python 3.11+ / CUDA `cu126`)

```powershell
# 1. Utworzenie i aktywacja środowiska wirtualnego (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# (Linux / macOS: source .venv/bin/activate)

# 2. Aktualizacja pip i instalacja PyTorch z obsługą GPU CUDA 12.6 (opcjonalnie dla kart NVIDIA)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# 3. Instalacja pozostałych zależności projektu
pip install -r requirements.txt
```
*(W środowisku bez karty GPU NVIDIA krok 2 można pominąć — `pip install -r requirements.txt` zainstaluje wersję CPU).*

---

## 3. Dokładna instrukcja uruchamiania poszczególnych testów

Wszystkie polecenia wykonuje się z głównego katalogu repozytorium (`histopathology_xai_cav`) w aktywnym środowisku `.venv`.

### Test 0 — Kontrola wymiarów architektury sieci (`model_v4.py`)
Weryfikuje kształty tensorów (`Flatten = [4, 4096]`, pierwsza warstwa głowy `W_1 = [32, 4096]`, wyjście `[4, 2]`).
```powershell
python model_v4.py
```

---

### Test 1 (Etap 1) — Kontrola pozytywna na prostych komórkach (`v4.0-stage1-baseline`)
**Cel:** weryfikacja pełnego potoku badawczego na czystym tle bez szumu i artefaktów przy znanej cesze różnicującej klasy (wielkość jąder komórkowych).

```powershell
# 1. Wygenerowanie bazowego zbioru danych i pojęć (datasets_v4/)
python generator_v4.py --auto

# 2. Trening modelu bazowego (models_v4/custom_cnn_v4_best.pth) i zapis logów w logs_v4/
python train_v4.py --auto

# 3. Analiza CAV/TCAV i test permutacyjny (K = 100)
python cav_v4.py

# (Opcjonalnie) Weryfikacja równoważności aktywacji Tanh przy tym samym progu 0.5:
python cav_v4.py --activation tanh --tag baseline_tanh
```
**Generowane artefakty:** `datasets_v4/manifest_v4.json`, `models_v4/custom_cnn_v4_best.pth`, `logs_v4/learning_curves_v4.png`, `logs_v4/training_history_v4.csv`, `logs_v4/training_summary_v4.json`, `logs_v4/cav_positive_control_cell_size_v4.png`, `logs_v4/cav_summary_v4.json`.

---

### Test 2A (Etap 2A) — Audyt 6 pojęć interpretowalnych na zamrożonym modelu bazowym
**Cel:** ocena swoistości CAV dla 6 pojęć (wielkość jąder, nieregularność kształtu przy zachowaniu pola elipsy $\pi(r\cdot s)(r/s)=\pi r^2$, gęstość Poissona $\lambda$ jako zmienna skorelowana z pokryciem barwnikiem, zmiana barwy, kontrast oraz szum Gaussa) przy zachowanym wspólnym marginesie `14.0 px` i zbiorze testowym identycznym z bazą.

```powershell
# 1. Wygenerowanie 6 par pojęć w osobnym katalogu (datasets_v4_stage2_multiconcept/)
python generator_v4.py --config config_stage2_multiconcept.json --auto

# 2. Ocena wszystkich 6 pojęć na zamrożonym modelu bazowym (definicje czytane z manifestu)
python cav_v4.py --config config_stage2_multiconcept.json --tag stage2_6concepts
```

---

### Test 2B (Etap 2B) — Odporność zamrożonego modelu na szum (dryf reprezentacji vs domena dopasowana)
**Cel:** ocena wpływu szumu Gaussa (`std = 12.0`, nałożonego na bitowo identyczne komórki z `seed = 42`) na skuteczność zamrożonego modelu bazowego oraz porównanie czystej sondy wzorcowej z sondą dopasowaną do domeny zaszumionej.

```powershell
# 1. Wygenerowanie zaszumionego zbioru w OSOBNYM katalogu (datasets_v4 pozostaje nietknięte)
python generator_v4.py --auto --tile gaussian_noise:std=12.0 --out-dir datasets_v4_noise12 --apply-tiles-to-concepts

# 2. Bezpieczna ewaluacja zamrożonego modelu bazowego (BEZ treningu i BEZ nadpisywania .pth)
python train_v4.py --eval-only --datasets-dir datasets_v4_noise12 --tag noise_std12

# 3A. Test dryfu reprezentacji: czyste pojęcia wzorcowe (datasets_v4) + zaszumiony test
python cav_v4.py --datasets-dir datasets_v4_noise12 --concepts-dir datasets_v4 --tag noise12_clean_concepts

# 3B. Test w domenie zaburzonej: zaszumione pojęcia + zaszumiony test
python cav_v4.py --datasets-dir datasets_v4_noise12 --tag noise12_matched_concepts
```
*(Analogicznie można badać rozmycie `--tile gaussian_blur:ksize=5`, kontrast `--tile contrast:factor=0.7` lub przesunięcie barwienia `--tile stain_shift:dr=-22,dg=18,db=-20`, kierując każdy wariant do osobnego `--out-dir`).*

---

### Test 3 (Etap 3) — Detekcja skrótu decyzyjnego (*Shortcut Learning*), plan kontrfaktyczny $2 \times 2$ i kontrola krzyżowa
**Cel:** sprawdzenie, czy model uczony na trudniejszej morfologii (`4.5 px` vs `6.2 px`) ze znacznikiem `corner_marker` (`95%` w klasie chorej) porzuca cechy komórkowe na rzecz skrótu oraz czy metoda CAV niezawodnie to wykrywa.

```powershell
# 1. Wygenerowanie TRZECH sparowanych zbiorów o identycznym rozmieszczeniu i wymiarach komórek:
#    a) Zbiór główny ze skorelowanym znacznikiem (95% w class_1_tumor)
python generator_v4.py --config config_stage3_shortcut.json --auto
#    b) Wariant kontrfaktyczny BEZ znacznika w obu klasach (test konieczności artefaktu)
python generator_v4.py --config config_stage3_shortcut.json --auto --no-shortcut --out-dir datasets_v4_stage3_clean
#    c) Wariant kontrfaktyczny ZE ZNACZNIKIEM w 100% obu klas (test wystarczalności artefaktu)
python generator_v4.py --config config_stage3_shortcut.json --auto --force-shortcut --out-dir datasets_v4_stage3_artifact

# 2. Trening odizolowanego modelu skrótowego (models_v4/custom_cnn_v4_shortcut.pth + osobne logi)
python train_v4.py --config config_stage3_shortcut.json --auto

# 3. Behawioralny test kontrfaktyczny 2x2 na zamrożonym modelu skrótowym:
#    a) Test konieczności (wiersz class_1_tumor: ile chorych tkanek bez znacznika uznano za zdrowe)
python train_v4.py --config config_stage3_shortcut.json --eval-only --datasets-dir datasets_v4_stage3_clean --tag shortcut_on_clean_counterfactual
#    b) Test wystarczalności (wiersz class_0_healthy: ile zdrowych tkanek ze znacznikiem uznano za chore)
python train_v4.py --config config_stage3_shortcut.json --eval-only --datasets-dir datasets_v4_stage3_artifact --tag shortcut_on_artifact_counterfactual

# 4. Analiza CAV modelu skrótowego (wielkość jąder vs znacznik corner_marker vs kontrola negatywna)
python cav_v4.py --config config_stage3_shortcut.json --tag stage3_shortcut

# 5. Kontrola krzyżowa (Sanity Check): te same 3 pojęcia Etapu 3 na MODELU BAZOWYM,
#    który nigdy nie widział znacznika (ocenianym na czystych obrazach ze swojego rozkładu)
python cav_v4.py --config config_stage3_shortcut.json --checkpoint models_v4/custom_cnn_v4_best.pth --datasets-dir datasets_v4_stage3_clean --concepts-dir datasets_v4_stage3_shortcut --tag stage3_concepts_on_baseline
```

---

### Test 4 (Opcjonalny) — Powtarzalność wieloziarnowa (3–5 seedów do tabel końcowych pracy)
Umożliwia wyznaczenie średniej i odchylenia standardowego (`mean ± std`) z wielu niezależnych uruchomień bez modyfikacji plików JSON:

```powershell
foreach ($s in 42, 43, 44) {
    python generator_v4.py --config config_stage3_shortcut.json --auto --seed $s --out-dir "datasets_v4_s3_seed$s"
    python train_v4.py --config config_stage3_shortcut.json --auto --seed $s --datasets-dir "datasets_v4_s3_seed$s" --model-name "custom_cnn_v4_s3_seed$s.pth"
    python cav_v4.py --config config_stage3_shortcut.json --seed $s --datasets-dir "datasets_v4_s3_seed$s" --checkpoint "models_v4/custom_cnn_v4_s3_seed$s.pth" --tag "stage3_seed$s"
}
```

### Uruchamianie interaktywne (przycisk Run w PyCharm)
- `python generator_v4.py` bez flag uruchamia 5-etapowe menu wyboru parametrów (barwy RGB, gęstość $\lambda$, morfologia, kafelki zaburzeń oraz osobny katalog wyjściowy).
- `python train_v4.py` bez flag automatycznie uruchamia trening przy braku pliku `.pth`, a gdy model już istnieje, otwiera wybór między bezpieczną ewaluacją **`[1]`** a nowym treningiem z osobną nazwą wag i opcjonalną kopią zapasową **`[2]`**.

---

## 4. Stos technologiczny i architektura klas

### 4.1. Wykorzystane narzędzia i wzorce projektowe
| Narzędzie / Mechanizm | Rola w projekcie | Uzasadnienie |
| :--- | :--- | :--- |
| **PyTorch & Torchvision** | Budowa i trening `CustomHistologyCNN`, ekstrakcja `Flatten(4096)`, sonda CAV i `autograd`. | Precyzyjna kontrola grafu obliczeniowego oraz pochodne kierunkowe różnicy logitów w `float64`. |
| **NumPy (`PCG64` / `SeedSequence`)** | Trzy odseparowane strumienie PRNG (`STREAM_SCENE`, `STREAM_GATE`, `STREAM_TILES`). | Zmiana szumu lub bramki artefaktu (`--no-shortcut` / `--force-shortcut`) zachowuje identyczne położenia i rozmiary komórek. |
| **OpenCV (`cv2`)** | Rasteryzacja elips (`LINE_AA`), równoległa binarna maska pokrycia (`LINE_8`) i zapis PNG. | Renderowanie zamknięte wyłącznie w Warstwie 2; maska `LINE_8` usuwa zawyżanie powierzchni małych jąder przez obwódkę antyaliasingu. |
| **scikit-learn** | Macierz pomyłek oraz metryki `precision`, `recall`, `F1-score`. | Standaryzowana ocena jakości klasyfikacji na zbiorach czystych, zaburzonych i kontrfaktycznych. |
| **Wzorce: Strategia, Rejestr, Fabryka** | Dekoratory `@register_tile` i `@register_spatial` z fabrykami obiektów. | Zasada *Open/Closed*: dodanie nowego zaburzenia lub rozkładu przestrzennego nie wymaga modyfikacji głównej pętli generatora. |

### 4.2. Kluczowe klasy i metody w poszczególnych modułach
- **`generator_v4.py`:**
  - *Warstwa 1 (model abstrakcyjny RGB):* `NucleusSpec`, `TileSpec`, `SlideSceneModel`, `SceneModelBuilder.build_scene(...)`, `validate_shared_margin(...)` (wspólny margines `14.0 px` eliminujący niezamierzony skrót brzegowy po usunięciu `AdaptiveAvgPool2d`), `PoissonSpatialStrategy` (CSR, $N \sim \text{Poisson}(\lambda)$).
  - *Rejestr kafelków (`TILE_REGISTRY`):* `GaussianNoiseTile`, `GaussianBlurTile`, `ContrastTile`, `StainShiftTile`, `CornerMarkerArtifactTile`.
  - *Warstwa 2 (renderer):* `OpenCVSlideRenderer.render_rgb(...)` — równoległe renderowanie `LINE_AA` oraz maski binarnej `LINE_8` (`coverage_exact_mean` obok `coverage_aa_footprint_mean`).
- **`model_v4.py`:**
  - `CustomHistologyCNN` — 4 bloki `Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)` (`32 → 64 → 128 → 64`) bez `AdaptiveAvgPool2d`, `nn.Flatten` ($D = 4096$) oraz głowa MLP (`4096 → 32 → 2`).
  - `extract_flatten(x)`, `forward_from_flatten(h)`, `get_first_head_weight()` ($W_1 \in \mathbb{R}^{32 \times 4096}$).
- **`train_v4.py`:**
  - `set_seed(seed)` i `get_transform(image_size)` — determinizm oraz wspólna normalizacja wejścia do $[-1, 1]$ współdzielona z `cav_v4.py`.
  - `validate_class_order(...)` — ścisła kontrola zgodności etykiet `ImageFolder` z konfiguracją JSON i checkpointem `.pth`.
  - `run_training_pipeline(...)` — trening z *Early Stopping*, izolacją logów per `--model-name` oraz pełnym zapisem `seed`, `hyperparameters` i `model_config` w raportach JSON i plikach `.pth`.
  - `run_eval_only_pipeline(...)` — wczytanie wag z `strict=True`, bez modyfikacji modelu bazowego, z rejestracją `checkpoint_seed`, `checkpoint_trained_on` i kontekstu zaburzeń w `eval_only_<tag>_v4.json`.
- **`cav_v4.py`:**
  ```text
  obraz x ──► conv_blocks ──► Flatten ──► h (4096D) ─┬─► głowa MLP (4096→32→2) ──► logity z_0, z_1  [zamrożona sieć CNN]
                                                     └─► SingleNeuronCAVProbe  ──► p_CAV in (0, 1)  [uczony 1 neuron CAV]
  ```
  - `resolve_concept_pairs(...)` — pobiera definicje par pojęć bezpośrednio z `manifest_v4.json` katalogu pojęć (`--concepts-dir`).
  - `SingleNeuronCAVProbe` — 1 neuron liniowy $w^\top h + b$ z aktywacją `Sigmoid` lub przeskalowanym `Tanh` (wspólna granica `0.5`, wektor jednostkowy $v_C = w / \|w\|_2$), uczony optymalizatorem `AdamW` przy podziale `80% train / 20% val`.
  - `compute_filtered_gradients(...)` — filtr poprawnie sklasyfikowanych próbek (z opcją `--include-misclassified`) oraz gradient różnicy logitów $\nabla_h (z_{c_1} - z_{c_0})$ w `float64`.
  - `train_permuted_label_probes(...)` ($K = 100$ sond permutacyjnych) oraz `compute_head_rowspace_basis(...)` (SVD macierzy $W_1$, pułap $\cos_{\max} = \|P_{\text{Row}(W_1)} v_C\|_2$).

---

## 5. Zweryfikowane wyniki bazowe Etapu 1 (`seed = 42`, $\lambda = 40$)

| Nr | Wskaźnik na ekranie / w raporcie | Wynik (Etap 1) | Prosta interpretacja merytoryczna |
| :-: | :--- | :---: | :--- |
| **—** | **Skuteczność głównej sieci CNN (`test`)** | **`100.0%`** (`300/300`) | Sieć bez `AdaptiveAvgPool2d` bezbłędnie klasyfikuje oba zbiory na czystym tle (`150/150` poprawnych w klasie `class_1_tumor`, odrzucono błędnych: `0`).* |
| **1** | **Trafność neuronu CAV (walidacja 20%)** | **`100.0%`** (`40/40`) | Pojedynczy neuron po warstwie `Flatten` znajduje liniową granicę `0.5` rozdzielającą małe i duże jądra na nieznanych przykładach walidacyjnych. |
| **2** | **Aktywacja neuronu CAV na zbiorze `test`** | **`1.00` vs `0.00`** | Na niezależnym zbiorze testowym odpowiedź neuronu wynosi średnio `1.00` dla klasy docelowej oraz `0.00` dla klasy referencyjnej (próg `0.50`). |
| **3** | **Udział obrazów z dodatnim wpływem (`TCAV_Q`)** | **`100.0%`** (`150/150`) | Dla wszystkich 150 obrazów klasy docelowej przesunięcie reprezentacji w kierunku pojęcia „duże jądra” ($v_C$) zwiększa ocenę klasy chorobowej ($\nabla_h \Delta z \cdot v_C > 0$). |
| **4** | **Siła zgodności kierunkowej (`cos`) i test losowy** | **`+0.261`** (`p = 0.0099`) | Kierunek pojęcia jest statystycznie istotnie zgodny z kierunkiem decyzji sieci, podczas gdy dla $K = 100$ sond z pomieszanymi etykietami średni cosinus wynosi `+0.003`. |
| **5** | **Zgodność względem maksimum podprzestrzeni 32D** | **`57.5%`** (`cos_max = 0.454`) | Wobec przewężenia 4096-wymiarowej warstwy `Flatten` do 32-wymiarowej głowy MLP uzyskany cosinus osiąga `57.5%` maksymalnego możliwego pułapu dla tego wektora pojęcia. |

*\*Uwaga metodologiczna dotycząca pokrycia obrazów jądrami: od wersji V4.1 podstawową miarą geometryczną jest dokładny udział powierzchni jąder wyznaczany na masce binarnej `cv2.LINE_8` bez półprzezroczystych krawędzi antyaliasingu (`coverage_exact_mean` w `manifest_v4.json`), natomiast ślad obejmujący obwódkę `cv2.LINE_AA` zapisywany jest pomocniczo jako `coverage_aa_footprint_mean`.*

### Wykresy diagnostyczne w katalogu `logs_v4/`
1. **`preview_v4.png`** — siatka podglądowa 2×2 prezentująca wygenerowane obrazy obu klas oraz przykłady ze zbiorów pojęciowych CAV.
   ![Podgląd preparatów V4](logs_v4/preview_v4.png)
2. **`learning_curves_v4.png`** — przebieg funkcji straty i dokładności (`train` vs `val`) wraz ze znacznikiem optymalnej epoki wybranej przez *Early Stopping*.
   ![Krzywe uczenia V4](logs_v4/learning_curves_v4.png)
3. **`cav_positive_control_cell_size_v4.png`** — rozdzielenie odpowiedzi pojedynczego neuronu CAV wokół progu `0.5` oraz zestawienie zgodności kierunkowej (`+0.261`) z histogramem 100 sond permutacyjnych.
   ![Analiza CAV V4](logs_v4/cav_positive_control_cell_size_v4.png)