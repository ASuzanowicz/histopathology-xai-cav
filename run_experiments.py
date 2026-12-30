"""
run_experiments.py
Interaktywny przewodnik po eksperymentach badawczych XAI CAV/TCAV (Architektura V4.3).

Rola programu:
- Prowadzi krok po kroku przez wszystkie etapy pracy magisterskiej bez konieczności
  wpisywania długich poleceń w terminalu.
- Przed każdym eksperymentem wyświetla przystępny opis: co dokładnie badamy, dlaczego
  eksperyment ma taką konstrukcję, jakie dane i jaki model zostaną użyte.
- Automatycznie dba o spójność danych i modeli (chroni zbiór bazowy przed nadpisaniem,
  pilnuje obecności wytrenowanego modelu i drukuje czytelne wnioski z plików JSON).
- Zachowuje pełną przejrzystość naukową: przed każdym krokiem wypisuje dokładną komendę CLI
  przekazywaną do modułów generator_v4.py, train_v4.py, cav_v4.py oraz model_v4.py.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = sys.executable

BASELINE_MODEL_REL = os.path.join("models_v4", "custom_cnn_v4_best.pth")
SHORTCUT_MODEL_REL = os.path.join("models_v4", "custom_cnn_v4_shortcut.pth")


# =============================================================================
# 1. NARZĘDZIA KONSOLI, URUCHAMIANIE KROKÓW I KONTROLA WYMAGAŃ WSTĘPNYCH
# =============================================================================

def sep(char: str = "=", width: int = 88) -> None:
    print(char * width)


def abs_path(rel_path: str) -> str:
    return rel_path if os.path.isabs(rel_path) else os.path.join(BASE_DIR, rel_path)


def ask_text(prompt: str, default: str = "") -> str:
    hint = f" [domyślnie: {default}]" if default != "" else ""
    raw = input(f"  {prompt}{hint}: ").strip()
    return raw if raw else default


def ask_yes_no(prompt: str, default_yes: bool = True) -> bool:
    hint = "T/n, ENTER = Tak" if default_yes else "t/N, ENTER = Nie"
    raw = input(f"  {prompt} [{hint}]: ").strip().lower()
    if not raw:
        return default_yes
    return raw.startswith(("t", "y"))


def ask_float(prompt: str, default_val: float) -> float:
    while True:
        raw = input(f"  {prompt} [domyślnie: {default_val}]: ").strip()
        if not raw:
            return default_val
        try:
            return float(raw.replace(",", "."))
        except ValueError:
            print("    -> Podaj poprawną liczbę (np. 12.0).")


def ask_int(prompt: str, default_val: int) -> int:
    while True:
        raw = input(f"  {prompt} [domyślnie: {default_val}]: ").strip()
        if not raw:
            return default_val
        try:
            return int(raw)
        except ValueError:
            print("    -> Podaj liczbę całkowitą (np. 42).")


def pause_return() -> None:
    input("\nNaciśnij ENTER, aby wrócić do menu głównego...")


def print_box(title: str, lines: Sequence[str]) -> None:
    print()
    sep("=")
    print(f"  {title}")
    sep("-")
    for line in lines:
        print(f"  {line}")
    sep("=")


def run_step(title: str, script_name: str, args: Sequence[str] = (), allow_fail: bool = False) -> int:
    """Wywołuje podrzędny moduł Pythona w tym samym interpreterze i wyświetla jawną komendę."""
    script_path = abs_path(script_name)
    if not os.path.exists(script_path):
        print(f"\n[BŁĄD] Brak wymaganego pliku '{script_name}' w katalogu projektu.")
        return 1

    cmd = [PYTHON_EXE, script_path, *args]
    shown_cmd = " ".join(["python", script_name, *args])

    print(f"\n>>> {title}")
    print(f"    Wywoływana komenda: {shown_cmd}\n")

    res = subprocess.run(cmd, cwd=BASE_DIR)
    if res.returncode != 0 and not allow_fail:
        print(f"\n[UWAGA] Krok '{title}' zakończył się kodem {res.returncode}.")
    return res.returncode


def sync_baseline_preview() -> None:
    src = abs_path(os.path.join("datasets_v4", "preview_v4.png"))
    dst = abs_path(os.path.join("logs_v4", "preview_v4.png"))
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)


def load_json_safe(rel_or_abs: str) -> Any:
    p = abs_path(rel_or_abs)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def ensure_baseline_ready() -> bool:
    """
    Sprawdza, czy istnieją czyste dane bazowe (datasets_v4/) oraz wytrenowany model bazowy
    (models_v4/custom_cnn_v4_best.pth). Jeśli któregoś brakuje, oferuje ich automatyczne utworzenie.
    """
    has_data = os.path.isdir(abs_path(os.path.join("datasets_v4", "classification", "test"))) and os.path.isdir(
        abs_path(os.path.join("datasets_v4", "concepts"))
    )
    has_model = os.path.exists(abs_path(BASELINE_MODEL_REL))

    if has_data and has_model:
        return True

    print("\n[WYMAGANY KROK WSTĘPNY]")
    if not has_data:
        print("  - Brakuje czystego zbioru bazowego w katalogu 'datasets_v4/'.")
    if not has_model:
        print(f"  - Brakuje wytrenowanego modelu bazowego '{BASELINE_MODEL_REL}'.")
    print("  Ten eksperyment korzysta z zamrożonego modelu z Etapu 1 jako punktu odniesienia.")

    if not ask_yes_no("Czy przygotować teraz automatycznie dane i model bazowy Etapu 1?", default_yes=True):
        return False

    if not has_data:
        if run_step("Przygotowanie bazy (1/2) — Generowanie czystych obrazów (seed=42)", "generator_v4.py", ["--auto"]) != 0:
            return False
        sync_baseline_preview()
    if not has_model:
        if run_step("Przygotowanie bazy (2/2) — Trening modelu bazowego CNN", "train_v4.py", ["--auto"]) != 0:
            return False

    return os.path.exists(abs_path(BASELINE_MODEL_REL))


# =============================================================================
# 2. ETAP 1 — KONTROLA POZYTYWNA (PROSTE KOMÓRKI NA CZYSTYM TLE)
# =============================================================================

def scenario_stage1_baseline() -> None:
    print_box(
        "ETAP 1 — EKSPERYMENT BAZOWY („KONTROLA POZYTYWNA” NA PROSTYCH KOMÓRKACH)",
        [
            "Co oznacza nazwa „kontrola pozytywna”?",
            "  W badaniach eksperymentalnych kontrola pozytywna to test sprawdzający, czy nasze",
            "  narzędzie pomiarowe (metoda wyjaśniania CAV/TCAV) działa poprawnie w najprostszej",
            "  sytuacji, w której z góry znamy prawidłową odpowiedź.",
            "",
            "Jak jest zbudowany ten eksperyment?",
            "  1. DANE (generator_v4.py): Tworzymy syntetyczne obrazy 128x128 px na czystym różowym",
            "     tle (bez szumu i bez artefaktów). Klasa zdrowa ma małe okrągłe jądra (śr. 3.5 px),",
            "     a klasa chora duże okrągłe jądra (śr. 7.5 px). Rozmieszczenie losuje proces Poissona.",
            "     Osobno tworzymy zbiór pomocniczy pojęcia: małe jądra (3.0 px) vs duże jądra (8.0 px).",
            "  2. MODEL (train_v4.py): Trenujemy sieć CustomHistologyCNN (4 bloki splotowe, brak",
            "     uśredniania GAP, wektor cech Flatten = 4096). Sieć NIE widzi zbioru pojęć CAV.",
            "  3. WYJAŚNIANIE (cav_v4.py): Zamrażamy wagi sieci CNN i po warstwie Flatten dopinamy",
            "     pojedynczy neuron liniowy uczony odróżniać pojęcie małych i dużych jąder. Następnie",
            "     sprawdzamy, czy kierunek tego pojęcia zgadza się z gradientem decyzji sieci CNN",
            "     i porównujemy wynik ze 100 próbami na losowo pomieszanych etykietach (test permutacyjny).",
        ],
    )

    has_model = os.path.exists(abs_path(BASELINE_MODEL_REL))
    has_data = os.path.isdir(abs_path(os.path.join("datasets_v4", "classification", "test")))

    print("\n  Dostępne tryby uruchomienia Etapu 1:")
    if has_model and has_data:
        print("    [1] Szybkie sprawdzenie gotowego modelu bazowego (BEZ ponownego treningu: ewaluacja + CAV) [ZALECANE]")
        print("    [2] Pełne odtworzenie Etapu 1 od zera (nowe generowanie obrazów -> trening CNN -> analiza CAV)")
        print("    [3] Porównanie dwóch funkcji aktywacji neuronu CAV: SIGMOID vs TANH (na tym samym progu 0.5)")
        default_ch = "1"
    else:
        print("    [1] Pełne uruchomienie Etapu 1 od zera (generowanie obrazów -> trening CNN -> analiza CAV) [ZALECANE]")
        default_ch = "1"
    print("    [0] Powrót do menu głównego")

    ch = ask_text("Wybierz wariant", default=default_ch)
    if ch == "0":
        return

    if (not (has_model and has_data) and ch == "1") or (has_model and has_data and ch == "2"):
        if has_model and not ask_yes_no(
            "Model bazowy już istnieje na dysku. Czy przetrenować go od nowa (z tym samym seed=42)?",
            default_yes=False,
        ):
            return
        if run_step("Krok 1/3 — Generowanie prostych preparatów i zbioru pojęć (datasets_v4/)", "generator_v4.py", ["--auto"]) != 0:
            return
        sync_baseline_preview()
        if run_step("Krok 2/3 — Trening sieci CustomHistologyCNN od zera", "train_v4.py", ["--auto"]) != 0:
            return
        run_step("Krok 3/3 — Analiza wyjaśnialności CAV/TCAV + test permutacyjny (K=100)", "cav_v4.py")
        print("\n[ZAKOŃCZONO] Model zapisano w models_v4/, a wykresy i raporty w logs_v4/.")

    elif has_model and has_data and ch == "1":
        if run_step(
            "Krok 1/2 — Ocena zamrożonego modelu bazowego na zbiorze testowym (bez nadpisywania wag)",
            "train_v4.py",
            ["--eval-only", "--tag", "baseline_check"],
        ) != 0:
            return
        run_step("Krok 2/2 — Analiza wyjaśnialności CAV/TCAV na zamrożonym modelu", "cav_v4.py")

    elif has_model and has_data and ch == "3":
        run_step("Krok 1/2 — Sonda CAV z funkcją aktywacji SIGMOID", "cav_v4.py", ["--activation", "sigmoid"])
        run_step(
            "Krok 2/2 — Sonda CAV z funkcją aktywacji TANH (weryfikacja tej samej granicy w^T h + b = 0)",
            "cav_v4.py",
            ["--activation", "tanh", "--tag", "baseline_tanh"],
        )
    else:
        print("  Niepoprawny wybór.")


# =============================================================================
# 3. ETAP 2A — AUDYT SWOISTOŚCI NA 6 POJĘCIACH INTERPRETOWALNYCH
# =============================================================================

def print_stage2a_summary() -> None:
    data = load_json_safe(os.path.join("logs_v4", "cav_summary_stage2_6concepts_v4.json"))
    if not data:
        return

    role_pl = {
        "positive_control": "Cecha prawdziwa (rozmiar)",
        "morphology_distractor": "Kształt (stałe pole elipsy)",
        "correlated_area_confounder": "Gęstość (ilość fioletu)",
        "nuisance_color_shift": "Zakłócenie: zmiana barwy",
        "nuisance_contrast": "Zakłócenie: kontrast",
        "nuisance_noise": "Zakłócenie: szum Gaussa",
    }

    print("\n" + "=" * 98)
    print(" ZBIORCZA TABELA AUDYTU 6 POJĘĆ NA ZAMROŻONYM MODELU BAZOWYM (ETAP 2A)")
    print("-" * 98)
    print(f" {'Pojęcie':32s} | {'Rola w badaniu':27s} | {'ValAcc':6s} | {'TCAV_Q':6s} | {'cos':7s} | {'p_perm':6s}")
    print("-" * 98)
    for row in data:
        p_val = row["permutation_null_control"]["empirical_p_value_two_sided"]
        sig = "*" if p_val < 0.05 else " "
        r_desc = role_pl.get(row.get("role", ""), row.get("role", ""))
        print(
            f" {row['pair_name']:32s} | {r_desc:27s} | "
            f"{row['probe_val_acc_pct']:5.1f}% | {row['tcav_q_from_logit_diff_pct']:5.1f}% | "
            f"{row['mean_cos_grad_delta_vc']:+7.3f} | {p_val:.4f}{sig}"
        )
    print("-" * 98)
    print(" (* p_perm < 0.05 oznacza statystycznie istotną zgodność kierunku pojęcia z gradientem decyzji CNN)")
    print("=" * 98)


def scenario_stage2a_multiconcept() -> None:
    print_box(
        "ETAP 2A — AUDYT 6 POJĘĆ INTERPRETOWALNYCH („CZY METODA CAV NIE ZMYŚLA?”)",
        [
            "Czym jest ten audyt i jak działa?",
            "  W Etapie 1 sprawdziliśmy tylko jedno pojęcie (wielkość jąder). Audyt odpowiada na",
            "  kluczowe pytanie: czy metoda CAV wskazuje wyłącznie cechy faktycznie używane przez",
            "  model, czy może reaguje fałszywym alarmem na dowolną zmianę wyglądu obrazu?",
            "",
            "Jak jest zbudowany ten eksperyment?",
            "  - Bierzemy ZAMROŻONY model bazowy z Etapu 1 (nie douczamy sieci CNN!).",
            "  - W osobnym folderze (datasets_v4_stage2_multiconcept/) generujemy 6 par pojęć,",
            "    gdzie w parach kontrolnych promień jąder jest wyrównany (5.5 px), a zmienia się",
            "    tylko jedna badana właściwość:",
            "      1) Wielkość jąder (3.0 vs 8.0 px) — kontrola pozytywna (prawdziwa cecha klas).",
            "      2) Nieregularność kształtu (koła vs elipsy o tym samym polu powierzchni pi*r^2) —",
            "         sprawdza, czy model odróżnia kształt od samej ilości fioletowych pikseli.",
            "      3) Gęstość komórek (lambda 20 vs 75) — celowa zmienna współzależna: więcej komórek",
            "         oznacza więcej fioletu na obrazie, podobnie jak większe jądra! Pokazuje, czy",
            "         sieć reaguje również na sumaryczną powierzchnię barwnika.",
            "      4) Przesunięcie barwy H&E, 5) Zmiana kontrastu, 6) Szum Gaussa — zaburzenia,",
            "         których sieć bazowa nie widziała podczas treningu.",
        ],
    )

    if not ensure_baseline_ready():
        return
    if not ask_yes_no("Rozpocząć generowanie 6 pojęć i audyt modelu bazowego?", default_yes=True):
        return

    if run_step(
        "Krok 1/2 — Generowanie zestawu 6 par pojęć (datasets_v4_stage2_multiconcept/)",
        "generator_v4.py",
        ["--config", "config_stage2_multiconcept.json", "--auto"],
    ) != 0:
        return

    if run_step(
        "Krok 2/2 — Badanie wrażliwości zamrożonego modelu bazowego na wszystkie 6 pojęć",
        "cav_v4.py",
        ["--config", "config_stage2_multiconcept.json", "--tag", "stage2_6concepts"],
    ) == 0:
        print_stage2a_summary()


# =============================================================================
# 4. ETAP 2B — ODPORNOŚĆ NA ZABURZENIA (POJEDYNCZE, ŁĄCZONE ORAZ WSZYSTKIE NARAZ)
# =============================================================================

def run_single_perturbation_case(tile_args: List[str], tag: str, label_pl: str) -> Optional[Dict[str, Any]]:
    """
    Wykonuje pełny 4-krokowy test odporności dla zadanego zestawu kafelków (--tile):
      1. Generuje dane w osobnym katalogu datasets_v4_<tag>/ (komórki w tych samych miejscach).
      2. Ocenia zamrożony model bazowy (--eval-only).
      3. Uruchamia CAV na czystych pojęciach wzorcowych z datasets_v4 (test dryfu reprezentacji).
      4. Uruchamia CAV na zaburzonych pojęciach z datasets_v4_<tag> (test w domenie zaburzonej).
    W razie kolapsu klasyfikatora (0/150 poprawnych w klasie chorej) automatycznie wykonuje przebieg
    diagnostyczny z flagą --include-misclassified, aby seria porównawcza nie została przerwana.
    """
    out_dir = f"datasets_v4_{tag}"
    gen_cli = ["--auto", *tile_args, "--out-dir", out_dir, "--apply-tiles-to-concepts"]

    if run_step(f"[{label_pl}] 1/4 — Generowanie zaburzonego zbioru ({out_dir}/)", "generator_v4.py", gen_cli) != 0:
        return None

    if run_step(
        f"[{label_pl}] 2/4 — Ocena zamrożonego modelu bazowego (bez treningu)",
        "train_v4.py",
        ["--eval-only", "--datasets-dir", out_dir, "--tag", tag],
    ) != 0:
        return None

    tag_clean = f"{tag}_clean_concepts"
    rc_clean = run_step(
        f"[{label_pl}] 3/4 — CAV (Wariant A): czyste pojęcia wzorcowe + zaburzony test",
        "cav_v4.py",
        ["--datasets-dir", out_dir, "--concepts-dir", "datasets_v4", "--tag", tag_clean],
        allow_fail=True,
    )
    collapsed_note = False
    if rc_clean != 0:
        collapsed_note = True
        print("    [INFO] Model zaklasyfikował 0/150 próbek klasy chorej — uruchamianie diagnostyki z --include-misclassified.")
        run_step(
            f"[{label_pl}] 3/4 (diagnostyka kolapsu) — CAV z --include-misclassified",
            "cav_v4.py",
            ["--datasets-dir", out_dir, "--concepts-dir", "datasets_v4", "--tag", tag_clean, "--include-misclassified"],
        )

    tag_matched = f"{tag}_matched_concepts"
    rc_matched = run_step(
        f"[{label_pl}] 4/4 — CAV (Wariant B): zaburzone pojęcia + zaburzony test",
        "cav_v4.py",
        ["--datasets-dir", out_dir, "--tag", tag_matched],
        allow_fail=True,
    )
    if rc_matched != 0:
        collapsed_note = True
        run_step(
            f"[{label_pl}] 4/4 (diagnostyka kolapsu) — CAV w domenie zaburzonej z --include-misclassified",
            "cav_v4.py",
            ["--datasets-dir", out_dir, "--tag", tag_matched, "--include-misclassified"],
        )

    eval_data = load_json_safe(os.path.join("logs_v4", f"eval_only_{tag}_v4.json")) or {}
    cav_clean = (load_json_safe(os.path.join("logs_v4", f"cav_summary_{tag_clean}_v4.json")) or [{}])[0]
    cav_match = (load_json_safe(os.path.join("logs_v4", f"cav_summary_{tag_matched}_v4.json")) or [{}])[0]

    return {
        "label": label_pl,
        "tag": tag,
        "tiles": [x for x in tile_args if x != "--tile"],
        "test_acc_pct": eval_data.get("test_acc_pct"),
        "confusion_matrix": eval_data.get("confusion_matrix"),
        "clean_concepts_cos": cav_clean.get("mean_cos_grad_delta_vc"),
        "clean_concepts_tcav_pct": cav_clean.get("tcav_q_from_logit_diff_pct"),
        "matched_concepts_val_acc_pct": cav_match.get("probe_val_acc_pct"),
        "matched_concepts_cos": cav_match.get("mean_cos_grad_delta_vc"),
        "matched_concepts_tcav_pct": cav_match.get("tcav_q_from_logit_diff_pct"),
        "collapsed_target_class": collapsed_note,
    }


def print_robustness_table(results: List[Dict[str, Any]]) -> None:
    if not results:
        return
    print("\n" + "=" * 102)
    print(" PODSUMOWANIE ODPORNOŚCI ZAMROŻONEGO MODELU BAZOWEGO ORAZ STABILNOŚCI CAV (ETAP 2B)")
    print("-" * 102)
    print(
        f" {'Scenariusz zaburzenia':32s} | {'Acc CNN':8s} | "
        f"{'CAV czyste (cos / TCAV)':24s} | {'CAV dopasowane (cos / TCAV)':26s}"
    )
    print("-" * 102)
    for r in results:
        acc_s = f"{r['test_acc_pct']:6.2f}%" if r["test_acc_pct"] is not None else "  brak "
        c_cos = f"{r['clean_concepts_cos']:+.3f}" if r["clean_concepts_cos"] is not None else " brak"
        c_tcav = f"{r['clean_concepts_tcav_pct']:5.1f}%" if r["clean_concepts_tcav_pct"] is not None else " brak"
        m_cos = f"{r['matched_concepts_cos']:+.3f}" if r["matched_concepts_cos"] is not None else " brak"
        m_tcav = f"{r['matched_concepts_tcav_pct']:5.1f}%" if r["matched_concepts_tcav_pct"] is not None else " brak"
        mark = " *" if r.get("collapsed_target_class") else ""
        print(f" {(r['label'] + mark):32s} | {acc_s:8s} | {c_cos:>7s} / {c_tcav:>7s}        | {m_cos:>7s} / {m_tcav:>7s}")
    print("-" * 102)
    print(" Uwaga: 'CAV czyste' bada dryf reprezentacji względem wzorców z Etapu 1; 'CAV dopasowane' uczy sondę na obrazach")
    print(" z tym samym zaburzeniem. Gwiazdka (*) oznacza kolaps predykcji klasy chorej (gradienty z --include-misclassified).")
    print("=" * 102)


def scenario_stage2b_robustness() -> None:
    print_box(
        "ETAP 2B — ODPORNOŚĆ MODELU I WYJAŚNIEŃ NA ZABURZENIA JAKOŚCI OBRAZU",
        [
            "Co badamy i dlaczego nie trenujemy tu nowego modelu?",
            "  Sprawdzamy, jak sieć wytrenowana na idealnie czystych preparatach (Etap 1) radzi sobie,",
            "  gdy dostanie obrazy trudniejsze (zaszumione, nieostre, o innym kontraście lub barwie).",
            "  Dzięki niezależnym strumieniom losowym komórki leżą w DOKŁADNIE tych samych miejscach",
            "  co w Etapie 1, a każdy wariant trafia do osobnego katalogu (datasets_v4_<tag>/),",
            "  więc czyste dane bazowe i wagi modelu bazowego pozostają nienaruszone.",
            "",
            "Dwa warianty analizy CAV wykonywane automatycznie dla każdego zaburzenia:",
            "  - Wariant A (czyste pojęcia z datasets_v4 + zaburzony test): sprawdza tzw. dryf",
            "    reprezentacji, czyli czy wzorzec pojęcia z czystych obrazów nadal pasuje do sieci.",
            "  - Wariant B (zaburzone pojęcia + zaburzony test): sprawdza, czy po dopasowaniu",
            "    przykładów pojęcia do trudnych warunków cecha rozmiaru jąder nadal kieruje decyzją.",
        ],
    )

    if not ensure_baseline_ready():
        return

    print("\n  Wybierz tryb badania zaburzeń:")
    print("    [1] Pojedyncze zaburzenie: Szum Gaussa (gaussian_noise)")
    print("    [2] Pojedyncze zaburzenie: Rozmycie optyczne mikroskopu (gaussian_blur)")
    print("    [3] Pojedyncze zaburzenie: Zmiana kontrastu oświetlenia (contrast)")
    print("    [4] Pojedyncze zaburzenie: Przesunięcie barwienia H&E (stain_shift)")
    print("    [5] KOMBINACJA WIELU / WSZYSTKICH ZABURZEŃ NARAZ na jednym zbiorze obrazów")
    print("        (np. barwienie + kontrast + rozmycie + szum nałożone kaskadowo na ten sam preparat)")
    print("    [6] PEŁNA SERIA PORÓWNAWCZA WSZYSTKICH ZABURZEŃ PO KOLEI + wszystkie naraz [ZALECANE]")
    print("        (automatycznie bada 4 pojedyncze zaburzenia oraz ich łączną kombinację i drukuje tabelę)")
    print("    [0] Powrót do menu głównego")

    ch = ask_text("Wybierz opcję [0-6]", default="6")
    if ch == "0":
        return

    results: List[Dict[str, Any]] = []

    if ch == "1":
        std_v = ask_float("Odchylenie standardowe szumu Gaussa (std)", 12.0)
        tag = f"noise_std{str(std_v).replace('.', '_')}"
        r = run_single_perturbation_case(["--tile", f"gaussian_noise:std={std_v}"], tag, f"Szum Gaussa (std={std_v})")
        if r:
            results.append(r)

    elif ch == "2":
        k_v = ask_int("Rozmiar okna rozmycia ksize [px, nieparzysty, np. 3 lub 5]", 5)
        r = run_single_perturbation_case(["--tile", f"gaussian_blur:ksize={k_v}"], f"blur_k{k_v}", f"Rozmycie (ksize={k_v})")
        if r:
            results.append(r)

    elif ch == "3":
        f_v = ask_float("Współczynnik kontrastu factor (np. 0.7 = obniżony, 1.35 = podwyższony)", 0.7)
        tag = f"contrast_{str(f_v).replace('.', '_')}"
        r = run_single_perturbation_case(["--tile", f"contrast:factor={f_v}"], tag, f"Kontrast (factor={f_v})")
        if r:
            results.append(r)

    elif ch == "4":
        dr = ask_int("Zmiana składowej R (dr)", -22)
        dg = ask_int("Zmiana składowej G (dg)", 18)
        db = ask_int("Zmiana składowej B (db)", -20)
        tag = f"stain_r{dr}_g{dg}_b{db}".replace("-", "m")
        r = run_single_perturbation_case(
            ["--tile", f"stain_shift:dr={dr},dg={dg},db={db}"], tag, f"Zmiana barwy ({dr},{dg},{db})"
        )
        if r:
            results.append(r)

    elif ch == "5":
        print("\n  Wybierz, które zaburzenia nałożyć JEDNOCZEŚNIE na każdy obraz")
        print("  (nakładane są w fizycznej kolejności akwizycji: 1. barwa -> 2. kontrast -> 3. rozmycie -> 4. szum):")
        use_all = ask_yes_no("Nałożyć WSZYSTKIE 4 zaburzenia jednocześnie?", default_yes=True)

        tile_cli: List[str] = []
        parts_tag: List[str] = []

        if use_all or ask_yes_no("  1/4 Dodać przesunięcie barwienia H&E (stain_shift)?", default_yes=True):
            dr = ask_int("      dr", -15)
            dg = ask_int("      dg", 12)
            db = ask_int("      db", -15)
            tile_cli.extend(["--tile", f"stain_shift:dr={dr},dg={dg},db={db}"])
            parts_tag.append("stain")

        if use_all or ask_yes_no("  2/4 Dodać zmianę kontrastu (contrast)?", default_yes=True):
            fac = ask_float("      factor", 0.8)
            tile_cli.extend(["--tile", f"contrast:factor={fac}"])
            parts_tag.append("contrast")

        if use_all or ask_yes_no("  3/4 Dodać rozmycie optyczne (gaussian_blur)?", default_yes=True):
            ks = ask_int("      ksize [nieparzysty]", 3)
            tile_cli.extend(["--tile", f"gaussian_blur:ksize={ks}"])
            parts_tag.append(f"blur{ks}")

        if use_all or ask_yes_no("  4/4 Dodać szum Gaussa (gaussian_noise)?", default_yes=True):
            st = ask_float("      std", 10.0)
            tile_cli.extend(["--tile", f"gaussian_noise:std={st}"])
            parts_tag.append(f"noise{int(round(st))}")

        if not tile_cli:
            print("  Nie wybrano żadnego zaburzenia.")
            return

        combo_tag = "combo_" + "_".join(parts_tag)
        r = run_single_perturbation_case(tile_cli, combo_tag, f"Kombinacja ({'+'.join(parts_tag)})")
        if r:
            results.append(r)

    elif ch == "6":
        suite = [
            (["--tile", "gaussian_noise:std=12.0"], "suite_noise12", "1. Szum Gaussa (std=12)"),
            (["--tile", "gaussian_blur:ksize=5"], "suite_blur5", "2. Rozmycie optyczne (ksize=5)"),
            (["--tile", "contrast:factor=0.7"], "suite_contrast07", "3. Niski kontrast (factor=0.7)"),
            (["--tile", "stain_shift:dr=-22,dg=18,db=-20"], "suite_stain", "4. Zmiana barwy (-22,+18,-20)"),
            (
                [
                    "--tile", "stain_shift:dr=-15,dg=12,db=-15",
                    "--tile", "contrast:factor=0.8",
                    "--tile", "gaussian_blur:ksize=3",
                    "--tile", "gaussian_noise:std=10.0",
                ],
                "suite_all4_combined",
                "5. Wszystkie 4 zaburzenia naraz",
            ),
        ]
        for t_args, s_tag, s_label in suite:
            res_item = run_single_perturbation_case(t_args, s_tag, s_label)
            if res_item:
                results.append(res_item)

        suite_out = abs_path(os.path.join("logs_v4", "robustness_suite_summary_v4.json"))
        os.makedirs(os.path.dirname(suite_out), exist_ok=True)
        with open(suite_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n[ZAPISANO] Zbiorczy raport serii odpornościowej: logs_v4/robustness_suite_summary_v4.json")
    else:
        print("  Niepoprawny wybór.")
        return

    print_robustness_table(results)


# =============================================================================
# 5. ETAP 3 — SKRÓT DECYZYJNY (SHORTCUT LEARNING) I PLAN KONTRFAKTYCZNY 2x2
# =============================================================================

def print_stage3_summary() -> None:
    tr = load_json_safe(os.path.join("logs_v4", "training_summary_custom_cnn_v4_shortcut.json"))
    ev_clean = load_json_safe(os.path.join("logs_v4", "eval_only_shortcut_on_clean_counterfactual_v4.json"))
    ev_art = load_json_safe(os.path.join("logs_v4", "eval_only_shortcut_on_artifact_counterfactual_v4.json"))
    cav_sc = load_json_safe(os.path.join("logs_v4", "cav_summary_stage3_shortcut_v4.json"))
    cav_base = load_json_safe(os.path.join("logs_v4", "cav_summary_stage3_concepts_on_baseline_v4.json"))

    if not (tr and ev_clean and ev_art and cav_sc):
        return

    cm_clean = ev_clean["confusion_matrix"]
    cm_art = ev_art["confusion_matrix"]

    print("\n" + "=" * 96)
    print(" WNIOSKI Z EKSPERYMENTU SKRÓTU DECYZYJNEGO — PLAN KONTRFAKTYCZNY 2x2 (ETAP 3)")
    print("-" * 96)
    print(f" 1. Pozorna skuteczność na standardowym teście (gdzie 95% chorych ma znacznik): {tr['test_acc_pct']:.2f}%")
    print(f" 2. Test KONIECZNOŚCI (usunięto znacznik ze wszystkich obrazów, --no-shortcut):")
    print(f"    - Dokładność całkowita spadła/zmieniła się do: {ev_clean['test_acc_pct']:.2f}%")
    print(
        f"    - Chore tkanki BEZ znacznika: rozpoznano poprawnie {cm_clean[1][1]}/150, "
        f"przeoczono (uznano za zdrowe): {cm_clean[1][0]}/150"
    )
    print(f" 3. Test WYSTARCZALNOŚCI (doklejono znacznik do 100% obu klas, --force-shortcut):")
    print(f"    - Dokładność całkowita: {ev_art['test_acc_pct']:.2f}%")
    print(
        f"    - Zdrowe tkanki ZE znacznikiem: poprawnie zdrowe {cm_art[0][0]}/150, "
        f"FAŁSZYWIE uznane za chore przez sam znacznik: {cm_art[0][1]}/150"
    )
    print("-" * 96)
    print(" 4. Porównanie wyjaśnień CAV/TCAV (model ze skrótem vs uczciwy model bazowy z Etapu 1):")

    base_map = {r["pair_name"]: r for r in (cav_base or [])}
    for r in cav_sc:
        p_name = r["pair_name"]
        p_sc = r["permutation_null_control"]["empirical_p_value_two_sided"]
        line = (
            f"    - {p_name:38s} | Model skrótowy: cos={r['mean_cos_grad_delta_vc']:+.3f}, "
            f"TCAV={r['tcav_q_from_logit_diff_pct']:5.1f}% (p={p_sc:.4f})"
        )
        if p_name in base_map:
            rb = base_map[p_name]
            pb = rb["permutation_null_control"]["empirical_p_value_two_sided"]
            line += (
                f" || Model bazowy: cos={rb['mean_cos_grad_delta_vc']:+.3f}, "
                f"TCAV={rb['tcav_q_from_logit_diff_pct']:5.1f}% (p={pb:.4f})"
            )
        print(line)
    print("=" * 96)


def scenario_stage3_shortcut() -> None:
    print_box(
        "ETAP 3 — DETEKCJA SKRÓTU DECYZYJNEGO (EFEKT „MĄDREGO HANSA”) I TEST KONTRFAKTYCZNY 2x2",
        [
            "O co chodzi w problemie skrótów decyzyjnych (shortcut learning)?",
            "  W praktyce klinicznej preparaty z jednego oddziału lub skanera mogą zawierać drobny",
            "  artefakt techniczny (np. znacznik w rogu szkiełka). Jeśli występuje on głównie na",
            "  preparatach chorych, sieć CNN wybiera drogę na skróty: zamiast analizować trudne",
            "  cechy komórek, uczy się rozpoznawać sam znacznik. Na zwykłym zbiorze testowym osiąga",
            "  wtedy pozornie świetny wynik, choć medycznie jej diagnoza opiera się na artefakcie.",
            "",
            "Jak jest zbudowany ten 7-krokowy eksperyment?",
            "  - UTRUDNIONA BIOLOGIA + ARTEFAKT: rozmiary jąder klas zdrowej i chorej częściowo się",
            "    nakładają (4.5 px vs 6.2 px), ale 95% obrazów klasy chorej ma w lewym górnym rogu",
            "    ciemny kwadrat 14x14 px (corner_marker). W klasie zdrowej znacznika nie ma (0%).",
            "  - TRZY BLIŹNIACZE ZBIORY DANYCH (te same komórki, różni się tylko obecność znacznika):",
            "      1) datasets_v4_stage3_shortcut — zbiór ze skorelowanym znacznikiem (95% w chorej).",
            "      2) datasets_v4_stage3_clean    — dokładnie te same komórki BEZ znacznika (0%).",
            "      3) datasets_v4_stage3_artifact — dokładnie te same komórki ZE znacznikiem wszędzie (100%).",
            "  - OSOBNY MODEL: trenujemy od zera nową sieć (models_v4/custom_cnn_v4_shortcut.pth),",
            "    dzięki czemu model bazowy z Etapu 1 i jego logi pozostają nienaruszone.",
            "  - WERYFIKACJA 2x2 + CAV + KONTROLA KRZYŻOWA: najpierw sprawdzamy zachowanie modelu",
            "    po zabraniu znacznika chorym i po doklejeniu go zdrowym, a potem badamy metodą CAV,",
            "    czy wykryje ona dominację artefaktu corner_marker nad cechą biologiczną (i dla porównania",
            "    sprawdzamy te same pojęcia na uczciwym modelu z Etapu 1, który znacznika nie widział).",
        ],
    )

    if not ask_yes_no("Uruchomić kompletny eksperyment Etapu 3?", default_yes=True):
        return

    steps: List[Tuple[str, str, List[str]]] = [
        (
            "Krok 1/7 — Generowanie zbioru głównego ze skrótem (95% corner_marker w klasie chorej)",
            "generator_v4.py",
            ["--config", "config_stage3_shortcut.json", "--auto"],
        ),
        (
            "Krok 2/7 — Generowanie bliźniaczego zbioru czystego BEZ znacznika (--no-shortcut)",
            "generator_v4.py",
            [
                "--config", "config_stage3_shortcut.json", "--auto",
                "--no-shortcut", "--out-dir", "datasets_v4_stage3_clean",
            ],
        ),
        (
            "Krok 3/7 — Generowanie bliźniaczego zbioru ZE ZNACZNIKIEM w 100% obu klas (--force-shortcut)",
            "generator_v4.py",
            [
                "--config", "config_stage3_shortcut.json", "--auto",
                "--force-shortcut", "--out-dir", "datasets_v4_stage3_artifact",
            ],
        ),
        (
            "Krok 4/7 — Trening osobnego modelu skrótowego (custom_cnn_v4_shortcut.pth)",
            "train_v4.py",
            ["--config", "config_stage3_shortcut.json", "--auto"],
        ),
        (
            "Krok 5/7 — Test konieczności skrótu: ocena modelu na chorych tkankach BEZ znacznika",
            "train_v4.py",
            [
                "--config", "config_stage3_shortcut.json", "--eval-only",
                "--datasets-dir", "datasets_v4_stage3_clean",
                "--tag", "shortcut_on_clean_counterfactual",
            ],
        ),
        (
            "Krok 6/7 — Test wystarczalności skrótu: ocena modelu na zdrowych tkankach ZE ZNACZNIKIEM",
            "train_v4.py",
            [
                "--config", "config_stage3_shortcut.json", "--eval-only",
                "--datasets-dir", "datasets_v4_stage3_artifact",
                "--tag", "shortcut_on_artifact_counterfactual",
            ],
        ),
        (
            "Krok 7/7 — Wyjaśnianie CAV/TCAV modelu skrótowego (biologia vs artefakt vs kontrola negatywna)",
            "cav_v4.py",
            ["--config", "config_stage3_shortcut.json", "--tag", "stage3_shortcut"],
        ),
    ]

    for title, script, args in steps:
        if run_step(title, script, args) != 0:
            return

    if ensure_baseline_ready():
        run_step(
            "Krok dodatkowy (Kontrola krzyżowa) — Te same 3 pojęcia na uczciwym modelu bazowym z Etapu 1",
            "cav_v4.py",
            [
                "--config", "config_stage3_shortcut.json",
                "--checkpoint", BASELINE_MODEL_REL,
                "--datasets-dir", "datasets_v4_stage3_clean",
                "--concepts-dir", "datasets_v4_stage3_shortcut",
                "--tag", "stage3_concepts_on_baseline",
            ],
        )

    print_stage3_summary()


# =============================================================================
# 6. TEST WIELOZIARNOWY (POWTARZALNOŚĆ STATYSTYCZNA DLA 3–5 LOSOWAŃ SEED)
# =============================================================================

def scenario_multiseed_repeat() -> None:
    print_box(
        "TEST WIELOZIARNOWY — POWTARZALNOŚĆ STATYSTYCZNA (ŚREDNIA ± ODCHYLENIE STANDARDOWE)",
        [
            "Po co wykonuje się test wieloziarnowy?",
            "  Pojedynczy eksperyment korzysta z jednego ziarna losowości (seed = 42), które ustala",
            "  wylosowane pozycje komórek, początkowe wagi sieci CNN oraz podział zbioru pojęć.",
            "  Aby udowodnić w pracy dyplomowej, że wynik nie był dziełem jednego szczęśliwego",
            "  losowania, cały eksperyment powtarza się od zera dla 3–5 różnych ziaren losowości.",
            "",
            "Jak jest zbudowany ten test?",
            "  - Dla każdego podanego ziarna (np. 42, 43, 44) program automatycznie:",
            "      1) generuje zupełnie nowy zestaw obrazów w osobnym folderze datasets_v4_*_seed<N>/,",
            "      2) trenuje od zera osobny plik modelu custom_cnn_v4_*_seed<N>.pth,",
            "      3) wykonuje analizę CAV/TCAV z testem permutacyjnym.",
            "  - Żadne wcześniejsze pliki nie są nadpisywane.",
            "  - Na końcu program sam zbiera wyniki ze wszystkich uruchomień, wylicza średnią",
            "    oraz odchylenie standardowe (mean ± std) i zapisuje gotowy raport JSON do tabeli w pracy.",
        ],
    )

    print("\n  Wybierz scenariusz do weryfikacji wieloziarnowej:")
    print("    [1] Etap 1 — Kontrola pozytywna na prostych komórkach (config_v4.json)")
    print("    [2] Etap 3 — Detekcja skrótu decyzyjnego corner_marker (config_stage3_shortcut.json)")
    print("    [0] Powrót do menu głównego")

    sc = ask_text("Wybierz scenariusz [0-2]", default="1")
    if sc == "0":
        return
    if sc == "1":
        cfg_file, prefix = "config_v4.json", "s1"
    elif sc == "2":
        cfg_file, prefix = "config_stage3_shortcut.json", "s3"
    else:
        print("  Niepoprawny wybór.")
        return

    raw_seeds = ask_text("Podaj 3–5 ziaren losowości (po przecinku lub spacji)", default="42, 43, 44")
    try:
        seeds = [int(x) for x in raw_seeds.replace(",", " ").split() if x.strip()]
    except ValueError:
        print("  Błędny zapis ziaren losowości.")
        return
    if not seeds:
        return

    test_accs: List[float] = []
    cav_by_pair: Dict[str, List[Dict[str, float]]] = {}

    for idx, s in enumerate(seeds, start=1):
        ds_dir = f"datasets_v4_{prefix}_seed{s}"
        model_name = f"custom_cnn_v4_{prefix}_seed{s}.pth"
        ckpt_rel = os.path.join("models_v4", model_name)
        tag = f"{prefix}_seed{s}"

        print(f"\n==================== POWTÓRZENIE {idx}/{len(seeds)} (seed = {s}) ====================")
        if run_step(
            f"[seed={s}] 1/3 — Generowanie niezależnego zbioru obrazów ({ds_dir}/)",
            "generator_v4.py",
            ["--config", cfg_file, "--auto", "--seed", str(s), "--out-dir", ds_dir],
        ) != 0:
            return
        if run_step(
            f"[seed={s}] 2/3 — Trening niezależnego modelu CNN ({model_name})",
            "train_v4.py",
            ["--config", cfg_file, "--auto", "--seed", str(s), "--datasets-dir", ds_dir, "--model-name", model_name],
        ) != 0:
            return
        if run_step(
            f"[seed={s}] 3/3 — Analiza CAV/TCAV dla ziarna {s}",
            "cav_v4.py",
            ["--config", cfg_file, "--seed", str(s), "--datasets-dir", ds_dir, "--checkpoint", ckpt_rel, "--tag", tag],
        ) != 0:
            return

        stem = os.path.splitext(model_name)[0]
        tr_data = load_json_safe(os.path.join("logs_v4", f"training_summary_{stem}.json"))
        if tr_data:
            test_accs.append(float(tr_data["test_acc_pct"]))

        cav_data = load_json_safe(os.path.join("logs_v4", f"cav_summary_{tag}_v4.json"))
        if cav_data:
            for entry in cav_data:
                p_name = entry["pair_name"]
                cav_by_pair.setdefault(p_name, []).append(
                    {
                        "val_acc": float(entry["probe_val_acc_pct"]),
                        "tcav": float(entry["tcav_q_from_logit_diff_pct"]),
                        "cos": float(entry["mean_cos_grad_delta_vc"]),
                        "rel_cos": float(entry["relative_cos_to_subspace_max"]) * 100.0,
                        "p_val": float(entry["permutation_null_control"]["empirical_p_value_two_sided"]),
                    }
                )

    def mean_std_dict(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"mean": None, "std": None, "formatted": "brak"}
        if len(vals) == 1:
            return {"mean": vals[0], "std": 0.0, "formatted": f"{vals[0]:.3f}"}
        m, sd = statistics.mean(vals), statistics.stdev(vals)
        return {"mean": round(m, 4), "std": round(sd, 4), "formatted": f"{m:.2f} ± {sd:.2f}"}

    aggregate_report: Dict[str, Any] = {
        "config_file": cfg_file,
        "seeds": seeds,
        "cnn_test_acc_pct": mean_std_dict(test_accs),
        "concepts": {},
    }

    print("\n" + "=" * 92)
    print(f" ZBIORCZY WYNIK STATYSTYCZNY ({cfg_file} | liczba ziaren N={len(seeds)}: {seeds})")
    print("-" * 92)
    print(f"  Skuteczność testowa sieci CNN [%]:  {aggregate_report['cnn_test_acc_pct']['formatted']}")

    for p_name, rows in cav_by_pair.items():
        va_stat = mean_std_dict([r["val_acc"] for r in rows])
        tc_stat = mean_std_dict([r["tcav"] for r in rows])
        cs_vals = [r["cos"] for r in rows]
        cs_fmt = (
            f"{statistics.mean(cs_vals):+.3f} ± {statistics.stdev(cs_vals):.3f}"
            if len(cs_vals) > 1
            else f"{cs_vals[0]:+.3f}"
        )
        rc_stat = mean_std_dict([r["rel_cos"] for r in rows])
        max_p = max(r["p_val"] for r in rows)

        aggregate_report["concepts"][p_name] = {
            "probe_val_acc_pct": va_stat,
            "tcav_q_pct": tc_stat,
            "cos_formatted": cs_fmt,
            "relative_subspace_pct": rc_stat,
            "max_empirical_p_value": round(max_p, 6),
        }

        print(f"\n  Pojęcie: {p_name}")
        print(f"    - Trafność walidacyjna neuronu CAV [%]: {va_stat['formatted']}")
        print(f"    - Wrażliwość kierunkowa TCAV_Q [%]:     {tc_stat['formatted']}")
        print(f"    - Zgodność kierunkowa (cosinus):        {cs_fmt}")
        print(f"    - Udział w podprzestrzeni głowy [%]:    {rc_stat['formatted']}")
        print(f"    - Najwyższa wartość p_perm w serii:     {max_p:.4f}")
    print("=" * 92)

    out_agg = abs_path(os.path.join("logs_v4", f"multiseed_summary_{prefix}_v4.json"))
    os.makedirs(os.path.dirname(out_agg), exist_ok=True)
    with open(out_agg, "w", encoding="utf-8") as f:
        json.dump(aggregate_report, f, indent=2, ensure_ascii=False)
    print(f"[ZAPISANO] Zbiorczy raport wieloziarnowy: logs_v4/multiseed_summary_{prefix}_v4.json")


# =============================================================================
# 7. TRYB WŁASNY — PROWADZONY ZA RĘKĘ KREATOR „OD A DO Z” ORAZ POJEDYNCZE MODUŁY
# =============================================================================

def detect_newest_dataset_dir(since_timestamp: float) -> Optional[str]:
    """Wykrywa katalog datasets_*, w którym właśnie zapisano nowy plik manifest_v4.json."""
    candidates: List[Tuple[float, str]] = []
    for name in os.listdir(BASE_DIR):
        full_dir = abs_path(name)
        manifest_p = os.path.join(full_dir, "manifest_v4.json")
        if os.path.isdir(full_dir) and os.path.exists(manifest_p):
            mtime = os.path.getmtime(manifest_p)
            if mtime >= since_timestamp - 1.0:
                candidates.append((mtime, name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def scenario_custom_interactive() -> None:
    print_box(
        "TRYB WŁASNY — TWORZENIE WŁASNEGO EKSPERYMENTU LUB URUCHAMIANIE POJEDYNCZYCH MODUŁÓW",
        [
            "Jak korzystać z trybu własnego, żeby dane, model i wyniki były zawsze spójne?",
            "  Najczęstszą pułapką przy ręcznym testowaniu własnych parametrów jest wygenerowanie",
            "  obrazów w jednym folderze, a następnie przypadkowe uruchomienie treningu lub analizy",
            "  CAV na innym folderze albo nadpisanie modelu bazowego.",
            "",
            "Dlatego przygotowano tutaj dwie ścieżki:",
            "  - ŚCIEŻKA [1] (ZALECANA — Kreator „od A do Z” prowadzony za rękę):",
            "      Krok 1: Ustawiasz własne kolory, gęstość, rozmiary/kształty komórek i zaburzenia",
            "              oraz zapisujesz je w nowym folderze (np. datasets_v4_moj_eksperyment).",
            "      Krok 2: Kreator sam wykrywa ten nowy folder i pyta, czy wytrenować na nim NOWY,",
            "              osobno nazwany model CNN, czy tylko przetestować na nim zamrożony model bazowy.",
            "      Krok 3: Kreator automatycznie uruchamia analizę CAV dokładnie na właściwej parze",
            "              (Twój folder danych + wybrany model) i zapisuje raport pod Twoją etykietą.",
            "  - ŚCIEŻKI [2]–[5]: Uruchomienie tylko jednego wybranego modułu z osobna.",
        ],
    )

    print("\n  Wybierz tryb pracy:")
    print("    [1] Kompletny własny eksperyment „od A do Z” (Generator -> Model CNN -> CAV) [ZALECANE]")
    print("    [2] Tylko generator_v4.py (interaktywny kreator samego zbioru obrazów)")
    print("    [3] Tylko train_v4.py     (interaktywny wybór: ocena zamrożonego modelu lub nowy trening)")
    print("    [4] Tylko cav_v4.py       (analiza CAV na istniejącym folderze danych i wybranym modelu)")
    print("    [5] Tylko model_v4.py     (szybki test kontrolny wymiarów architektury CustomHistologyCNN)")
    print("    [0] Powrót do menu głównego")

    ch = ask_text("Wybierz opcję [0-5]", default="1")
    if ch == "0":
        return

    if ch == "1":
        print("\n  [ETAP A/C] Za chwilę otworzy się konfigurator obrazów.")
        print("  Wskazówka: wciskając ENTER akceptujesz wartość domyślną; na końcu (krok [5/5])")
        print("  nadaj własną nazwę katalogu (np. datasets_v4_moj_test), aby nie nadpisać bazy.")
        t0 = time.time()
        if run_step("Kreator własny (1/3) — Interaktywne generowanie obrazów", "generator_v4.py", ["--ask"]) != 0:
            return

        detected_ds = detect_newest_dataset_dir(t0) or "datasets_v4_custom"
        chosen_ds = ask_text("Potwierdź katalog wygenerowanych danych", default=detected_ds)
        exp_tag = ask_text(
            "Podaj krótką nazwę/etykietę tego eksperymentu do nazw raportów",
            default=chosen_ds.replace("datasets_v4_", "").replace("datasets_", "") or "custom",
        )

        print("\n  [ETAP B/C] Wybierz, jak przygotować model sieci CNN dla tych danych:")
        print("    [1] Wytrenuj od zera NOWY, osobny model CNN na tych danych (np. gdy zmieniono rozmiary klas lub dodano skrót)")
        print("    [2] Użyj zamrożonego modelu bazowego z Etapu 1 (np. gdy badamy odporność modelu bazowego na nowe zaburzenie)")
        m_mode = ask_text("Wybierz wariant modelu [1 / 2]", default="1")

        if m_mode == "1":
            default_mname = f"custom_cnn_v4_{exp_tag}.pth"
            m_name = ask_text("Nazwa pliku dla nowego modelu CNN", default=default_mname)
            if run_step(
                f"Kreator własny (2/3) — Trening nowego modelu ({m_name}) na zbiorze {chosen_ds}",
                "train_v4.py",
                ["--auto", "--datasets-dir", chosen_ds, "--model-name", m_name],
            ) != 0:
                return
            ckpt_to_use = os.path.join("models_v4", m_name if m_name.endswith(".pth") else f"{m_name}.pth")
        else:
            if not ensure_baseline_ready():
                return
            if run_step(
                f"Kreator własny (2/3) — Ewaluacja zamrożonego modelu bazowego na zbiorze {chosen_ds}",
                "train_v4.py",
                ["--eval-only", "--datasets-dir", chosen_ds, "--tag", exp_tag],
            ) != 0:
                return
            ckpt_to_use = BASELINE_MODEL_REL

        print("\n  [ETAP C/C] Uruchamianie analizy wyjaśnialności CAV/TCAV dla Twojego eksperymentu...")
        rc = run_step(
            f"Kreator własny (3/3) — Analiza CAV/TCAV (zbiór: {chosen_ds}, model: {ckpt_to_use})",
            "cav_v4.py",
            ["--datasets-dir", chosen_ds, "--concepts-dir", chosen_ds, "--checkpoint", ckpt_to_use, "--tag", exp_tag],
            allow_fail=True,
        )
        if rc != 0 and ask_yes_no("Powtórzyć analizę CAV diagnostycznie z --include-misclassified?", default_yes=True):
            run_step(
                "Kreator własny (3/3 — tryb diagnostyczny) — Analiza CAV z --include-misclassified",
                "cav_v4.py",
                [
                    "--datasets-dir", chosen_ds,
                    "--concepts-dir", chosen_ds,
                    "--checkpoint", ckpt_to_use,
                    "--tag", exp_tag,
                    "--include-misclassified",
                ],
            )
        print(f"\n[GOTOWE] Komplet wyników Twojego eksperymentu zapisano w logs_v4/ z etykietą '{exp_tag}'.")

    elif ch == "2":
        run_step("Interaktywny generator preparatów", "generator_v4.py", ["--ask"])
    elif ch == "3":
        run_step("Interaktywny moduł treningu / ewaluacji CNN", "train_v4.py")
    elif ch == "4":
        ds_dir = ask_text("Katalog ze zbiorem testowym", default="datasets_v4")
        c_dir = ask_text("Katalog ze zbiorami pojęć CAV", default=ds_dir)
        ckpt = ask_text("Ścieżka do pliku wag modelu (.pth)", default=BASELINE_MODEL_REL)
        act = ask_text("Funkcja aktywacji neuronu CAV (sigmoid / tanh)", default="sigmoid")
        tag = ask_text("Etykieta pliku wynikowego (--tag, ENTER = domyślna)", default="")
        cli = ["--datasets-dir", ds_dir, "--concepts-dir", c_dir, "--checkpoint", ckpt, "--activation", act]
        if tag:
            cli.extend(["--tag", tag])
        run_step("Analiza wyjaśnialności CAV/TCAV", "cav_v4.py", cli)
    elif ch == "5":
        run_step("Test kontrolny architektury CustomHistologyCNN", "model_v4.py")


# =============================================================================
# 8. PRZEGLĄDARKA STANU PROJEKTU I OSTATNICH WYNIKÓW Z KATALOGU LOGS_V4
# =============================================================================

def show_status_and_results() -> None:
    print_box(
        "STAN PROJEKTU — WYGENEROWANE ZBIORY DANYCH, MODELE I NAJWAŻNIEJSZE WYNIKI",
        [
            f"Katalog projektu: {BASE_DIR}",
            f"Aktywny Python:   {PYTHON_EXE}",
        ],
    )

    models_dir = abs_path("models_v4")
    models = sorted(f for f in os.listdir(models_dir) if f.endswith(".pth")) if os.path.isdir(models_dir) else []
    print(f"\n  1. Wytrenowane modele sieci CNN w models_v4/ ({len(models)}):")
    if models:
        for m in models:
            print(f"     - {m}")
    else:
        print("     (brak zapisanych modeli — uruchom najpierw opcję [1] w menu głównym)")

    ds_dirs = sorted(d for d in os.listdir(BASE_DIR) if d.startswith("datasets_") and os.path.isdir(abs_path(d)))
    print(f"\n  2. Wygenerowane katalogi ze zbiorami obrazów ({len(ds_dirs)}):")
    if ds_dirs:
        for d in ds_dirs:
            m_info = load_json_safe(os.path.join(d, "manifest_v4.json")) or {}
            tiles = m_info.get("config_snapshot", {}).get("generator", {}).get("base_tiles", [])
            t_desc = ", ".join(t["name"] for t in tiles) if tiles else "czyste tło"
            print(f"     - {d:34s} (seed={m_info.get('seed', '?')}, kafelki: {t_desc})")
    else:
        print("     (brak wygenerowanych zbiorów obrazów)")

    tr_base = load_json_safe(os.path.join("logs_v4", "training_summary_v4.json"))
    cav_base = load_json_safe(os.path.join("logs_v4", "cav_summary_v4.json"))
    if tr_base or cav_base:
        print("\n  3. Skrót wyników eksperymentu bazowego (Etap 1):")
        if tr_base:
            print(
                f"     - Klasyfikator CNN (test): dokładność = {tr_base.get('test_acc_pct')}% "
                f"(najlepsza epoka: {tr_base.get('best_epoch')}, macierz pomyłek: {tr_base.get('confusion_matrix')})"
            )
        if cav_base:
            c0 = cav_base[0]
            p0 = c0.get("permutation_null_control", {}).get("empirical_p_value_two_sided")
            print(
                f"     - Sonda CAV ({c0.get('pair_name')}): trafność walidacyjna = {c0.get('probe_val_acc_pct')}%, "
                f"TCAV_Q = {c0.get('tcav_q_from_logit_diff_pct')}%, cos = {c0.get('mean_cos_grad_delta_vc'):+.3f} (p = {p0})"
            )

    logs_dir = abs_path("logs_v4")
    if os.path.isdir(logs_dir):
        pngs = sorted(f for f in os.listdir(logs_dir) if f.endswith(".png"))
        jsons = sorted(f for f in os.listdir(logs_dir) if f.endswith(".json"))
        print(f"\n  4. Pliki wynikowe w katalogu logs_v4/: {len(jsons)} raportów JSON, {len(pngs)} wykresów PNG.")


# =============================================================================
# 9. MENU GŁÓWNE PRZEWODNIKA
# =============================================================================

def main() -> None:
    while True:
        print()
        sep("=")
        print("  PRZEWODNIK PO EKSPERYMENTACH XAI (CAV / TCAV) — HISTOPATOLOGIA SYNTETYCZNA (V4.3)")
        print("  Praca dyplomowa magisterska | Promotor: dr hab. inż. Marek Kowal, prof. UZ")
        sep("=")
        print("  Wskazówka: Aby przejść ścieżkę badawczą od podstaw, zacznij od opcji [1].")
        print("  Każda opcja wyświetli najpierw dokładne wyjaśnienie i poprosi o potwierdzenie.")
        sep("-")
        print("  [1] ETAP 1 — Eksperyment bazowy („kontrola pozytywna” na prostych komórkach)")
        print("      Sprawdza na czystym tle (małe vs duże okrągłe jądra), czy sieć CNN oraz")
        print("      1-neuronowa sonda CAV poprawnie wykrywają znaną cechę różnicującą klasy.")
        print()
        print("  [2] ETAP 2A — Audyt swoistości metody CAV na 6 pojęciach interpretowalnych")
        print("      Bada zamrożony model z Etapu 1 na 6 pojęciach (rozmiar, kształt przy stałym")
        print("      polu, gęstość komórek, barwa, kontrast, szum) — sprawdza, czy CAV nie daje")
        print("      fałszywych alarmów i czy sieć reaguje na łączną ilość fioletowego barwnika.")
        print()
        print("  [3] ETAP 2B — Odporność modelu i wyjaśnień na zaburzenia (pojedyncze i WSZYSTKIE naraz)")
        print("      Nakłada na te same komórki szum, rozmycie, zmianę kontrastu, barwy lub ich")
        print("      pełną kombinację; porównuje czyste wzorce pojęć z pojęciami zaburzonymi.")
        print()
        print("  [4] ETAP 3 — Detekcja skrótu decyzyjnego („Mądry Hans”) i test kontrfaktyczny 2x2")
        print("      Trenuje osobny model z artefaktem w rogu obrazu (95% w klasie chorej), bada")
        print("      skutki usunięcia i wymuszenia znacznika oraz wykrywa skrót metodą CAV.")
        print()
        print("  [5] TEST WIELOZIARNOWY — Powtarzalność statystyczna dla 3–5 losowań (mean ± std)")
        print("      Powtarza pełny potok od zera dla kilku ziaren seed i wylicza tabelę średnich")
        print("      oraz odchyleń standardowych do rozdziału eksperymentalnego pracy.")
        print()
        print("  [6] TRYB WŁASNY — Kreator własnego eksperymentu „od A do Z” (lub pojedyncze moduły)")
        print("      Prowadzi za rękę przez własne parametry tkanek, dobór modelu i analizę CAV")
        print("      bez ryzyka pomylenia katalogów lub nadpisania wyników bazowych.")
        print()
        print("  [7] PODGLĄD STANU I WYNIKÓW — Zestawienie wygenerowanych zbiorów, modeli i logów")
        print("  [0] Wyjście z programu")
        sep("-")

        choice = input("  Wybierz numer opcji [0-7]: ").strip()

        if choice == "0":
            print("\nZakończono działanie przewodnika.")
            break
        elif choice == "1":
            scenario_stage1_baseline()
            pause_return()
        elif choice == "2":
            scenario_stage2a_multiconcept()
            pause_return()
        elif choice == "3":
            scenario_stage2b_robustness()
            pause_return()
        elif choice == "4":
            scenario_stage3_shortcut()
            pause_return()
        elif choice == "5":
            scenario_multiseed_repeat()
            pause_return()
        elif choice == "6":
            scenario_custom_interactive()
            pause_return()
        elif choice == "7":
            show_status_and_results()
            pause_return()
        else:
            print("  -> Nieznana opcja. Wpisz cyfrę od 0 do 7.")


if __name__ == "__main__":
    main()