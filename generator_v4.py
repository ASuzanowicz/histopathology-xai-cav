"""
generator_v4.py
Dwuwarstwowy generator syntetycznych obrazów histopatologicznych (Architektura V4.3).
- Warstwa 1 (Model obrazu): SlideSceneModel + NucleusSpec + TileSpec (geometria i RGB, bez OpenCV).
- Warstwa 2 (Renderer): OpenCVSlideRenderer nakładający kafelki dynamicznie z TILE_REGISTRY.
- Rozkład przestrzenny: sterowany otwartym rejestrem SPATIAL_REGISTRY (domyślnie proces Poissona CSR).
- Wspólny margines globalny, izolowane strumienie PRNG (PCG64) i dokładna maska pokrycia LINE_8.
- Izolacja katalogów (--out-dir), jawna domena pojęć (--apply-tiles-to-concepts),
  nadpisywanie ziarna (--seed) oraz pełny plan kontrfaktyczny 2x2 (--no-shortcut / --force-shortcut).

Przykłady:
  python generator_v4.py --auto
  python generator_v4.py --config config_stage2_multiconcept.json --auto
  python generator_v4.py --config config_stage3_shortcut.json --auto
  python generator_v4.py --config config_stage3_shortcut.json --auto --no-shortcut --out-dir datasets_v4_stage3_clean
  python generator_v4.py --config config_stage3_shortcut.json --auto --force-shortcut --out-dir datasets_v4_stage3_artifact
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple, Type

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config_v4.json")

STREAM_SCENE = 10
STREAM_GATE = 20
STREAM_TILES = 30

PARAM_HINTS: Dict[str, str] = {
    "lam": "średnia gęstość — oczekiwana liczba komórek na obraz (lambda)",
    "std": "odchylenie standardowe szumu Gaussa",
    "ksize": "rozmiar okna rozmycia [px, nieparzysty]",
    "factor": "współczynnik kontrastu (1.0 = bez zmian)",
    "dr": "zmiana składowej R",
    "dg": "zmiana składowej G",
    "db": "zmiana składowej B",
    "size": "rozmiar znacznika w rogu [px]",
    "color_rgb": "kolor znacznika RGB",
}


# =============================================================================
# 1. WARSTWA PIERWSZA: MATEMATYCZNY MODEL SCENY W PRZESTRZENI RGB (BEZ OPENCV)
# =============================================================================

@dataclass(frozen=True)
class TileSpec:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NucleusSpec:
    x: float
    y: float
    axis_major: float
    axis_minor: float
    angle_deg: float
    color_rgb: Tuple[int, int, int]


@dataclass
class SlideSceneModel:
    width: int
    height: int
    global_margin_px: float
    background_rgb: Tuple[int, int, int]
    spatial_spec: Dict[str, Any]
    nuclei: List[NucleusSpec] = field(default_factory=list)
    tiles: List[TileSpec] = field(default_factory=list)


# =============================================================================
# 2. ROZKŁAD PRZESTRZENNY KOMÓREK (OTWARTY REJESTR SPATIAL_REGISTRY)
# =============================================================================

class SpatialStrategy(ABC):
    @abstractmethod
    def sample_centers(
        self, width: int, height: int, margin: float, rng: np.random.Generator
    ) -> List[Tuple[float, float]]:
        pass


SPATIAL_REGISTRY: Dict[str, Type[SpatialStrategy]] = {}


def register_spatial(name: str):
    def decorator(cls: Type[SpatialStrategy]) -> Type[SpatialStrategy]:
        SPATIAL_REGISTRY[name] = cls
        return cls
    return decorator


@register_spatial("poisson")
class PoissonSpatialStrategy(SpatialStrategy):
    """
    Jednorodny przestrzenny proces punktowy Poissona (CSR):
    liczba komórek N ~ Poisson(lam), położenia środków (x, y) losowane jednostajnie w oknie.
    """

    def __init__(self, lam: float = 40.0) -> None:
        self.lam = max(1.0, float(lam))

    def sample_centers(
        self, width: int, height: int, margin: float, rng: np.random.Generator
    ) -> List[Tuple[float, float]]:
        count = int(rng.poisson(lam=self.lam))
        if count == 0:
            return []
        xs = rng.uniform(margin, width - margin, size=count)
        ys = rng.uniform(margin, height - margin, size=count)
        return list(zip(xs.tolist(), ys.tolist()))


def create_spatial_strategy(spec: Dict[str, Any]) -> SpatialStrategy:
    name = spec["name"]
    params = spec.get("params", {})
    if name not in SPATIAL_REGISTRY:
        avail = ", ".join(sorted(SPATIAL_REGISTRY.keys()))
        raise ValueError(f"Nieznany rozkład '{name}'. Dostępne w SPATIAL_REGISTRY: {avail}")
    return SPATIAL_REGISTRY[name](**params)


# =============================================================================
# 3. REJESTR I FABRYKA KAFELKÓW OBRAZU (EFEKTY TŁA, SZUMY, ARTEFAKTY)
# =============================================================================

class ImageTile(ABC):
    @abstractmethod
    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        pass


TILE_REGISTRY: Dict[str, Type[ImageTile]] = {}


def register_tile(name: str):
    def decorator(cls: Type[ImageTile]) -> Type[ImageTile]:
        TILE_REGISTRY[name] = cls
        return cls
    return decorator


@register_tile("gaussian_noise")
class GaussianNoiseTile(ImageTile):
    def __init__(self, std: float = 8.0) -> None:
        self.std = float(std)

    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.std <= 0.0:
            return img_rgb
        noise = rng.normal(0.0, self.std, size=img_rgb.shape).astype(np.float32)
        return np.clip(img_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


@register_tile("gaussian_blur")
class GaussianBlurTile(ImageTile):
    def __init__(self, ksize: int = 3) -> None:
        k = max(1, int(ksize))
        self.k = k if k % 2 == 1 else k + 1

    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return cv2.GaussianBlur(img_rgb, (self.k, self.k), sigmaX=0)


@register_tile("contrast")
class ContrastTile(ImageTile):
    def __init__(self, factor: float = 1.25) -> None:
        self.factor = float(factor)

    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = (img_rgb.astype(np.float32) - 128.0) * self.factor + 128.0
        return np.clip(out, 0, 255).astype(np.uint8)


@register_tile("stain_shift")
class StainShiftTile(ImageTile):
    def __init__(self, dr: int = 12, dg: int = -10, db: int = -18) -> None:
        self.shift = np.array([int(dr), int(dg), int(db)], dtype=np.int16)

    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return np.clip(img_rgb.astype(np.int16) + self.shift, 0, 255).astype(np.uint8)


@register_tile("corner_marker")
class CornerMarkerArtifactTile(ImageTile):
    def __init__(self, size: int = 14, color_rgb: Tuple[int, int, int] = (35, 35, 35)) -> None:
        self.size = int(size)
        self.color_rgb = tuple(int(c) for c in color_rgb)

    def apply_rgb(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = img_rgb.copy()
        out[2 : 2 + self.size, 2 : 2 + self.size] = self.color_rgb
        return out


def create_tile(spec: TileSpec) -> ImageTile:
    if spec.name not in TILE_REGISTRY:
        avail = ", ".join(sorted(TILE_REGISTRY.keys()))
        raise ValueError(f"Nieznany kafelek '{spec.name}'. Dostępne w TILE_REGISTRY: {avail}")
    return TILE_REGISTRY[spec.name](**spec.params)


# =============================================================================
# 4. BUDOWNICZY SCENY (WARSTWA 1) ORAZ RENDERER PIKSELOWY OPENCV (WARSTWA 2)
# =============================================================================

class SceneModelBuilder:
    def __init__(
        self,
        image_size: int,
        global_margin_px: float,
        background_rgb: Tuple[int, int, int],
        hematoxylin_rgb: Tuple[int, int, int],
        spatial_spec: Dict[str, Any],
        mean_radius: float,
        std_radius: float,
        irregularity: float = 0.0,
        color_jitter: int = 0,
    ) -> None:
        self.image_size = int(image_size)
        self.global_margin_px = float(global_margin_px)
        self.background_rgb = tuple(int(c) for c in background_rgb)
        self.hematoxylin_rgb = tuple(int(c) for c in hematoxylin_rgb)
        self.spatial_spec = copy.deepcopy(spatial_spec)
        self.spatial_strategy = create_spatial_strategy(self.spatial_spec)
        self.mean_radius = float(mean_radius)
        self.std_radius = float(std_radius)
        self.irregularity = float(np.clip(irregularity, 0.0, 0.65))
        self.color_jitter = int(color_jitter)

    def build_scene(self, rng_scene: np.random.Generator, tiles: List[TileSpec]) -> SlideSceneModel:
        centers = self.spatial_strategy.sample_centers(
            self.image_size, self.image_size, self.global_margin_px, rng_scene
        )
        base_rgb = np.array(self.hematoxylin_rgb, dtype=np.int16)
        nuclei: List[NucleusSpec] = []

        for cx, cy in centers:
            r_base = max(1.5, float(rng_scene.normal(self.mean_radius, self.std_radius)))
            stretch = float(rng_scene.uniform(1.0, 1.0 + self.irregularity))
            # Zachowanie pola elipsy: pi * (r * s) * (r / s) == pi * r^2 (dla r/s >= 1.5)
            axis_major = max(1.5, r_base * stretch)
            axis_minor = max(1.5, r_base / stretch)
            angle = float(rng_scene.uniform(0.0, 180.0))

            if self.color_jitter > 0:
                delta = rng_scene.integers(-self.color_jitter, self.color_jitter + 1, size=3)
                nuc_rgb = tuple(int(c) for c in np.clip(base_rgb + delta, 0, 255))
            else:
                nuc_rgb = self.hematoxylin_rgb

            nuclei.append(
                NucleusSpec(
                    x=cx,
                    y=cy,
                    axis_major=axis_major,
                    axis_minor=axis_minor,
                    angle_deg=angle,
                    color_rgb=nuc_rgb,
                )
            )

        return SlideSceneModel(
            width=self.image_size,
            height=self.image_size,
            global_margin_px=self.global_margin_px,
            background_rgb=self.background_rgb,
            spatial_spec=self.spatial_spec,
            nuclei=nuclei,
            tiles=list(tiles),
        )


class OpenCVSlideRenderer:
    """
    Warstwa 2: Renderuje obraz RGB z wygładzaniem krawędzi (LINE_AA) oraz równolegle
    wyznacza dokładną binarną maskę pokrycia (LINE_8) bez półprzezroczystej obwódki antyaliasingu.
    """

    def render_rgb(
        self, scene: SlideSceneModel, rng_tiles: np.random.Generator
    ) -> Tuple[np.ndarray, float, float]:
        clean_bg = np.full(
            (scene.height, scene.width, 3), scene.background_rgb, dtype=np.uint8
        )
        canvas = clean_bg.copy()
        exact_mask = np.zeros((scene.height, scene.width), dtype=np.uint8)

        for nuc in scene.nuclei:
            center = (int(round(nuc.x)), int(round(nuc.y)))
            axes = (max(1, int(round(nuc.axis_major))), max(1, int(round(nuc.axis_minor))))
            cv2.ellipse(
                img=canvas,
                center=center,
                axes=axes,
                angle=nuc.angle_deg,
                startAngle=0,
                endAngle=360,
                color=nuc.color_rgb,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            cv2.ellipse(
                img=exact_mask,
                center=center,
                axes=axes,
                angle=nuc.angle_deg,
                startAngle=0,
                endAngle=360,
                color=1,
                thickness=-1,
                lineType=cv2.LINE_8,
            )

        exact_coverage = float(exact_mask.mean())
        aa_footprint_coverage = float(np.any(canvas != clean_bg, axis=-1).mean())

        for tile_spec in scene.tiles:
            tile_obj = create_tile(tile_spec)
            canvas = tile_obj.apply_rgb(canvas, rng_tiles)

        return canvas, exact_coverage, aa_footprint_coverage


# =============================================================================
# 5. INTERAKTYWNE MENU WYBORU PARAMETRÓW
# =============================================================================

def parse_rgb_input(prompt_text: str, default_rgb: List[int]) -> List[int]:
    while True:
        raw = input(f"  {prompt_text} [domyślnie: {default_rgb}]: ").strip()
        if not raw:
            return list(default_rgb)
        parts = raw.replace("[", "").replace("]", "").replace(",", " ").split()
        if len(parts) == 3:
            try:
                return [int(np.clip(int(x), 0, 255)) for x in parts]
            except ValueError:
                pass
        print("    Podaj 3 liczby całkowite z zakresu 0..255 (np. 245 130 195).")


def ask_float(prompt_text: str, default_val: float) -> float:
    raw = input(f"  {prompt_text} [domyślnie: {default_val}]: ").strip()
    return float(default_val) if not raw else float(raw.replace(",", "."))


def prompt_constructor_params(
    cls_type: Type[Any], existing_params: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    existing = existing_params or {}
    sig = inspect.signature(cls_type.__init__)
    result: Dict[str, Any] = {}

    for p_name, param in sig.parameters.items():
        if p_name == "self":
            continue
        fallback = param.default if param.default is not inspect.Parameter.empty else 0
        default_val = existing.get(p_name, fallback)
        label = PARAM_HINTS.get(p_name, p_name)

        if isinstance(default_val, (list, tuple)):
            result[p_name] = parse_rgb_input(f"-> {label}", list(default_val))
        elif isinstance(default_val, float):
            result[p_name] = ask_float(f"-> {label}", float(default_val))
        elif isinstance(default_val, int):
            result[p_name] = int(round(ask_float(f"-> {label}", float(default_val))))
        else:
            raw = input(f"  -> {label} [domyślnie: {default_val}]: ").strip()
            result[p_name] = raw if raw else default_val

    return result


def prompt_generator_parameters(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, bool]:
    before = json.dumps(cfg, sort_keys=True)
    g = cfg["generator"]
    apply_tiles_to_concepts = False

    print("\n==============================================================================")
    print(" KONFIGURACJA GENERATORA V4.3 (ENTER = zachowaj wartość z pliku konfiguracji)")
    print("==============================================================================")

    print("\n[1/5] Tło i barwienie preparatu (RGB):")
    g["background_rgb"] = parse_rgb_input("Kolor tła (eozyna RGB)", g["background_rgb"])
    g["hematoxylin_rgb"] = parse_rgb_input("Kolor jąder (hematoksylina RGB)", g["hematoxylin_rgb"])

    print("\n[2/5] Rozkład przestrzenny i gęstość komórek:")
    cur_sp_name = g["spatial"].get("name", "poisson")
    if cur_sp_name not in SPATIAL_REGISTRY:
        cur_sp_name = "poisson"
    prev_sp_params = g["spatial"].get("params", {})
    sp_params = prompt_constructor_params(SPATIAL_REGISTRY[cur_sp_name], prev_sp_params)
    g["spatial"] = {"name": cur_sp_name, "params": sp_params}

    print("\n[3/5] Wielkość i kształt jąder komórkowych:")
    for cls_spec in g["classes"]:
        c_name = cls_spec["name"]
        cls_spec["mean_radius"] = ask_float(f"{c_name} — średni promień jądra [px]", cls_spec["mean_radius"])
        cls_spec["std_radius"] = ask_float(f"{c_name} — odchylenie promienia [px]", cls_spec["std_radius"])
        cls_spec["irregularity"] = float(
            np.clip(
                ask_float(
                    f"{c_name} — nieregularność kształtu (0.0=koła .. 0.65=elipsy)",
                    cls_spec.get("irregularity", 0.0),
                ),
                0.0,
                0.65,
            )
        )

    avail_tiles = ", ".join(sorted(TILE_REGISTRY.keys()))
    cur_tiles_desc = ", ".join(t["name"] for t in g.get("base_tiles", [])) or "brak (czyste tło)"
    print(f"\n[4/5] Kafelki efektów (dostępne: {avail_tiles}):")
    raw_tiles = input(
        f"  Podaj kafelki po spacji (lub 'brak' dla czystego tła) [domyślnie: {cur_tiles_desc}]: "
    ).strip()

    if raw_tiles:
        if raw_tiles.lower() in ("brak", "none", "czysto"):
            g["base_tiles"] = []
        else:
            new_tiles: List[Dict[str, Any]] = []
            for t_name in raw_tiles.replace(",", " ").split():
                if t_name not in TILE_REGISTRY:
                    print(f"    [Pominięto nieznany kafelek '{t_name}'. Dostępne: {avail_tiles}]")
                    continue
                print(f"  Parametry kafelka '{t_name}':")
                t_params = prompt_constructor_params(TILE_REGISTRY[t_name], {})
                new_tiles.append({"name": t_name, "params": t_params})
            g["base_tiles"] = new_tiles

    if g.get("base_tiles"):
        ans_c = input(
            "  Nakładać wybrane kafelki również na zbiory pojęć CAV (dopasowanie domeny)? (t/n) [domyślnie: t]: "
        ).strip().lower()
        apply_tiles_to_concepts = (not ans_c) or ans_c.startswith("t")

    sc = g.get("shortcut_artifact", {})
    sc_default = "t" if sc.get("enabled", False) else "n"
    raw_sc = input(
        f"  Wstrzyknąć artefakt skrótu decyzyjnego do klasy docelowej? (t/n) [domyślnie: {sc_default}]: "
    ).strip().lower()
    if raw_sc:
        sc["enabled"] = raw_sc.startswith("t")
        if sc["enabled"]:
            cur_sc_tile = sc.get("tile", {}).get("name", "corner_marker")
            chosen_sc = (
                input(f"    Kafelek artefaktu ({avail_tiles}) [domyślnie: {cur_sc_tile}]: ").strip()
                or cur_sc_tile
            )
            if chosen_sc in TILE_REGISTRY:
                prev_sc_p = sc.get("tile", {}).get("params", {}) if chosen_sc == cur_sc_tile else {}
                sc["tile"] = {
                    "name": chosen_sc,
                    "params": prompt_constructor_params(TILE_REGISTRY[chosen_sc], prev_sc_p),
                }
            sc["probability"] = float(
                np.clip(
                    ask_float("    Prawdopodobieństwo artefaktu w klasie docelowej", sc.get("probability", 0.95)),
                    0.0,
                    1.0,
                )
            )
            g["shortcut_artifact"] = sc

    changed = json.dumps(cfg, sort_keys=True) != before
    cur_out = cfg["paths"]["datasets_dir"]
    suggested_out = cur_out if not changed else f"{cur_out}_custom"
    print("\n[5/5] Katalog docelowy (izolacja danych bazowych przed nadpisaniem):")
    raw_out = input(f"  Nazwa katalogu wyjściowego [domyślnie: {suggested_out}]: ").strip()
    cfg["paths"]["datasets_dir"] = raw_out if raw_out else suggested_out

    changed = json.dumps(cfg, sort_keys=True) != before
    return cfg, changed, apply_tiles_to_concepts


# =============================================================================
# 6. GENEROWANIE ZBIORÓW, WALIDACJA MARGINESU I ZAPIS MANIFESTU
# =============================================================================

def parse_kv_spec(raw: str) -> Dict[str, Any]:
    if ":" not in raw:
        return {"name": raw.strip(), "params": {}}
    name, param_str = raw.split(":", 1)
    params: Dict[str, Any] = {}
    for item in param_str.split(","):
        if not item.strip():
            continue
        k, v = item.split("=", 1)
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            params[k.strip()] = json.loads(v)
        elif "." in v:
            params[k.strip()] = float(v)
        else:
            try:
                params[k.strip()] = int(v)
            except ValueError:
                params[k.strip()] = v
    return {"name": name.strip(), "params": params}


def resolve_datasets_dir(raw_dir: str) -> str:
    return raw_dir if os.path.isabs(raw_dir) else os.path.join(BASE_DIR, raw_dir)


def save_png_from_rgb(img_rgb: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(path, img_bgr):
        raise IOError(f"Błąd zapisu pliku PNG: {path}")


def validate_shared_margin(gen_cfg: Dict[str, Any]) -> float:
    configured_margin = float(gen_cfg["global_margin_px"])
    all_specs = list(gen_cfg["classes"])
    for pair in gen_cfg["concept_pairs"]:
        all_specs.extend([pair["negative"], pair["positive"]])

    min_safe = max(
        math.ceil(
            (float(s["mean_radius"]) + 2.5 * float(s["std_radius"]))
            * (1.0 + float(s.get("irregularity", 0.0)))
            + 2.0
        )
        for s in all_specs
    )
    if configured_margin < min_safe:
        print(
            f"[UWAGA] Zwiększono wspólny margines z {configured_margin:.1f} px "
            f"do {float(min_safe):.1f} px dla zachowania jednakowego odstępu od krawędzi."
        )
        return float(min_safe)
    return configured_margin


def run_generation(cfg: Dict[str, Any], apply_tiles_to_concepts: bool = False) -> None:
    seed = int(cfg["seed"])
    datasets_dir = resolve_datasets_dir(cfg["paths"]["datasets_dir"])
    g = cfg["generator"]

    image_size = int(g["image_size"])
    shared_margin = validate_shared_margin(g)
    bg_rgb = tuple(g["background_rgb"])
    hem_rgb = tuple(g["hematoxylin_rgb"])
    base_tile_specs = [TileSpec(t["name"], t.get("params", {})) for t in g.get("base_tiles", [])]

    if apply_tiles_to_concepts and not base_tile_specs:
        print("[INFO] Podano --apply-tiles-to-concepts, ale lista base_tiles jest pusta — pojęcia pozostaną czyste.")

    shortcut_cfg = g.get("shortcut_artifact", {})
    shortcut_enabled = bool(shortcut_cfg.get("enabled", False))
    force_all = bool(shortcut_cfg.get("force_all", False))
    shortcut_tile = (
        TileSpec(shortcut_cfg["tile"]["name"], shortcut_cfg["tile"].get("params", {}))
        if shortcut_enabled and "tile" in shortcut_cfg
        else None
    )

    renderer = OpenCVSlideRenderer()
    split_ids = {"train": 0, "val": 1, "test": 2}
    stats: Dict[str, dict] = {}
    sample_scenes: List[dict] = []

    sp_name = g["spatial"].get("name", "poisson")
    sp_params = g["spatial"].get("params", {})
    rel_out = os.path.relpath(datasets_dir, BASE_DIR)
    sc_label = "WYMUSZONY 100% (wszystkie klasy)" if (shortcut_enabled and force_all) else ("TAK" if shortcut_enabled else "NIE")
    print(
        f"\n=== START GENEROWANIA V4.3 | Seed: {seed} | Katalog: {rel_out} | Obraz: {image_size}x{image_size} | "
        f"Margines: {shared_margin:.1f} px | Rozkład: {sp_name}({sp_params}) | "
        f"Artefakt skrótu: {sc_label} | Kafelki w pojęciach: {'TAK' if apply_tiles_to_concepts else 'NIE'} ==="
    )

    for split_name, count in g["splits_per_class"].items():
        s_id = split_ids[split_name]
        for cls_idx, cls_cfg in enumerate(g["classes"]):
            cls_name = cls_cfg["name"]
            cls_tiles = [TileSpec(t["name"], t.get("params", {})) for t in cls_cfg.get("tiles", [])]
            cls_spatial = cls_cfg.get("spatial_override") or g["spatial"]
            builder = SceneModelBuilder(
                image_size=image_size,
                global_margin_px=shared_margin,
                background_rgb=bg_rgb,
                hematoxylin_rgb=hem_rgb,
                spatial_spec=cls_spatial,
                mean_radius=cls_cfg["mean_radius"],
                std_radius=cls_cfg["std_radius"],
                irregularity=cls_cfg.get("irregularity", 0.0),
                color_jitter=cls_cfg.get("color_jitter", 0),
            )

            covs_exact: List[float] = []
            covs_aa: List[float] = []
            shortcut_applied = 0

            for i in tqdm(range(int(count)), desc=f"Klasyfikacja | {split_name:5s} | {cls_name}"):
                rng_scene = np.random.default_rng([seed, STREAM_SCENE, 0, s_id, cls_idx, i])
                rng_gate = np.random.default_rng([seed, STREAM_GATE, 0, s_id, cls_idx, i])
                rng_tiles = np.random.default_rng([seed, STREAM_TILES, 0, s_id, cls_idx, i])

                img_tiles = list(base_tile_specs) + list(cls_tiles)
                if shortcut_enabled and shortcut_tile is not None and (
                    force_all
                    or (
                        cls_idx == int(shortcut_cfg.get("target_class_index", 1))
                        and split_name in shortcut_cfg.get("apply_to_splits", ["train", "val"])
                        and rng_gate.random() < float(shortcut_cfg.get("probability", 0.0))
                    )
                ):
                    img_tiles.append(shortcut_tile)
                    shortcut_applied += 1

                scene = builder.build_scene(rng_scene, img_tiles)
                img_rgb, cov_exact, cov_aa = renderer.render_rgb(scene, rng_tiles)

                out_path = os.path.join(
                    datasets_dir, "classification", split_name, cls_name, f"img_{i:04d}.png"
                )
                save_png_from_rgb(img_rgb, out_path)
                covs_exact.append(cov_exact)
                covs_aa.append(cov_aa)

                if split_name == "train" and i == 0:
                    sample_scenes.append({"subset": f"{split_name}/{cls_name}", "scene_model": asdict(scene)})

            stats[f"{split_name}/{cls_name}"] = {
                "count": int(count),
                "coverage_exact_mean": round(float(np.mean(covs_exact)), 4),
                "coverage_exact_std": round(float(np.std(covs_exact)), 4),
                "coverage_aa_footprint_mean": round(float(np.mean(covs_aa)), 4),
                "shortcut_rate": round(shortcut_applied / max(1, int(count)), 3),
            }

    n_concept = int(g["concept_count_per_set"])
    for p_idx, pair in enumerate(g["concept_pairs"]):
        for side_idx, side_key in enumerate(("negative", "positive")):
            c_cfg = pair[side_key]
            c_name = c_cfg["name"]
            c_spatial = c_cfg.get("spatial_override") or g["spatial"]
            c_tiles = (list(base_tile_specs) if apply_tiles_to_concepts else []) + [
                TileSpec(t["name"], t.get("params", {})) for t in c_cfg.get("tiles", [])
            ]

            c_builder = SceneModelBuilder(
                image_size=image_size,
                global_margin_px=shared_margin,
                background_rgb=bg_rgb,
                hematoxylin_rgb=hem_rgb,
                spatial_spec=c_spatial,
                mean_radius=c_cfg["mean_radius"],
                std_radius=c_cfg["std_radius"],
                irregularity=c_cfg.get("irregularity", 0.0),
                color_jitter=c_cfg.get("color_jitter", 0),
            )

            covs_exact: List[float] = []
            covs_aa: List[float] = []
            group_id = p_idx * 2 + side_idx
            for i in tqdm(range(n_concept), desc=f"Pojęcia CAV  | {c_name}"):
                rng_scene = np.random.default_rng([seed, STREAM_SCENE, 1, 0, group_id, i])
                rng_tiles = np.random.default_rng([seed, STREAM_TILES, 1, 0, group_id, i])

                scene = c_builder.build_scene(rng_scene, c_tiles)
                img_rgb, cov_exact, cov_aa = renderer.render_rgb(scene, rng_tiles)
                out_path = os.path.join(datasets_dir, "concepts", c_name, f"concept_{i:04d}.png")
                save_png_from_rgb(img_rgb, out_path)
                covs_exact.append(cov_exact)
                covs_aa.append(cov_aa)

            stats[f"concepts/{c_name}"] = {
                "count": n_concept,
                "coverage_exact_mean": round(float(np.mean(covs_exact)), 4),
                "coverage_exact_std": round(float(np.std(covs_exact)), 4),
                "coverage_aa_footprint_mean": round(float(np.mean(covs_aa)), 4),
            }

    c0_name = g["classes"][0]["name"]
    c1_name = g["classes"][1]["name"]
    neg0_name = g["concept_pairs"][0]["negative"]["name"]
    pos0_name = g["concept_pairs"][0]["positive"]["name"]

    preview_samples = [
        (f"Train: {c0_name}", os.path.join(datasets_dir, "classification", "train", c0_name, "img_0000.png")),
        (f"Train: {c1_name}", os.path.join(datasets_dir, "classification", "train", c1_name, "img_0000.png")),
        (f"Pojęcie (-): {neg0_name}", os.path.join(datasets_dir, "concepts", neg0_name, "concept_0000.png")),
        (f"Pojęcie (+): {pos0_name}", os.path.join(datasets_dir, "concepts", pos0_name, "concept_0000.png")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, (title, pth) in zip(axes.flat, preview_samples):
        img_rgb = cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    plt.tight_layout()
    preview_path = os.path.join(datasets_dir, "preview_v4.png")
    plt.savefig(preview_path, dpi=150)
    plt.close(fig)

    cov_c0_exact = stats[f"train/{c0_name}"]["coverage_exact_mean"]
    cov_c1_exact = stats[f"train/{c1_name}"]["coverage_exact_mean"]
    cov_ratio_exact = cov_c1_exact / max(cov_c0_exact, 1e-9)

    cov_c0_aa = stats[f"train/{c0_name}"]["coverage_aa_footprint_mean"]
    cov_c1_aa = stats[f"train/{c1_name}"]["coverage_aa_footprint_mean"]
    cov_ratio_aa = cov_c1_aa / max(cov_c0_aa, 1e-9)

    manifest = {
        "version": "V4.3_counterfactual_2x2_exact_mask",
        "seed": seed,
        "coverage_metric": "exact_binary_mask_LINE_8",
        "effective_global_margin_px": shared_margin,
        "apply_base_tiles_to_concepts": bool(apply_tiles_to_concepts),
        "shortcut_force_all": bool(shortcut_enabled and force_all),
        "train_coverage_exact_ratio_class1_to_class0": round(cov_ratio_exact, 3),
        "train_coverage_aa_footprint_ratio_class1_to_class0": round(cov_ratio_aa, 3),
        "config_snapshot": cfg,
        "summary_stats": stats,
        "sample_scene_models": sample_scenes,
    }
    manifest_path = os.path.join(datasets_dir, "manifest_v4.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n=== RAPORT POKRYCIA OBRAZÓW JĄDRAMI KOMÓRKOWYMI (MASKA BINARNA LINE_8) ===")
    for key, info in stats.items():
        extra = f" | skrót: {info['shortcut_rate']*100:5.1f}%" if "shortcut_rate" in info and info["shortcut_rate"] > 0 else ""
        print(
            f"  {key:36s} | n={info['count']:3d} | "
            f"pokrycie: {info['coverage_exact_mean']*100:5.2f}% ± {info['coverage_exact_std']*100:4.2f}% "
            f"(AA: {info['coverage_aa_footprint_mean']*100:5.2f}%){extra}"
        )
    print(
        f"  Stosunek pokrycia ({c1_name} / {c0_name}) w TRAIN: "
        f"{cov_ratio_exact:.2f}x (dokładny LINE_8) | {cov_ratio_aa:.2f}x (ze śladem AA)"
    )
    print(f"\n[ZAPISANO] Manifest: {os.path.relpath(manifest_path, BASE_DIR)}")
    print(f"[ZAPISANO] Podgląd:  {os.path.relpath(preview_path, BASE_DIR)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generator obrazów histopatologicznych V4.3.")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Ścieżka do pliku JSON.")
    p.add_argument("--auto", action="store_true", help="Generuj z konfiguracji bez pytań w konsoli.")
    p.add_argument("--ask", action="store_true", help="Wymuś otwarcie menu wyboru parametrów.")
    p.add_argument("--seed", type=int, default=None, help="Nadpisz ziarno losowości (np. do powtórzeń 3–5 seedów).")
    p.add_argument("--lambda-density", type=float, default=None, help="Nadpisz średnią liczbę komórek lambda.")
    p.add_argument("--tile", action="append", default=[], help="Dodaj kafelek, np. 'gaussian_noise:std=12.0'.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Osobny katalog docelowy dla scenariusza (np. datasets_v4_noise12), aby nie nadpisywać bazy.",
    )
    p.add_argument(
        "--apply-tiles-to-concepts",
        action="store_true",
        help="Nakładaj kafelki bazowe (--tile / base_tiles) również na zbiory pojęć CAV (dopasowanie domeny).",
    )
    p.add_argument(
        "--no-shortcut",
        action="store_true",
        help="Wyłącz shortcut_artifact — wariant kontrfaktyczny 'bez artefaktu' (test konieczności).",
    )
    p.add_argument(
        "--force-shortcut",
        action="store_true",
        help="Wstaw artefakt do WSZYSTKICH obrazów (obie klasy i zbiory) — wariant kontrfaktyczny 'z artefaktem' (test wystarczalności).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Brak pliku konfiguracji: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    default_ds_dir = cfg["paths"]["datasets_dir"]
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.lambda_density is not None:
        cfg["generator"]["spatial"] = {"name": "poisson", "params": {"lam": float(args.lambda_density)}}
    for raw_tile in args.tile:
        cfg["generator"]["base_tiles"].append(parse_kv_spec(raw_tile))

    if args.no_shortcut and args.force_shortcut:
        raise ValueError("Flagi --no-shortcut i --force-shortcut wykluczają się.")
    if args.no_shortcut:
        sc = cfg["generator"].setdefault("shortcut_artifact", {})
        sc["enabled"] = False
        sc["force_all"] = False
    if args.force_shortcut:
        sc = cfg["generator"].setdefault("shortcut_artifact", {})
        if "tile" not in sc:
            raise ValueError("--force-shortcut wymaga zdefiniowanego shortcut_artifact.tile w konfiguracji.")
        sc["enabled"] = True
        sc["force_all"] = True

    has_cli_mod = (
        args.seed is not None
        or args.lambda_density is not None
        or bool(args.tile)
        or bool(args.no_shortcut)
        or bool(args.force_shortcut)
    )

    if args.out_dir:
        cfg["paths"]["datasets_dir"] = args.out_dir
    elif has_cli_mod and cfg["paths"]["datasets_dir"] == default_ds_dir:
        print(
            f"[OSTRZEŻENIE] Zapisujesz zmodyfikowany zbiór do katalogu '{default_ds_dir}'. "
            "Dla scenariuszy zaburzonych, wieloziarnowych lub kontrfaktycznych zaleca się flagę --out-dir."
        )

    should_ask = args.ask or (
        not args.auto
        and not has_cli_mod
        and not args.out_dir
        and not args.apply_tiles_to_concepts
    )
    changed_in_menu = False
    apply_tiles_to_concepts = bool(args.apply_tiles_to_concepts)

    if should_ask:
        cfg, changed_in_menu, apply_tiles_to_concepts = prompt_generator_parameters(cfg)

    run_generation(cfg, apply_tiles_to_concepts=apply_tiles_to_concepts)

    if changed_in_menu or has_cli_mod or args.out_dir or apply_tiles_to_concepts:
        datasets_dir = resolve_datasets_dir(cfg["paths"]["datasets_dir"])
        used_cfg_path = os.path.join(datasets_dir, "config_v4_used.json")
        with open(used_cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        print(f"[ZAPISANO] Kopia użytej konfiguracji: {os.path.relpath(used_cfg_path, BASE_DIR)}")


if __name__ == "__main__":
    main()