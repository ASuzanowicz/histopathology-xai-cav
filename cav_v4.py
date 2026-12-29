"""
cav_v4.py
Analiza CAV / TCAV pojedynczym neuronem po warstwie Flatten (Architektura V4.3):
1) Pojedynczy neuron po Flatten (Sigmoid lub przeskalowany Tanh z progiem 0.5 <=> w^T h + b = 0).
2) Filtr obrazów klasy docelowej do poprawnie sklasyfikowanych próbek (z opcją --include-misclassified).
3) Cosinus zgodności i TCAV_Q z gradientu różnicy logitów ∇_h Δz w float64 + górna granica podprzestrzeni cos_max.
4) Test permutacyjny (K = 100 sond uczonych równolegle na losowo przetasowanych etykietach pojęcia).
5) Automatyczny odczyt definicji par pojęć z manifest_v4.json katalogu pojęć (--concepts-dir).
6) Walidacja kolejności klas testowych wobec checkpointu, obsługa --seed (3-5 seedów) oraz pełny ślad audytowy
   dla scenariuszy zaburzonych i testu kontrfaktycznego 2x2.

Przykłady uruchomienia:
  python cav_v4.py
  python cav_v4.py --config config_stage2_multiconcept.json --tag stage2_6concepts
  python cav_v4.py --config config_stage3_shortcut.json --tag stage3_shortcut
  python cav_v4.py --config config_stage3_shortcut.json --checkpoint models_v4/custom_cnn_v4_best.pth --datasets-dir datasets_v4_stage3_clean --concepts-dir datasets_v4_stage3_shortcut --tag stage3_concepts_on_baseline
"""

from __future__ import annotations

import argparse
import json
import os
from glob import glob
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model_v4 import CustomHistologyCNN
from train_v4 import (
    BASELINE_MODEL_FILENAME,
    DEFAULT_CONFIG_PATH,
    get_transform,
    normalize_model_filename,
    set_seed,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 1. ŚCIEŻKI, ODCZYT MANIFESTÓW I METADANYCH DOMENOWYCH
# =============================================================================

def resolve_dir(raw_path: str) -> str:
    return raw_path if os.path.isabs(raw_path) else os.path.join(BASE_DIR, raw_path)


def read_manifest(root_dir: str) -> Dict[str, Any]:
    m_path = os.path.join(root_dir, "manifest_v4.json")
    if not os.path.exists(m_path):
        return {}
    try:
        with open(m_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def extract_domain_context(manifest: Dict[str, Any]) -> Dict[str, Any]:
    if not manifest:
        return {
            "dataset_seed": None,
            "base_tiles": None,
            "apply_base_tiles_to_concepts": None,
            "shortcut_enabled": None,
            "shortcut_force_all": None,
        }
    g_snap = manifest.get("config_snapshot", {}).get("generator", {})
    return {
        "dataset_seed": manifest.get("seed", manifest.get("config_snapshot", {}).get("seed")),
        "base_tiles": g_snap.get("base_tiles", []),
        "apply_base_tiles_to_concepts": manifest.get("apply_base_tiles_to_concepts", False),
        "shortcut_enabled": bool(g_snap.get("shortcut_artifact", {}).get("enabled", False)),
        "shortcut_force_all": bool(manifest.get("shortcut_force_all", False)),
    }


def resolve_concept_pairs(
    concepts_root: str, cfg: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """
    Odczytuje listę par pojęć z manifest_v4.json katalogu pojęć (jedno źródło prawdy),
    a w przypadku jego braku spada bezpiecznie do bieżącego pliku --config.
    """
    manifest = read_manifest(concepts_root)
    manifest_pairs = manifest.get("config_snapshot", {}).get("generator", {}).get("concept_pairs")
    cfg_pairs = cfg["generator"]["concept_pairs"]

    if manifest_pairs:
        source_path = os.path.relpath(os.path.join(concepts_root, "manifest_v4.json"), BASE_DIR)
        if json.dumps(manifest_pairs, sort_keys=True) != json.dumps(cfg_pairs, sort_keys=True):
            print(
                f"[INFO] Definicje par pojęć wczytano bezpośrednio z manifestu katalogu pojęć: {source_path} "
                f"(liczba par: {len(manifest_pairs)})."
            )
        return manifest_pairs, source_path, manifest

    return cfg_pairs, "config_cli", manifest


# =============================================================================
# 2. JEDNONEURONOWA SONDA CAV, EKSTRAKCJA FLATTEN I TEST PERMUTACYJNY
# =============================================================================

class SingleNeuronCAVProbe(nn.Module):
    """
    Pojedynczy neuron po warstwie Flatten: z(h) = w^T h + b.
    Wybór 'sigmoid' lub przeskalowanego 'tanh' wyznacza tę samą hiperpłaszczyznę graniczną
    w^T h + b = 0 dla progu p = 0.5, ponieważ 0.5 * (tanh(z) + 1) == sigmoid(2 * z).
    """

    def __init__(self, in_dim: int, activation: str = "sigmoid") -> None:
        super().__init__()
        if activation not in ("sigmoid", "tanh"):
            raise ValueError(f"Dozwolone aktywacje: 'sigmoid' lub 'tanh' (podano: {activation}).")
        self.linear = nn.Linear(in_dim, 1, bias=True)
        self.activation = activation

    def logit(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h).squeeze(-1)

    def prob(self, h: torch.Tensor) -> torch.Tensor:
        z = self.logit(h)
        if self.activation == "sigmoid":
            return torch.sigmoid(z)
        return 0.5 * (torch.tanh(z) + 1.0)

    def unit_cav(self) -> torch.Tensor:
        w = self.linear.weight.detach().squeeze(0)
        return w / torch.linalg.norm(w, ord=2).clamp_min(1e-12)


@torch.no_grad()
def extract_flatten_from_dir(
    model: CustomHistologyCNN,
    folder: str,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Wyznacza wektory aktywacji h po warstwie Flatten w porcjach (ochrona VRAM przy dużych zbiorach)."""
    model.eval()
    tf = get_transform(image_size)
    paths = sorted(glob(os.path.join(folder, "*.png")))
    if not paths:
        raise FileNotFoundError(f"Brak plików PNG w katalogu: {folder}")

    chunks: List[torch.Tensor] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        tensors = []
        for p in batch_paths:
            with Image.open(p) as im:
                tensors.append(tf(im.convert("RGB")))
        batch = torch.stack(tensors, dim=0).to(device)
        chunks.append(model.extract_flatten(batch))

    return torch.cat(chunks, dim=0)


def split_concept_tensors(
    h_neg: torch.Tensor, h_pos: torch.Tensor, train_ratio: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    idx_neg = torch.randperm(h_neg.size(0), generator=gen).to(h_neg.device)
    idx_pos = torch.randperm(h_pos.size(0), generator=gen).to(h_pos.device)

    n_tr_neg = max(1, int(train_ratio * h_neg.size(0)))
    n_tr_pos = max(1, int(train_ratio * h_pos.size(0)))

    X_tr = torch.cat([h_neg[idx_neg[:n_tr_neg]], h_pos[idx_pos[:n_tr_pos]]], dim=0)
    y_tr = torch.cat([
        torch.zeros(n_tr_neg, device=h_neg.device),
        torch.ones(n_tr_pos, device=h_pos.device),
    ])

    X_val = torch.cat([h_neg[idx_neg[n_tr_neg:]], h_pos[idx_pos[n_tr_pos:]]], dim=0)
    y_val = torch.cat([
        torch.zeros(h_neg.size(0) - n_tr_neg, device=h_neg.device),
        torch.ones(h_pos.size(0) - n_tr_pos, device=h_pos.device),
    ])
    return X_tr, y_tr, X_val, y_val


def train_single_neuron_probe(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    activation: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> Tuple[SingleNeuronCAVProbe, float, float]:
    torch.manual_seed(seed)
    X_in = X_tr.detach()
    y_in = y_tr.detach()

    with torch.enable_grad():
        probe = SingleNeuronCAVProbe(X_in.size(1), activation=activation).to(X_in.device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
        logit_scale = 1.0 if activation == "sigmoid" else 2.0

        for _ in range(epochs):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(logit_scale * probe.logit(X_in), y_in)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        tr_acc = float(((probe.prob(X_in) >= 0.5).float() == y_in).float().mean().item() * 100.0)
        va_acc = float(((probe.prob(X_val) >= 0.5).float() == y_val).float().mean().item() * 100.0)
    return probe, tr_acc, va_acc


def train_permuted_label_probes(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    activation: str,
    num_permutations: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> torch.Tensor:
    """
    Trenuje równolegle K pojedynczych neuronów na tych samych danych X_tr, lecz z losowo
    pomieszanymi etykietami pojęcia. Zwraca macierz jednostkowych wektorów [K, flat_dim].
    """
    X_in = X_tr.detach()
    n_samples, flat_dim = X_in.shape

    gen = torch.Generator().manual_seed(seed + 999)
    y_cpu = y_tr.detach().cpu()
    perm_cols = [y_cpu[torch.randperm(n_samples, generator=gen)] for _ in range(num_permutations)]
    Y_perm = torch.stack(perm_cols, dim=1).to(X_in.device)

    torch.manual_seed(seed + 1999)
    with torch.enable_grad():
        batched_probes = nn.Linear(flat_dim, num_permutations, bias=True).to(X_in.device)
        optimizer = torch.optim.AdamW(batched_probes.parameters(), lr=lr, weight_decay=weight_decay)
        logit_scale = 1.0 if activation == "sigmoid" else 2.0

        for _ in range(epochs):
            optimizer.zero_grad()
            loss = (
                F.binary_cross_entropy_with_logits(logit_scale * batched_probes(X_in), Y_perm)
                * num_permutations
            )
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        W_perm = batched_probes.weight.detach()
        V_perm = W_perm / torch.linalg.norm(W_perm, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
    return V_perm


# =============================================================================
# 3. ANALIZA GEOMETRYCZNA PODPRZESTRZENI GŁOWY, GRADIENTY FLOAT64 I WYKRESY
# =============================================================================

def compute_head_rowspace_basis(model: CustomHistologyCNN) -> Tuple[torch.Tensor, int]:
    """Wyznacza za pomocą SVD ortonormalną bazę przestrzeni wierszy pierwszej warstwy głowy W_1."""
    W1 = model.get_first_head_weight().double()
    _, S, Vh = torch.linalg.svd(W1, full_matrices=False)
    tol = float(S.max().item()) * max(W1.shape) * torch.finfo(torch.float64).eps
    rank = int((S > tol).sum().item())
    return Vh[:rank], rank


def compute_filtered_gradients(
    model: CustomHistologyCNN,
    h_target_all: torch.Tensor,
    target_class: int,
    include_misclassified: bool = False,
) -> Dict[str, Any]:
    """
    Domyślnie filtruje obrazy klasy docelowej do poprawnie sklasyfikowanych (pred == target_class),
    a następnie oblicza w float64 gradient różnicy logitów ∇_h (z_target - z_other) oraz ∇_h P.
    """
    model_f64 = model.double().eval()
    try:
        with torch.no_grad():
            logits_all = model_f64.forward_from_flatten(h_target_all.double())
            preds_all = logits_all.argmax(dim=1)
            correct_mask = preds_all == target_class

        n_total = int(h_target_all.size(0))
        n_correct = int(correct_mask.sum().item())
        n_rejected = n_total - n_correct

        if include_misclassified:
            use_mask = torch.ones_like(correct_mask, dtype=torch.bool)
        else:
            if n_correct == 0:
                raise RuntimeError(
                    f"Model sklasyfikował poprawnie 0/{n_total} obrazów klasy docelowej na tym zbiorze testowym "
                    "(silny spadek generalizacji lub załamanie modelu po usunięciu artefaktu skrótu). "
                    "Do analizy wrażliwości CAV użyj zbioru testowego z rozkładu treningowego albo przekaż --include-misclassified."
                )
            use_mask = correct_mask

        with torch.enable_grad():
            h_used = h_target_all[use_mask].detach().double().requires_grad_(True)
            logits = model_f64.forward_from_flatten(h_used)
            other_class = 1 - target_class
            delta_z = logits[:, target_class] - logits[:, other_class]
            delta_z.sum().backward()

        grad_delta = h_used.grad.detach()
        with torch.no_grad():
            p_target = torch.sigmoid(delta_z)
            slope = torch.sigmoid(delta_z) * torch.sigmoid(-delta_z)
            grad_prob = slope.unsqueeze(1) * grad_delta
    finally:
        model.float()

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_used": int(use_mask.sum().item()),
        "n_rejected": 0 if include_misclassified else n_rejected,
        "include_misclassified": bool(include_misclassified),
        "p_target": p_target.detach(),
        "grad_delta": grad_delta.detach(),
        "grad_prob": grad_prob.detach(),
    }


def save_diagnostic_plot(
    p_other: np.ndarray,
    p_target: np.ndarray,
    other_class_label: str,
    target_class_label: str,
    mean_cos_obs: float,
    perm_mean_cosines: np.ndarray,
    activation: str,
    pair_name: str,
    pos_name: str,
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    prob_bins = np.linspace(0.0, 1.0, 26)
    ax1.hist(p_other, bins=prob_bins, alpha=0.75, label=f"Klasa referencyjna ({other_class_label})", color="#3b82f6")
    ax1.hist(p_target, bins=prob_bins, alpha=0.75, label=f"Klasa docelowa ({target_class_label})", color="#ef4444")
    ax1.axvline(0.5, color="black", linestyle="--", linewidth=2, label="Próg decyzyjny 0.5")
    ax1.set_title(f"1. Reakcja neuronu CAV na obrazy testowe ({activation.upper()})", fontsize=10.5)
    ax1.set_xlabel("Odpowiedź neuronu pojęcia (0 = strona negatywna, 1 = strona pozytywna)")
    ax1.set_ylabel("Liczba obrazów testowych")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5)

    low = min(float(np.min(perm_mean_cosines)), -0.12, mean_cos_obs) - 0.04
    high = max(float(np.max(perm_mean_cosines)), mean_cos_obs, 0.35) + 0.05
    perm_bins = np.linspace(low, high, 30)

    ax2.hist(
        perm_mean_cosines,
        bins=perm_bins,
        alpha=0.65,
        color="#94a3b8",
        edgecolor="#475569",
        label=f"Losowo pomieszane etykiety (K={len(perm_mean_cosines)})",
    )
    ax2.axvline(0.0, color="black", linestyle=":", linewidth=1.2, label="Brak związku (0.0)")
    ax2.axvline(
        mean_cos_obs,
        color="#059669",
        linestyle="-",
        linewidth=2.8,
        label=f"Badane pojęcie: {pos_name} ({mean_cos_obs:+.3f})",
    )
    ax2.set_title(f"2. Wpływ pojęcia na decyzję CNN vs przypadek losowy\n[{pair_name}]", fontsize=10.5)
    ax2.set_xlabel("Zgodność kierunku pojęcia z kierunkiem klasy docelowej (cosinus)")
    ax2.set_ylabel("Liczba prób losowych")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. GŁÓWNA PĘTLA ANALIZY CAV / TCAV (CLI)
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analiza CAV V4.3 po warstwie Flatten.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Ścieżka do pliku JSON.")
    parser.add_argument("--seed", type=int, default=None, help="Nadpisz ziarno losowości (do powtórzeń 3–5 seedów).")
    parser.add_argument("--activation", choices=["sigmoid", "tanh"], default=None)
    parser.add_argument(
        "--datasets-dir",
        type=str,
        default=None,
        help="Katalog ze zbiorem testowym (np. datasets_v4_noise12 lub datasets_v4_stage3_clean).",
    )
    parser.add_argument(
        "--concepts-dir",
        type=str,
        default=None,
        help="Katalog ze zbiorami pojęć CAV (domyślnie jak --datasets-dir; podaj datasets_v4 dla czystych wzorców).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Ścieżka do pliku wag .pth (domyślnie czytana z paths.best_model_name w konfiguracji).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Etykieta scenariusza dopisywana do nazw wykresów i raportu JSON.",
    )
    parser.add_argument(
        "--include-misclassified",
        action="store_true",
        help="Wyłącz filtrowanie błędnych predykcji przy obliczaniu gradientów (do diagnostyki kolapsu).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Brak pliku konfiguracji: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    seed = int(cfg["seed"])
    set_seed(seed)

    datasets_dir = resolve_dir(args.datasets_dir or cfg["paths"]["datasets_dir"])
    concepts_root = resolve_dir(args.concepts_dir) if args.concepts_dir else datasets_dir
    models_dir = resolve_dir(cfg["paths"]["models_dir"])
    logs_dir = resolve_dir(cfg["paths"]["logs_dir"])
    cav_cfg = cfg["cav"]

    activation = args.activation or cav_cfg["activation"]
    target_class = int(cav_cfg["target_class_index"])
    num_perms = int(cav_cfg["num_permutations"])

    safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (args.tag or "")).strip("_")
    tag_suffix = f"_{safe_tag}" if safe_tag else ""

    default_model_name = normalize_model_filename(
        cfg.get("paths", {}).get("best_model_name", BASELINE_MODEL_FILENAME)
    )
    ckpt_path = resolve_dir(args.checkpoint) if args.checkpoint else os.path.join(models_dir, default_model_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Brak modelu '{ckpt_path}'. Uruchom najpierw: python train_v4.py")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_size = ckpt.get("image_size", cfg["generator"]["image_size"])
        m_cfg = ckpt.get("model_config", cfg["model"])
        class_names: List[str] = ckpt.get("class_names", [c["name"] for c in cfg["generator"]["classes"]])
        ckpt_seed = ckpt.get("seed")
        state_dict = ckpt["state_dict"]
    else:
        raw_size = cfg["generator"]["image_size"]
        m_cfg = cfg["model"]
        class_names = [c["name"] for c in cfg["generator"]["classes"]]
        ckpt_seed = None
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    image_size = int(raw_size[0]) if isinstance(raw_size, (list, tuple)) else int(raw_size)

    test_cls_root = os.path.join(datasets_dir, "classification", "test")
    if not os.path.isdir(test_cls_root):
        raise FileNotFoundError(f"Brak katalogu testowego '{test_cls_root}'. Uruchom najpierw generator_v4.py.")

    found_test_dirs = sorted(
        d for d in os.listdir(test_cls_root) if os.path.isdir(os.path.join(test_cls_root, d))
    )
    if found_test_dirs != list(class_names):
        raise ValueError(
            f"Niezgodność klas między zbiorem testowym ({found_test_dirs}) a checkpointem ({class_names})."
        )

    model = CustomHistologyCNN(
        image_size=(image_size, image_size),
        conv_channels=m_cfg["conv_channels"],
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_classes=len(class_names),
        dropout_p=float(m_cfg["dropout_p"]),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    V_basis, subspace_rank = compute_head_rowspace_basis(model)

    other_class = 1 - target_class
    h_test_target_all = extract_flatten_from_dir(
        model, os.path.join(test_cls_root, class_names[target_class]), image_size, device
    )
    h_test_other_all = extract_flatten_from_dir(
        model, os.path.join(test_cls_root, class_names[other_class]), image_size, device
    )

    grad_info = compute_filtered_gradients(
        model,
        h_test_target_all,
        target_class=target_class,
        include_misclassified=bool(args.include_misclassified),
    )
    grad_delta = grad_info["grad_delta"]
    grad_prob = grad_info["grad_prob"]
    delta_norms = torch.linalg.norm(grad_delta, ord=2, dim=1).clamp_min(1e-300)
    prob_grad_norms = torch.linalg.norm(grad_prob, ord=2, dim=1)

    concept_pairs, pairs_source, concepts_manifest = resolve_concept_pairs(concepts_root, cfg)
    test_manifest = read_manifest(datasets_dir)
    test_domain_meta = extract_domain_context(test_manifest)
    concepts_domain_meta = extract_domain_context(concepts_manifest)

    rel_ds = os.path.relpath(datasets_dir, BASE_DIR)
    rel_concepts = os.path.relpath(concepts_root, BASE_DIR)
    rel_ckpt = os.path.relpath(ckpt_path, BASE_DIR)

    print(
        f"\n=== ANALIZA CAV V4.3 PO WARSTWIE FLATTEN "
        f"(Seed = {seed}, D = {model.flat_dim}, podprzestrzeń głowy = {subspace_rank}D) ==="
    )
    print(f"Model: {rel_ckpt} | Zbiór testowy: {rel_ds} | Pojęcia CAV: {rel_concepts} (definicje: {pairs_source})")
    print(f"Aktywacja sondy: {activation.upper()} (próg decyzyjny 0.5 <=> w^T h + b = 0)")
    print(
        f"Klasa docelowa ({class_names[target_class]}): poprawnych {grad_info['n_correct']}/{grad_info['n_total']} | "
        f"użyto do gradientów: {grad_info['n_used']} (odrzucono: {grad_info['n_rejected']})"
    )

    all_pair_reports: List[Dict[str, Any]] = []
    os.makedirs(logs_dir, exist_ok=True)

    for pair in concept_pairs:
        pair_name = pair["pair_name"]
        neg_name = pair["negative"]["name"]
        pos_name = pair["positive"]["name"]
        role = pair.get("role", "unspecified")

        h_neg = extract_flatten_from_dir(model, os.path.join(concepts_root, "concepts", neg_name), image_size, device)
        h_pos = extract_flatten_from_dir(model, os.path.join(concepts_root, "concepts", pos_name), image_size, device)

        X_tr, y_tr, X_val, y_val = split_concept_tensors(
            h_neg, h_pos, train_ratio=float(cav_cfg["train_ratio"]), seed=seed
        )

        probe, tr_acc, va_acc = train_single_neuron_probe(
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            activation=activation,
            epochs=int(cav_cfg["probe_epochs"]),
            lr=float(cav_cfg["probe_lr"]),
            weight_decay=float(cav_cfg["probe_weight_decay"]),
            seed=seed,
        )
        V_perm = train_permuted_label_probes(
            X_tr=X_tr,
            y_tr=y_tr,
            activation=activation,
            num_permutations=num_perms,
            epochs=int(cav_cfg["probe_epochs"]),
            lr=float(cav_cfg["probe_lr"]),
            weight_decay=float(cav_cfg["probe_weight_decay"]),
            seed=seed,
        ).double()

        v_c = probe.unit_cav()
        v_c_f64 = v_c.double()

        with torch.no_grad():
            p_cav_target = probe.prob(h_test_target_all)
            p_cav_other = probe.prob(h_test_other_all)

            sens_delta = grad_delta @ v_c_f64
            cos_delta = sens_delta / delta_norms
            tcav_q_pct = float((sens_delta > 0).double().mean().item() * 100.0)
            mean_cos = float(cos_delta.mean().item())

            sens_prob = grad_prob @ v_c_f64
            mean_prob_deriv = float(sens_prob.mean().item())
            mean_prob_grad_norm = float(prob_grad_norms.mean().item())

            cos_max_bound = float(torch.linalg.norm(V_basis @ v_c_f64, ord=2).item())
            relative_subspace_cos = mean_cos / max(cos_max_bound, 1e-12)

            perm_sens_matrix = grad_delta @ V_perm.T
            perm_cos_matrix = perm_sens_matrix / delta_norms.unsqueeze(1)
            perm_mean_cosines = perm_cos_matrix.mean(dim=0)
            perm_tcav_scores = (perm_sens_matrix > 0).double().mean(dim=0) * 100.0

            n_exceed = int((perm_mean_cosines.abs() >= abs(mean_cos)).sum().item())
            p_perm_two_sided = (1.0 + n_exceed) / (num_perms + 1.0)

        plot_path = os.path.join(logs_dir, f"cav_{pair_name}{tag_suffix}_v4.png")
        save_diagnostic_plot(
            p_other=p_cav_other.cpu().numpy(),
            p_target=p_cav_target.cpu().numpy(),
            other_class_label=class_names[other_class],
            target_class_label=class_names[target_class],
            mean_cos_obs=mean_cos,
            perm_mean_cosines=perm_mean_cosines.cpu().numpy(),
            activation=activation,
            pair_name=pair_name,
            pos_name=pos_name,
            out_path=plot_path,
        )

        rel_plot = os.path.relpath(plot_path, BASE_DIR)
        report = {
            "pair_name": pair_name,
            "role": role,
            "tag": safe_tag or "baseline",
            "seed": seed,
            "checkpoint_seed": ckpt_seed,
            "checkpoint_path": rel_ckpt,
            "datasets_dir": rel_ds,
            "concepts_dir": rel_concepts,
            "concept_pairs_source": pairs_source,
            "concept_pair_spec": pair,
            "test_domain_context": test_domain_meta,
            "concepts_domain_context": concepts_domain_meta,
            "activation": activation,
            "concept_split": {"train": int(X_tr.size(0)), "val": int(X_val.size(0))},
            "probe_train_acc_pct": round(tr_acc, 2),
            "probe_val_acc_pct": round(va_acc, 2),
            "target_test_filtering": {
                "total": grad_info["n_total"],
                "correctly_classified": grad_info["n_correct"],
                "used_for_gradients": grad_info["n_used"],
                "rejected_misclassified": grad_info["n_rejected"],
                "include_misclassified": grad_info["include_misclassified"],
            },
            "mean_p_cav_on_test_target": round(float(p_cav_target.mean().item()), 4),
            "active_rate_on_test_target_pct": round(float((p_cav_target >= 0.5).float().mean().item() * 100.0), 2),
            "mean_p_cav_on_test_other": round(float(p_cav_other.mean().item()), 4),
            "mean_cos_grad_delta_vc": round(mean_cos, 4),
            "head_subspace_rank": subspace_rank,
            "theoretical_cos_max_in_head_subspace": round(cos_max_bound, 4),
            "relative_cos_to_subspace_max": round(relative_subspace_cos, 4),
            "tcav_q_from_logit_diff_pct": round(tcav_q_pct, 2),
            "mean_prob_directional_derivative": mean_prob_deriv,
            "mean_prob_gradient_norm": mean_prob_grad_norm,
            "permutation_null_control": {
                "num_permutations": num_perms,
                "perm_cos_mean": round(float(perm_mean_cosines.mean().item()), 4),
                "perm_cos_std": round(float(perm_mean_cosines.std(unbiased=True).item()), 4),
                "perm_cos_max_abs": round(float(perm_mean_cosines.abs().max().item()), 4),
                "perm_tcav_mean_pct": round(float(perm_tcav_scores.mean().item()), 2),
                "empirical_p_value_two_sided": round(p_perm_two_sided, 6),
            },
            "plot_path": rel_plot,
        }
        all_pair_reports.append(report)

        is_significant = "TAK (istotne statystycznie)" if p_perm_two_sided < 0.05 else "NIE (poziom losowy)"
        print(f"\n--- WYNIKI DLA POJĘCIA: {pair_name} ({neg_name} -> {pos_name}) [{role}] ---")
        print(f"  1. Trafność neuronu CAV (walidacja):         {va_acc:.1f}%")
        print(
            f"  2. Aktywacja neuronu na zbiorze testowym:    "
            f"docelowa = {p_cav_target.mean().item():.2f} | referencyjna = {p_cav_other.mean().item():.2f} (próg 0.50)"
        )
        print(f"  3. Udział obrazów z dodatnim wpływem (TCAV): {tcav_q_pct:.1f}%")
        print(
            f"  4. Zgodność z decyzją CNN:                   cos = {mean_cos:+.3f} "
            f"(losowe tło: {perm_mean_cosines.mean().item():+.3f}, p = {p_perm_two_sided:.4f}) -> {is_significant}"
        )
        print(
            f"  5. Zgodność względem maksimum podprzestrzeni: cos / cos_max = {relative_subspace_cos * 100:.1f}% "
            f"(cos_max = {cos_max_bound:.3f})"
        )
        print(f"  [Wykres]: {rel_plot}")

    summary_path = os.path.join(logs_dir, f"cav_summary{tag_suffix}_v4.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_pair_reports, f, indent=2, ensure_ascii=False)
    print(f"\n[ZAPISANO] Pełny raport JSON: {os.path.relpath(summary_path, BASE_DIR)}")


if __name__ == "__main__":
    main()