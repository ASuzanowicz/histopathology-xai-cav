"""
cav_v4.py
Analiza CAV / TCAV pojedynczym neuronem po warstwie Flatten (V4):
1) Pojedynczy neuron po Flatten (Sigmoid lub Tanh z progiem 0.5 <=> w^T h + b = 0).
2) Filtr obrazów klasy docelowej do poprawnie sklasyfikowanych próbek (z zapisem liczby odrzuconych).
3) Cosinus zgodności i TCAV_Q liczone z gradientu różnicy logitów ∇_h Δz (odpornego na nasycenie σ),
   natomiast wielkość gradientu prawdopodobieństwa ∇_h P(c_2 | h) raportowana oddzielnie.
4) Górna granica geometryczna cos_max = ||P_Row(W_1) v_C||_2 wynikająca z 32-wymiarowej głowy MLP.
5) Test permutacyjny (K = 100 sond uczonych na losowo pomieszanych etykietach pojęcia).

Uruchomienie (PyCharm Run / CLI):  python cav_v4.py
Zmiana aktywacji z CLI:            python cav_v4.py --activation tanh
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
from train_v4 import DEFAULT_CONFIG_PATH, get_transform

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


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
    model: CustomHistologyCNN, folder: str, image_size: int, device: torch.device
) -> torch.Tensor:
    model.eval()
    tf = get_transform(image_size)
    paths = sorted(glob(os.path.join(folder, "*.png")))
    if not paths:
        raise FileNotFoundError(f"Brak plików PNG w katalogu: {folder}")
    tensors = [tf(Image.open(p).convert("RGB")) for p in paths]
    batch = torch.stack(tensors, dim=0).to(device)
    return model.extract_flatten(batch)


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
    Y_perm = torch.stack(perm_cols, dim=1).to(X_in.device)  # [N_tr, K]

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
        W_perm = batched_probes.weight.detach()  # [K, flat_dim]
        V_perm = W_perm / torch.linalg.norm(W_perm, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
    return V_perm


def compute_head_rowspace_basis(model: CustomHistologyCNN) -> Tuple[torch.Tensor, int]:
    """
    Wyznacza za pomocą SVD ortonormalną bazę przestrzeni wierszy pierwszej warstwy głowy W_1.
    Każdy gradient ∇_h Δz(h) leży w tej podprzestrzeni (dim <= 32).
    """
    W1 = model.get_first_head_weight().double()  # [mlp_dim, flat_dim]
    _, S, Vh = torch.linalg.svd(W1, full_matrices=False)
    tol = float(S.max().item()) * max(W1.shape) * torch.finfo(torch.float64).eps
    rank = int((S > tol).sum().item())
    return Vh[:rank], rank  # [rank, flat_dim]


def compute_filtered_gradients(
    model: CustomHistologyCNN,
    h_target_all: torch.Tensor,
    target_class: int,
) -> Dict[str, Any]:
    """
    Filtruje obrazy klasy docelowej do poprawnie sklasyfikowanych (pred == target_class),
    a następnie oblicza w float64:
      - grad_delta = ∇_h (z_target - z_other) (kierunek niewrażliwy na nasycenie Sigmoida),
      - grad_prob  = σ(Δz)σ(-Δz) * grad_delta (wielkość wrażliwości prawdopodobieństwa).
    """
    model_f64 = model.double().eval()
    with torch.no_grad():
        logits_all = model_f64.forward_from_flatten(h_target_all.double())
        preds_all = logits_all.argmax(dim=1)
        correct_mask = preds_all == target_class

    n_total = int(h_target_all.size(0))
    n_correct = int(correct_mask.sum().item())
    n_rejected = n_total - n_correct
    if n_correct == 0:
        model.float()
        raise RuntimeError("Model nie sklasyfikował poprawnie żadnego obrazu klasy docelowej w zbiorze testowym.")

    with torch.enable_grad():
        h_correct = h_target_all[correct_mask].detach().double().requires_grad_(True)
        logits = model_f64.forward_from_flatten(h_correct)
        other_class = 1 - target_class
        delta_z = logits[:, target_class] - logits[:, other_class]
        delta_z.sum().backward()

    grad_delta = h_correct.grad.detach()
    with torch.no_grad():
        p_target = torch.sigmoid(delta_z)
        slope = torch.sigmoid(delta_z) * torch.sigmoid(-delta_z)
        grad_prob = slope.unsqueeze(1) * grad_delta

    model.float()
    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_rejected": n_rejected,
        "p_target": p_target.detach(),
        "grad_delta": grad_delta.detach(),
        "grad_prob": grad_prob.detach(),
    }


def save_diagnostic_plot(
    p_healthy: np.ndarray,
    p_tumor: np.ndarray,
    mean_cos_obs: float,
    cos_max_bound: float,
    perm_mean_cosines: np.ndarray,
    activation: str,
    pair_name: str,
    subspace_rank: int,
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    prob_bins = np.linspace(0.0, 1.0, 26)
    ax1.hist(p_healthy, bins=prob_bins, alpha=0.75, label="Klasa zdrowa (małe jądra)", color="#3b82f6")
    ax1.hist(p_tumor, bins=prob_bins, alpha=0.75, label="Klasa chora (duże jądra)", color="#ef4444")
    ax1.axvline(0.5, color="black", linestyle="--", linewidth=2, label="Próg decyzyjny 0.5")
    ax1.set_title(f"1. Reakcja neuronu CAV na obrazy testowe ({activation.upper()})")
    ax1.set_xlabel("Odpowiedź neuronu pojęcia (0 = małe, 1 = duże)")
    ax1.set_ylabel("Liczba obrazów testowych")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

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
        label=f"Badane pojęcie: duże jądra ({mean_cos_obs:+.3f})",
    )
    ax2.set_title("2. Wpływ pojęcia na decyzję sieci CNN vs przypadek losowy")
    ax2.set_xlabel("Zgodność kierunku pojęcia z kierunkiem klasy chorej (cosinus)")
    ax2.set_ylabel("Liczba prób losowych")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza CAV V4 po warstwie Flatten.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--activation", choices=["sigmoid", "tanh"], default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    datasets_dir = os.path.join(BASE_DIR, cfg["paths"]["datasets_dir"])
    models_dir = os.path.join(BASE_DIR, cfg["paths"]["models_dir"])
    logs_dir = os.path.join(BASE_DIR, cfg["paths"]["logs_dir"])
    cav_cfg = cfg["cav"]

    activation = args.activation or cav_cfg["activation"]
    target_class = int(cav_cfg["target_class_index"])
    num_perms = int(cav_cfg["num_permutations"])

    ckpt_path = os.path.join(models_dir, "custom_cnn_v4_best.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Brak modelu '{ckpt_path}'. Uruchom najpierw: python train_v4.py")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    image_size = int(ckpt["image_size"])
    m_cfg = ckpt["model_config"]
    class_names: List[str] = ckpt["class_names"]

    model = CustomHistologyCNN(
        image_size=(image_size, image_size),
        conv_channels=m_cfg["conv_channels"],
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_classes=len(class_names),
        dropout_p=float(m_cfg["dropout_p"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    V_basis, subspace_rank = compute_head_rowspace_basis(model)

    other_class = 1 - target_class
    h_test_target_all = extract_flatten_from_dir(
        model, os.path.join(datasets_dir, "classification", "test", class_names[target_class]), image_size, device
    )
    h_test_other_all = extract_flatten_from_dir(
        model, os.path.join(datasets_dir, "classification", "test", class_names[other_class]), image_size, device
    )

    grad_info = compute_filtered_gradients(model, h_test_target_all, target_class=target_class)
    grad_delta = grad_info["grad_delta"]
    grad_prob = grad_info["grad_prob"]
    delta_norms = torch.linalg.norm(grad_delta, ord=2, dim=1).clamp_min(1e-300)
    prob_grad_norms = torch.linalg.norm(grad_prob, ord=2, dim=1)

    print(f"\n=== ANALIZA CAV V4 PO WARSTWIE FLATTEN (D = {model.flat_dim}, podprzestrzeń głowy = {subspace_rank}D) ===")
    print(f"Aktywacja sondy: {activation.upper()} (próg decyzyjny 0.5 <=> w^T h + b = 0)")
    print(
        f"Filtr klasy docelowej ({class_names[target_class]}): użyto {grad_info['n_correct']}/{grad_info['n_total']} "
        f"poprawnie sklasyfikowanych obrazów (odrzucono błędnych: {grad_info['n_rejected']})"
    )

    all_pair_reports: List[Dict[str, Any]] = []
    os.makedirs(logs_dir, exist_ok=True)

    for pair in cfg["generator"]["concept_pairs"]:
        pair_name = pair["pair_name"]
        neg_name = pair["negative"]["name"]
        pos_name = pair["positive"]["name"]

        h_neg = extract_flatten_from_dir(model, os.path.join(datasets_dir, "concepts", neg_name), image_size, device)
        h_pos = extract_flatten_from_dir(model, os.path.join(datasets_dir, "concepts", pos_name), image_size, device)

        X_tr, y_tr, X_val, y_val = split_concept_tensors(
            h_neg, h_pos, train_ratio=float(cav_cfg["train_ratio"]), seed=seed
        )

        # 1. Trening właściwego neuronu CAV oraz K neuronów permutacyjnych (z aktywnym autogradem)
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

        # 2. Ewaluacja aktywacji, rzutu na podprzestrzeń 32D oraz rozkładu permutacyjnego (bez grafu)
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

        plot_path = os.path.join(logs_dir, f"cav_{pair_name}_v4.png")
        save_diagnostic_plot(
            p_healthy=p_cav_other.cpu().numpy(),
            p_tumor=p_cav_target.cpu().numpy(),
            mean_cos_obs=mean_cos,
            cos_max_bound=cos_max_bound,
            perm_mean_cosines=perm_mean_cosines.cpu().numpy(),
            activation=activation,
            pair_name=pair_name,
            subspace_rank=subspace_rank,
            out_path=plot_path,
        )

        report = {
            "pair_name": pair_name,
            "role": "positive_control (pojęcie zgodne z cechą definiującą klasy)",
            "activation": activation,
            "concept_split": {"train": int(X_tr.size(0)), "val": int(X_val.size(0))},
            "probe_train_acc_pct": round(tr_acc, 2),
            "probe_val_acc_pct": round(va_acc, 2),
            "target_test_filtering": {
                "total": grad_info["n_total"],
                "correctly_classified_used": grad_info["n_correct"],
                "rejected_misclassified": grad_info["n_rejected"],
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
            "plot_path": plot_path,
        }
        all_pair_reports.append(report)

        is_significant = "TAK (wynik istotny statystycznie)" if p_perm_two_sided < 0.05 else "NIE (poziom losowy)"
        print(f"\n--- WYNIKI DLA POJĘCIA: {pair_name} ({neg_name} -> {pos_name}) ---")
        print(
            f"  1. Czy neuron CAV rozróżnia pojęcie?         {va_acc:.1f}% trafności (walidacja na nowych przykładach)")
        print(
            f"  2. Aktywacja neuronu na zbiorze testowym:    "
            f"klasa chora = {p_cav_target.mean().item():.2f} | klasa zdrowa = {p_cav_other.mean().item():.2f} (próg 0.50)"
        )
        print(f"  3. Udział obrazów z dodatnim wpływem (TCAV): {tcav_q_pct:.1f}% obrazów klasy chorej")
        print(
            f"  4. Siła zgodności z decyzją sieci CNN:       cos = {mean_cos:+.3f} "
            f"(losowe tło: {perm_mean_cosines.mean().item():+.3f}, p = {p_perm_two_sided:.4f}) -> {is_significant}"
        )
        print(f"  [Wykres]: {plot_path}")

    summary_path = os.path.join(logs_dir, "cav_summary_v4.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_pair_reports, f, indent=2, ensure_ascii=False)
    print(f"\n[ZAPISANO] Pełny raport JSON: {summary_path}")


if __name__ == "__main__":
    main()