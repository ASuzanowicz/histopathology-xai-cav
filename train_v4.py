"""
train_v4.py
Dwutrybowy moduł treningu oraz niezależnej ewaluacji sieci CustomHistologyCNN (Architektura V4.3).
Obsługuje dwa protokoły badawcze:
  1. Pełny trening od zera (--auto / --train) z izolacją nazw wag i logów (--model-name).
  2. Ewaluacja zamrożonego modelu (--eval-only --datasets-dir ... --checkpoint ... --tag ...).
Weryfikuje ścisłą zgodność kolejności klas między ImageFolder, konfiguracją JSON oraz checkpointem .pth.
Obsługuje nadpisanie ziarna (--seed) do powtórzeń wieloziarnowych; ziarno zapisywane jest w checkpoincie.

Przykłady:
  python train_v4.py --auto
  python train_v4.py --config config_stage3_shortcut.json --auto
  python train_v4.py --config config_stage3_shortcut.json --auto --seed 43 --datasets-dir datasets_v4_s3_seed43 --model-name custom_cnn_v4_s3_seed43.pth
  python train_v4.py --config config_stage3_shortcut.json --eval-only --datasets-dir datasets_v4_stage3_clean --tag shortcut_on_clean_counterfactual
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_v4 import CustomHistologyCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config_v4.json")
BASELINE_MODEL_FILENAME = "custom_cnn_v4_best.pth"


# =============================================================================
# 1. DETERMINIZM, TRANSFORMACJA, ŚCIEŻKI I WALIDACJA KLAS
# =============================================================================

def set_seed(seed: int) -> None:
    """Ustala ziarna generatorów losowych dla powtarzalności treningu i ewaluacji."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transform(image_size: int) -> transforms.Compose:
    """
    Standardowa transformacja wejściowa potoku V4: skalowanie do [-1, 1].
    Współdzielona pomiędzy train_v4.py oraz cav_v4.py.
    """
    size_val = int(image_size[0]) if isinstance(image_size, (tuple, list)) else int(image_size)
    return transforms.Compose([
        transforms.Resize((size_val, size_val)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def resolve_dir(raw_path: str) -> str:
    return raw_path if os.path.isabs(raw_path) else os.path.join(BASE_DIR, raw_path)


def normalize_model_filename(raw_name: str) -> str:
    clean = os.path.basename(raw_name.strip())
    if not clean:
        return BASELINE_MODEL_FILENAME
    return clean if clean.endswith(".pth") else f"{clean}.pth"


def resolve_paths(
    cfg: Dict[str, Any],
    datasets_dir_override: Optional[str] = None,
    model_name_override: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Zwraca ścieżki katalogów (datasets, models, logs) oraz docelową ścieżkę pliku wag modelu."""
    p_cfg = cfg.get("paths", {})
    datasets_dir = resolve_dir(datasets_dir_override or p_cfg.get("datasets_dir", "datasets_v4"))
    models_dir = resolve_dir(p_cfg.get("models_dir", "models_v4"))
    logs_dir = resolve_dir(p_cfg.get("logs_dir", "logs_v4"))
    raw_model_name = (
        model_name_override
        or p_cfg.get("best_model_name")
        or p_cfg.get("best_model_filename")
        or p_cfg.get("model_filename")
        or BASELINE_MODEL_FILENAME
    )
    best_model_path = os.path.join(models_dir, normalize_model_filename(raw_model_name))
    return datasets_dir, models_dir, logs_dir, best_model_path


def validate_class_order(
    actual_classes: List[str], expected_classes: Optional[List[str]], context_label: str
) -> None:
    """Chroni przed cichą zamianą indeksów klas przez alfabetyczne sortowanie w ImageFolder."""
    if not expected_classes:
        return
    if list(actual_classes) != list(expected_classes):
        raise ValueError(
            f"[{context_label}] Niezgodność kolejności klas! "
            f"ImageFolder={list(actual_classes)} != oczekiwane={list(expected_classes)}. "
            "Używaj prefiksów sortujących (np. class_0_..., class_1_...) zgodnych z konfiguracją."
        )


def create_model_from_config(
    cfg: Dict[str, Any],
    num_classes: int = 2,
    ckpt_meta: Optional[Dict[str, Any]] = None,
) -> CustomHistologyCNN:
    """Tworzy instancję CustomHistologyCNN (w trybie eval priorytet mają metadane checkpointu)."""
    m_cfg = (ckpt_meta.get("model_config") if ckpt_meta else None) or cfg.get("model", {})
    raw_size = (
        ckpt_meta.get("image_size")
        if (ckpt_meta and ckpt_meta.get("image_size") is not None)
        else cfg.get("generator", {}).get("image_size", 128)
    )
    if isinstance(raw_size, (int, float)):
        image_size: Tuple[int, int] = (int(raw_size), int(raw_size))
    else:
        vals = [int(x) for x in raw_size]
        image_size = (vals[0], vals[1] if len(vals) > 1 else vals[0])

    candidate_kwargs: Dict[str, Any] = {
        "image_size": image_size,
        "in_channels": 3,
        "conv_channels": tuple(int(c) for c in m_cfg.get("conv_channels", [32, 64, 128, 64])),
        "mlp_dim": int(m_cfg.get("mlp_dim", 32)),
        "dropout_p": float(m_cfg.get("dropout_p", 0.3)),
        "num_classes": int(num_classes),
    }
    sig = inspect.signature(CustomHistologyCNN.__init__)
    accepted_kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    return CustomHistologyCNN(**accepted_kwargs)


def load_checkpoint_metadata(
    checkpoint_path: str, device: torch.device
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Wczytuje plik .pth i rozdziela state_dict od słownika metadanych checkpointu."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Nie znaleziono pliku wag modelu: {checkpoint_path}")

    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], ckpt
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], ckpt
    return ckpt, {}


# =============================================================================
# 2. ŁADOWANIE DANYCH, PĘTLA EPOKI ORAZ WERYFIKACJA NA ZBIORZE TESTOWYM
# =============================================================================

def get_dataloaders(
    datasets_dir: str,
    batch_size: int,
    seed: int,
    image_size: int = 128,
    expected_classes: Optional[List[str]] = None,
) -> Tuple[Dict[str, DataLoader], List[str]]:
    """Buduje deterministyczne obiekty DataLoader dla podzbiorów train, val oraz test."""
    cls_root = os.path.join(datasets_dir, "classification")
    transform = get_transform(image_size)

    splits: Dict[str, datasets.ImageFolder] = {}
    for split_name in ("train", "val", "test"):
        split_dir = os.path.join(cls_root, split_name)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Brak podzbioru '{split_dir}'. Uruchom najpierw generator_v4.py."
            )
        ds = datasets.ImageFolder(root=split_dir, transform=transform)
        validate_class_order(list(ds.classes), expected_classes, f"split={split_name}")
        splits[split_name] = ds

    if not (splits["train"].classes == splits["val"].classes == splits["test"].classes):
        raise ValueError("Niespójne nazwy klas pomiędzy podzbiorami train/val/test.")

    g_loader = torch.Generator()
    g_loader.manual_seed(seed)

    loaders = {
        "train": DataLoader(
            splits["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=g_loader,
        ),
        "val": DataLoader(splits["val"], batch_size=batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(splits["test"], batch_size=batch_size, shuffle=False, num_workers=0),
    }
    return loaders, list(splits["train"].classes)


def get_test_only_dataloader(
    datasets_dir: str,
    batch_size: int,
    image_size: int = 128,
    expected_classes: Optional[List[str]] = None,
) -> Tuple[DataLoader, List[str]]:
    """Ładuje wyłącznie zbiór testowy z kontrolą kolejności klas."""
    test_dir = os.path.join(datasets_dir, "classification", "test")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(
            f"Brak katalogu testowego '{test_dir}'. Uruchom najpierw generator_v4.py."
        )
    test_ds = datasets.ImageFolder(root=test_dir, transform=get_transform(image_size))
    validate_class_order(list(test_ds.classes), expected_classes, "eval_only/test")
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return test_loader, list(test_ds.classes)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    """Wykonuje jedną epokę treningową (gdy podano optimizer) lub walidacyjną."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            out = model(images)
            logits = out[0] if isinstance(out, tuple) else out
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_n = labels.size(0)
            total_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(batch_n)

    mean_loss = total_loss / max(1, total)
    acc_pct = 100.0 * correct / max(1, total)
    return mean_loss, acc_pct


def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
    positive_class_idx: int = 1,
) -> Dict[str, Any]:
    """Oblicza zestaw metryk klasyfikacyjnych oraz macierz pomyłek na zbiorze testowym."""
    model.eval()
    total_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            out = model(images)
            logits = out[0] if isinstance(out, tuple) else out
            loss = criterion(logits, labels)

            total_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    total = max(1, len(all_labels))
    y_true = np.array(all_labels, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)

    test_loss = total_loss / total
    test_acc_pct = 100.0 * float((y_true == y_pred).mean())

    prec_arr, rec_arr, f1_arr, support_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    pos_idx = min(max(0, int(positive_class_idx)), len(class_names) - 1)
    per_class = {
        cls_name: {
            "precision": round(float(prec_arr[idx]), 4),
            "recall": round(float(rec_arr[idx]), 4),
            "f1_score": round(float(f1_arr[idx]), 4),
            "support": int(support_arr[idx]),
        }
        for idx, cls_name in enumerate(class_names)
    }

    return {
        "num_test_samples": int(len(all_labels)),
        "class_names": class_names,
        "test_loss": round(float(test_loss), 6),
        "test_acc_pct": round(float(test_acc_pct), 2),
        "positive_class": class_names[pos_idx],
        "precision": round(float(prec_arr[pos_idx]), 4),
        "recall": round(float(rec_arr[pos_idx]), 4),
        "f1_score": round(float(f1_arr[pos_idx]), 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
    }


def print_evaluation_report(metrics: Dict[str, Any], header_title: str) -> None:
    """Wypisuje czytelne podsumowanie wyników klasyfikacji w konsoli."""
    cm = metrics["confusion_matrix"]
    c_names = metrics["class_names"]
    print(f"\n=== {header_title} ===")
    print(f"  Liczba obrazów testowych:      {metrics['num_test_samples']}")
    print(f"  Dokładność całkowita (Acc):    {metrics['test_acc_pct']:.2f}% (strata: {metrics['test_loss']:.4f})")
    print(
        f"  Klasa docelowa ({metrics['positive_class']}): "
        f"Precision = {metrics['precision']:.4f} | Recall = {metrics['recall']:.4f} | F1 = {metrics['f1_score']:.4f}"
    )
    print("  Macierz pomyłek (wiersze = prawda, kolumny = predykcja sieci):")
    for idx, row in enumerate(cm):
        label_name = c_names[idx] if idx < len(c_names) else f"class_{idx}"
        print(f"    {label_name:22s}: {row}")


def plot_learning_curves(
    history: List[Dict[str, float]], best_epoch: int, out_path: str
) -> None:
    """Zapisuje dwupanelowy wykres przebiegu funkcji straty oraz dokładności."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    epochs = [int(r["epoch"]) for r in history]
    tr_loss = [r["train_loss"] for r in history]
    va_loss = [r["val_loss"] for r in history]
    tr_acc = [r["train_acc_pct"] for r in history]
    va_acc = [r["val_acc_pct"] for r in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax1.plot(epochs, tr_loss, marker="o", markersize=3.5, label="Train Loss", color="#2563eb")
    ax1.plot(epochs, va_loss, marker="s", markersize=3.5, label="Val Loss", color="#dc2626")
    ax1.axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.6, label=f"Najlepsza epoka ({best_epoch})")
    ax1.set_title("Przebieg funkcji straty (Cross-Entropy)")
    ax1.set_xlabel("Epoka")
    ax1.set_ylabel("Strata")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, tr_acc, marker="o", markersize=3.5, label="Train Acc (%)", color="#2563eb")
    ax2.plot(epochs, va_acc, marker="s", markersize=3.5, label="Val Acc (%)", color="#dc2626")
    ax2.axvline(best_epoch, color="#059669", linestyle="--", linewidth=1.6, label=f"Najlepsza epoka ({best_epoch})")
    ax2.set_title("Dokładność klasyfikacji (%)")
    ax2.set_xlabel("Epoka")
    ax2.set_ylabel("Dokładność [%]")
    ax2.set_ylim(0.0, 103.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def read_dataset_manifest_context(datasets_dir: str) -> Dict[str, Any]:
    """Odczytuje z manifestu generatora informację o aktywnych kafelkach i rozkładzie zbioru."""
    manifest_path = os.path.join(datasets_dir, "manifest_v4.json")
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        g_snap = m.get("config_snapshot", {}).get("generator", {})
        return {
            "manifest_version": m.get("version"),
            "dataset_seed": m.get("seed", m.get("config_snapshot", {}).get("seed")),
            "apply_base_tiles_to_concepts": m.get("apply_base_tiles_to_concepts"),
            "shortcut_force_all": m.get("shortcut_force_all"),
            "spatial": g_snap.get("spatial"),
            "base_tiles": g_snap.get("base_tiles", []),
            "shortcut_artifact": g_snap.get("shortcut_artifact", {}),
            "test_stats": {
                k: v for k, v in m.get("summary_stats", {}).items() if k.startswith("test/")
            },
        }
    except (OSError, json.JSONDecodeError):
        return {}


# =============================================================================
# 3. DWA PROTOKOŁY WYKONANIA: PEŁNY TRENING VS TYLKO EWALUACJA ZAMROŻONEJ SIECI
# =============================================================================

def run_training_pipeline(
    cfg: Dict[str, Any],
    device: torch.device,
    datasets_dir: str,
    models_dir: str,
    logs_dir: str,
    best_model_path: str,
) -> None:
    """Protokół pełnego treningu sieci CustomHistologyCNN od zera z izolacją logów per model."""
    seed = int(cfg["seed"])
    set_seed(seed)

    t_cfg = cfg["training"]
    image_size = int(cfg.get("generator", {}).get("image_size", 128))
    batch_size = int(t_cfg.get("batch_size", 32))
    lr = float(t_cfg.get("learning_rate", 5e-4))
    weight_decay = float(t_cfg.get("weight_decay", 1e-4))
    max_epochs = int(t_cfg.get("max_epochs", 30))
    min_epochs = int(t_cfg.get("min_epochs", 8))
    patience = int(t_cfg.get("patience", 5))
    pos_cls_idx = int(cfg.get("cav", {}).get("target_class_index", 1))
    expected_classes = [c["name"] for c in cfg.get("generator", {}).get("classes", [])]

    loaders, class_names = get_dataloaders(
        datasets_dir, batch_size, seed, image_size=image_size, expected_classes=expected_classes
    )
    model = create_model_from_config(cfg, num_classes=len(class_names)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 1
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    rel_ds = os.path.relpath(datasets_dir, BASE_DIR)
    rel_model = os.path.relpath(best_model_path, BASE_DIR)
    print(
        f"\n=== START TRENINGU V4.3 | Seed: {seed} | Zbiór: {rel_ds} | Model: {rel_model} | "
        f"Urządzenie: {device} | Klasy: {class_names} ==="
    )

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device, optimizer=None)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "train_acc_pct": round(tr_acc, 2),
                "val_loss": round(va_loss, 6),
                "val_acc_pct": round(va_acc, 2),
            }
        )

        marker = ""
        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "image_size": getattr(model, "image_size", (image_size, image_size)),
                    "model_config": cfg.get("model", {}),
                    "flat_dim": getattr(model, "flat_dim", None),
                    "class_names": class_names,
                    "seed": seed,
                    "trained_datasets_dir": rel_ds,
                    "state_dict": best_state_dict,
                    "best_epoch": best_epoch,
                    "best_val_loss": float(best_val_loss),
                    "best_val_acc": float(best_val_acc),
                },
                best_model_path,
            )

            epochs_no_improve = 0
            marker = "  <-- zapisano najlepszy model"
        else:
            epochs_no_improve += 1

        print(
            f"  Epoka {epoch:02d}/{max_epochs:02d} | "
            f"Train: loss={tr_loss:.4f}, acc={tr_acc:6.2f}% | "
            f"Val: loss={va_loss:.4f}, acc={va_acc:6.2f}%{marker}"
        )

        if epoch >= min_epochs and epochs_no_improve >= patience:
            print(
                f"[EARLY STOPPING] Zatrzymano po epoce {epoch} "
                f"(brak poprawy val_loss przez {patience} epok; najlepsza epoka: {best_epoch})."
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Zachowanie nazw *_v4.* dla bazy Etapu 1 oraz osobnych nazw *_<stem>.* dla kolejnych modeli
    model_basename = os.path.basename(best_model_path)
    log_suffix = "v4" if model_basename == BASELINE_MODEL_FILENAME else os.path.splitext(model_basename)[0]

    csv_path = os.path.join(logs_dir, f"training_history_{log_suffix}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc_pct", "val_loss", "val_acc_pct"]
        )
        writer.writeheader()
        writer.writerows(history)

    curves_path = os.path.join(logs_dir, f"learning_curves_{log_suffix}.png")
    plot_learning_curves(history, best_epoch, curves_path)

    test_metrics = evaluate_test_set(
        model, loaders["test"], criterion, device, class_names, positive_class_idx=pos_cls_idx
    )
    print_evaluation_report(test_metrics, f"WYNIKI KOŃCOWE MODELU '{model_basename}' NA ZBIORZE TESTOWYM")

    summary = {
        "mode": "train_and_eval",
        "seed": seed,
        "device": str(device),
        "datasets_dir": rel_ds,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_loss": round(float(best_val_loss), 6),
        "best_val_acc_pct": round(float(best_val_acc), 2),
        "best_model_path": rel_model,
        "learning_curves_path": os.path.relpath(curves_path, BASE_DIR),
        "hyperparameters": {
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "min_epochs": min_epochs,
            "patience": patience,
        },
        "model_config": cfg.get("model", {}),
        "dataset_context": read_dataset_manifest_context(datasets_dir),
        **test_metrics,
    }
    summary_path = os.path.join(logs_dir, f"training_summary_{log_suffix}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[ZAPISANO] Wagi modelu:     {rel_model}")
    print(f"[ZAPISANO] Krzywe uczenia:  {os.path.relpath(curves_path, BASE_DIR)}")
    print(f"[ZAPISANO] Raport JSON:     {os.path.relpath(summary_path, BASE_DIR)}")


def run_eval_only_pipeline(
    cfg: Dict[str, Any],
    device: torch.device,
    datasets_dir: str,
    logs_dir: str,
    checkpoint_path: str,
    eval_tag: Optional[str] = None,
) -> None:
    """
    Protokół ewaluacji zamrożonego modelu na wskazanym zbiorze testowym:
    NIE trenuje sieci, NIE nadpisuje wag .pth ani logów treningowych i weryfikuje zgodność klas.
    """
    seed = int(cfg["seed"])
    set_seed(seed)

    batch_size = int(cfg["training"].get("batch_size", 32))
    pos_cls_idx = int(cfg.get("cav", {}).get("target_class_index", 1))

    state_dict, ckpt_meta = load_checkpoint_metadata(checkpoint_path, device)
    ckpt_classes = ckpt_meta.get("class_names")
    cfg_classes = [c["name"] for c in cfg.get("generator", {}).get("classes", [])]
    expected_classes = ckpt_classes or cfg_classes

    raw_size = ckpt_meta.get("image_size", cfg.get("generator", {}).get("image_size", 128))
    image_size = int(raw_size[0]) if isinstance(raw_size, (list, tuple)) else int(raw_size)

    test_loader, class_names = get_test_only_dataloader(
        datasets_dir, batch_size, image_size=image_size, expected_classes=expected_classes
    )
    model = create_model_from_config(cfg, num_classes=len(class_names), ckpt_meta=ckpt_meta).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    rel_ckpt = os.path.relpath(checkpoint_path, BASE_DIR)
    rel_ds = os.path.relpath(datasets_dir, BASE_DIR)
    print(f"\n=== TRYB EWALUACJI ZAMROŻONEGO MODELU (BEZ TRENINGU) ===")
    print(
        f"  Zamrożone wagi: {rel_ckpt} (seed treningu: {ckpt_meta.get('seed', 'brak')}) | "
        f"Zbiór testowy: {rel_ds} | Urządzenie: {device}"
    )

    test_metrics = evaluate_test_set(
        model, test_loader, criterion, device, class_names, positive_class_idx=pos_cls_idx
    )
    print_evaluation_report(
        test_metrics,
        f"OCENA ZAMROŻONEJ SIECI NA ZBIORZE '{rel_ds}' ({eval_tag or 'eval_only'})",
    )

    os.makedirs(logs_dir, exist_ok=True)
    safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (eval_tag or "")).strip("_")
    out_filename = f"eval_only_{safe_tag}_v4.json" if safe_tag else "eval_only_summary_v4.json"
    out_path = os.path.join(logs_dir, out_filename)

    eval_summary = {
        "mode": "eval_only_frozen_model",
        "eval_tag": safe_tag or "default",
        "evaluated_checkpoint": rel_ckpt,
        "checkpoint_seed": ckpt_meta.get("seed"),
        "checkpoint_trained_on": ckpt_meta.get("trained_datasets_dir"),
        "evaluated_datasets_dir": rel_ds,
        "device": str(device),
        "dataset_context": read_dataset_manifest_context(datasets_dir),
        **test_metrics,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] Oryginalne wagi modelu ({rel_ckpt}) pozostały nienaruszone.")
    print(f"[ZAPISANO] Raport ewaluacji: {os.path.relpath(out_path, BASE_DIR)}")


# =============================================================================
# 4. INTERAKTYWNY WYBÓR TRYBU PRACY ORAZ OBSŁUGA WIERSZA POLECEŃ (CLI)
# =============================================================================

def prompt_execution_mode(
    best_model_path: str, default_datasets_dir: str, models_dir: str
) -> Tuple[str, str, str, Optional[str]]:
    """Wyświetla wybór między bezpieczną ewaluacją istniejącego modelu a nowym treningiem."""
    rel_model = os.path.relpath(best_model_path, BASE_DIR)
    rel_ds = os.path.relpath(default_datasets_dir, BASE_DIR)
    print("\n==============================================================================")
    print(f" WYBÓR TRYBU PRACY (wykryto wytrenowany model: {rel_model})")
    print("==============================================================================")
    print("  [1] Tylko ewaluacja zamrożonego modelu na wybranym zbiorze testowym (BEZ treningu i nadpisywania wag)")
    print("  [2] Nowy trening sieci CNN od zera (do nowego zadania lub badania skrótów decyzyjnych)")

    choice = ""
    while choice not in ("1", "2"):
        choice = input("  Wybierz tryb (1 / 2) [domyślnie: 1 — bezpieczna ewaluacja]: ").strip() or "1"

    raw_ds = input(f"  Katalog zbioru danych [domyślnie: {rel_ds}]: ").strip()
    chosen_ds = resolve_dir(raw_ds) if raw_ds else default_datasets_dir

    if choice == "1":
        raw_tag = input(
            "  Opcjonalna etykieta eksperymentu do nazwy pliku JSON (np. noise_std12 lub ENTER = domyślna): "
        ).strip()
        return "eval", chosen_ds, best_model_path, (raw_tag if raw_tag else None)

    cur_name = os.path.basename(best_model_path)
    suggested_name = (
        cur_name if chosen_ds == default_datasets_dir else f"custom_cnn_v4_{os.path.basename(chosen_ds)}.pth"
    )
    raw_mname = input(f"  Nazwa pliku wag dla nowego modelu [domyślnie: {suggested_name}]: ").strip()
    target_model_path = os.path.join(models_dir, normalize_model_filename(raw_mname or suggested_name))

    if os.path.exists(target_model_path):
        backup_ans = input(
            f"  Plik '{os.path.basename(target_model_path)}' już istnieje. Utworzyć kopię zapasową? (t/n) [domyślnie: t]: "
        ).strip().lower()
        if not backup_ans or backup_ans.startswith("t"):
            root, ext = os.path.splitext(target_model_path)
            backup_path = f"{root}_backup{ext}"
            shutil.copy2(target_model_path, backup_path)
            print(f"  [KOPIA ZAPASOWA] Zapisano poprzedni model jako: {os.path.relpath(backup_path, BASE_DIR)}")

    return "train", chosen_ds, target_model_path, None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Trening lub ewaluacja zamrożonej sieci CustomHistologyCNN (V4.3)."
    )
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Ścieżka do pliku JSON.")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Nadpisz ziarno losowości z konfiguracji (powtórzenia 3–5 seedów).",
    )
    p.add_argument(
        "--datasets-dir",
        type=str,
        default=None,
        help="Nadpisz katalog ze zbiorem danych (np. datasets_v4_noise12) bez edycji konfiguracji.",
    )
    p.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Nazwa pliku wag dla treningu/ewaluacji, np. custom_cnn_v4_shortcut.pth (izoluje też nazwy logów).",
    )
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--auto",
        "--train",
        dest="force_train",
        action="store_true",
        help="Wymuś pełny trening sieci od zera bez pytań w konsoli.",
    )
    mode_group.add_argument(
        "--eval-only",
        dest="eval_only",
        action="store_true",
        help="Wymuś wyłącznie ewaluację zamrożonego modelu na zbiorze testowym (bez treningu).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Pełna lub względna ścieżka do pliku wag .pth (w trybie --eval-only nadpisuje --model-name).",
    )
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Etykieta scenariusza dopisywana do nazwy raportu w trybie --eval-only.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Brak pliku konfiguracji: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    datasets_dir, models_dir, logs_dir, default_model_path = resolve_paths(
        cfg,
        datasets_dir_override=args.datasets_dir,
        model_name_override=args.model_name,
    )
    target_ckpt = resolve_dir(args.checkpoint) if args.checkpoint else default_model_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.eval_only:
        mode, eval_tag, train_model_path = "eval", args.tag, default_model_path
    elif args.force_train:
        mode, eval_tag, train_model_path = "train", None, default_model_path
    else:
        if os.path.exists(target_ckpt):
            mode, datasets_dir, chosen_model_path, eval_tag = prompt_execution_mode(
                target_ckpt, datasets_dir, models_dir
            )
            train_model_path = chosen_model_path
            target_ckpt = chosen_model_path
        else:
            print(
                f"[INFO] Brak wytrenowanego modelu ({os.path.relpath(target_ckpt, BASE_DIR)}) "
                "— uruchamianie pełnego treningu od zera."
            )
            mode, eval_tag, train_model_path = "train", None, default_model_path

    if mode == "eval":
        run_eval_only_pipeline(
            cfg=cfg,
            device=device,
            datasets_dir=datasets_dir,
            logs_dir=logs_dir,
            checkpoint_path=target_ckpt,
            eval_tag=eval_tag,
        )
    else:
        run_training_pipeline(
            cfg=cfg,
            device=device,
            datasets_dir=datasets_dir,
            models_dir=models_dir,
            logs_dir=logs_dir,
            best_model_path=train_model_path,
        )


if __name__ == "__main__":
    main()
