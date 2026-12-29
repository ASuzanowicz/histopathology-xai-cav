"""
train_v4.py
Jednorazowy trening i weryfikacja sieci CustomHistologyCNN sterowany plikiem config_v4.json.
Uruchomienie (PyCharm Run / CLI):  python train_v4.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_v4 import CustomHistologyCNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config_v4.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_dataloaders(
    datasets_dir: str, image_size: int, batch_size: int, seed: int
) -> Tuple[Dict[str, DataLoader], List[str]]:
    tf = get_transform(image_size)
    cls_root = os.path.join(datasets_dir, "classification")
    image_datasets = {
        split: datasets.ImageFolder(os.path.join(cls_root, split), transform=tf)
        for split in ("train", "val", "test")
    }

    shuffle_gen = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(image_datasets["train"], batch_size=batch_size, shuffle=True, generator=shuffle_gen, pin_memory=pin),
        "val": DataLoader(image_datasets["val"], batch_size=batch_size, shuffle=False, pin_memory=pin),
        "test": DataLoader(image_datasets["test"], batch_size=batch_size, shuffle=False, pin_memory=pin),
    }
    return loaders, image_datasets["train"].classes


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    is_train: bool,
) -> Tuple[float, float]:
    model.train(mode=is_train)
    running_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            n = inputs.size(0)
            running_loss += loss.item() * n
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += n

    return running_loss / max(1, total), (correct / max(1, total)) * 100.0


@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_labels, all_preds = [], []
    running_loss, total = 0.0, 0

    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        loss = criterion(logits, labels)

        running_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    cm = confusion_matrix(all_labels, all_preds)
    acc = float((np.array(all_labels) == np.array(all_preds)).mean() * 100.0)
    report = classification_report(
        all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "test_loss": running_loss / max(1, total),
        "test_acc": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_learning_curves(history: list, best_epoch: int, out_path: str) -> None:
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Trening (train)", marker="o", markersize=4)
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Walidacja (val)", marker="s", markersize=4)
    axes[0].axvline(best_epoch, color="red", linestyle="--", label=f"Optymalny zapis (epoka {best_epoch})")
    axes[0].set_title("Krzywa funkcji straty (Cross-Entropy)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Strata")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [r["train_acc"] for r in history], label="Trening (train)", marker="o", markersize=4)
    axes[1].plot(epochs, [r["val_acc"] for r in history], label="Walidacja (val)", marker="s", markersize=4)
    axes[1].axvline(best_epoch, color="red", linestyle="--", label=f"Optymalny zapis (epoka {best_epoch})")
    axes[1].set_title("Krzywa dokładności klasyfikacji")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Dokładność [%]")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening sieci CustomHistologyCNN V4.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg["seed"])
    datasets_dir = os.path.join(BASE_DIR, cfg["paths"]["datasets_dir"])
    models_dir = os.path.join(BASE_DIR, cfg["paths"]["models_dir"])
    logs_dir = os.path.join(BASE_DIR, cfg["paths"]["logs_dir"])

    manifest_path = os.path.join(datasets_dir, "manifest_v4.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Brak wygenerowanego zbioru '{manifest_path}'. Uruchom najpierw: python generator_v4.py"
        )

    image_size = int(cfg["generator"]["image_size"])
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    set_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    loaders, class_names = get_dataloaders(datasets_dir, image_size, int(t_cfg["batch_size"]), seed)
    model = CustomHistologyCNN(
        image_size=(image_size, image_size),
        conv_channels=m_cfg["conv_channels"],
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_classes=len(class_names),
        dropout_p=float(m_cfg["dropout_p"]),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"=== START TRENINGU V4 | Urządzenie: {device} | Parametry: {total_params:,} ===")
    print(f"Kanały Conv: {m_cfg['conv_channels']} | Wymiar po Flatten: {model.flat_dim} | Klasy: {class_names}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )

    max_epochs = int(t_cfg["max_epochs"])
    min_epochs = int(t_cfg["min_epochs"])
    patience = int(t_cfg["patience"])

    best_val_loss = float("inf")
    best_epoch = 1
    no_improve = 0
    best_weights = copy.deepcopy(model.state_dict())
    history = []
    best_model_path = os.path.join(models_dir, "custom_cnn_v4_best.pth")

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, is_train=True)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, optimizer, device, is_train=False)

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
        })

        marker = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            no_improve = 0
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "image_size": image_size,
                    "model_config": m_cfg,
                    "flat_dim": model.flat_dim,
                    "class_names": class_names,
                    "state_dict": best_weights,
                },
                best_model_path,
            )
            marker = "  <-- ZAPISANO OPTYMALNY MODEL"
        else:
            no_improve += 1

        print(
            f"Epoka {epoch:2d}/{max_epochs} | train loss: {tr_loss:.6f}, acc: {tr_acc:6.2f}% | "
            f"val loss: {va_loss:.6f}, acc: {va_acc:6.2f}%{marker}"
        )

        if no_improve >= patience and epoch >= min_epochs and epoch < max_epochs:
            print(f"\n[Early Stopping] Brak poprawy val_loss przez {patience} epok (epoka {epoch}).")
            break

    model.load_state_dict(best_weights)
    test_metrics = evaluate_test_set(model, loaders["test"], criterion, class_names, device)

    print("\n=== PODSUMOWANIE TRENINGU V4 ===")
    print(f"Optymalna epoka: {best_epoch} (val_loss = {best_val_loss:.6f})")
    print(f"Wynik TESTOWY:   loss = {test_metrics['test_loss']:.6f}, acc = {test_metrics['test_acc']:.2f}%")
    print("Macierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    print(np.array(test_metrics["confusion_matrix"]))

    csv_path = os.path.join(logs_dir, "training_history_v4.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    curves_path = os.path.join(logs_dir, "learning_curves_v4.png")
    plot_learning_curves(history, best_epoch, curves_path)

    summary_path = os.path.join(logs_dir, "training_summary_v4.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_name": cfg.get("experiment_name", "V4"),
                "model_config": m_cfg,
                "flat_dim": model.flat_dim,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "model_path": best_model_path,
                **test_metrics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[ZAPISANO] Model: {best_model_path} | Wykres: {curves_path}")


if __name__ == "__main__":
    main()