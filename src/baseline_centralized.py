"""Baseline centralizado — entrenamiento sin federación ni privacidad.

Sirve como línea base de comparación. El objetivo es cuantificar cuánta
utilidad predictiva se pierde al añadir federación (Día 2) y privacidad
diferencial (Día 3).

Uso:
    python src/baseline_centralized.py

Salidas:
    reports/baseline_metrics.json    — métricas AUROC, AUPRC, F1, accuracy
    reports/baseline_model.pt        — modelo entrenado
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix,
    classification_report,
)

from preprocessing import preprocess, train_test_split_by_patient
from model import DiabetesReadmissionModel, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Hiperparámetros
BATCH_SIZE = 512
EPOCHS = 10
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    all_probs, all_preds, all_true = [], [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            logits = model(X_batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_true.extend(y_batch.numpy())

    return {
        "accuracy": float(accuracy_score(all_true, all_preds)),
        "f1_score": float(f1_score(all_true, all_preds)),
        "auroc": float(roc_auc_score(all_true, all_probs)),
        "auprc": float(average_precision_score(all_true, all_probs)),
        "confusion_matrix": confusion_matrix(all_true, all_preds).tolist(),
        "n_samples": len(all_true),
    }


def main():
    print("=" * 70)
    print("BASELINE CENTRALIZADO — Sin federación, sin privacidad diferencial")
    print("=" * 70)

    print(f"\n[1/4] Cargando dataset desde {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  Registros: {len(df):,}")

    print("\n[2/4] Preprocesando features")
    data = preprocess(df)
    train_data, test_data = train_test_split_by_patient(data, test_size=0.2, seed=42)
    print(f"  Train: {len(train_data.y):,} | Test: {len(test_data.y):,}")
    print(f"  Features: {data.n_features}")
    print(f"  Prevalencia readmisión <30d: {data.y.mean()*100:.2f}%")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(train_data.X), torch.tensor(train_data.y)),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_data.X), torch.tensor(test_data.y)),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    print("\n[3/4] Inicializando modelo")
    model = DiabetesReadmissionModel(n_features=data.n_features).to(DEVICE)
    print(f"  Parámetros entrenables: {count_parameters(model):,}")

    # Class imbalance handling — pos_weight
    n_pos = train_data.y.sum()
    n_neg = len(train_data.y) - n_pos
    class_weights = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\n[4/4] Entrenamiento durante {EPOCHS} épocas")
    epoch_metrics = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        test_metrics = evaluate(model, test_loader)
        print(f"  Época {epoch:2d}/{EPOCHS} | loss={train_loss:.4f} | "
              f"AUROC={test_metrics['auroc']:.4f} | AUPRC={test_metrics['auprc']:.4f} | "
              f"F1={test_metrics['f1_score']:.4f}")
        epoch_metrics.append({"epoch": epoch, "train_loss": train_loss, **test_metrics})

    # Final evaluation
    final_metrics = evaluate(model, test_loader)
    print("\n" + "=" * 70)
    print("MÉTRICAS FINALES BASELINE CENTRALIZADO")
    print("=" * 70)
    print(f"  AUROC:    {final_metrics['auroc']:.4f}")
    print(f"  AUPRC:    {final_metrics['auprc']:.4f}")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  F1-score: {final_metrics['f1_score']:.4f}")
    print(f"  Test samples: {final_metrics['n_samples']:,}")
    print(f"  Confusion matrix: {final_metrics['confusion_matrix']}")

    # Save
    results = {
        "experiment": "baseline_centralized",
        "config": {
            "batch_size": BATCH_SIZE, "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE, "n_features": data.n_features,
        },
        "n_train": len(train_data.y),
        "n_test": len(test_data.y),
        "epoch_metrics": epoch_metrics,
        "final_metrics": final_metrics,
    }
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMétricas guardadas en: {metrics_path}")

    model_path = REPORTS_DIR / "baseline_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "n_features": data.n_features,
        "feature_names": data.feature_names,
    }, model_path)
    print(f"Modelo guardado en: {model_path}")


if __name__ == "__main__":
    main()
