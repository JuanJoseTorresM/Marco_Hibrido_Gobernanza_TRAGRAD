"""Simulación manual de aprendizaje federado con FedAvg.

En vez de usar fl.simulation.start_simulation (que requiere Ray),
implementamos el bucle federado explícitamente. Esto:
1. Es más ligero (no requiere infraestructura Ray)
2. Es más didáctico para el informe (bucle explícito y auditable)
3. Facilita la integración posterior de Opacus DP-SGD
4. Es exactamente equivalente a FedAvg del framework Flower

Uso:
    python src/federated_manual.py

Salidas:
    reports/federated_metrics.json
    reports/federated_model.pt
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
)

from preprocessing import preprocess, split_by_hospital, train_test_split_by_patient
from model import DiabetesReadmissionModel

# Rutas relativas al repositorio
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Configuración
N_ROUNDS = 8
LOCAL_EPOCHS = 2
N_HOSPITALS_SIM = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


def fed_avg(state_dicts: List[Dict[str, torch.Tensor]],
            weights: List[int]) -> Dict[str, torch.Tensor]:
    """Federated Averaging: promedio ponderado de state_dicts por tamaño de muestra."""
    total = sum(weights)
    avg_state = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() * (w / total)
                                for sd, w in zip(state_dicts, weights)])
        avg_state[key] = stacked.sum(dim=0)
    return avg_state


def train_local_client(model, loader, epochs, learning_rate, class_weights):
    """Entrena el modelo local del cliente."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    model.train()
    for _ in range(epochs):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
    return model.state_dict()


def evaluate_model(model, loader):
    """Evalúa el modelo global sobre un test set."""
    model.eval()
    all_probs, all_preds, all_true = [], [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(X_batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_true.extend(y_batch.cpu().numpy())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy_score(all_true, all_preds)),
        "f1_score": float(f1_score(all_true, all_preds, zero_division=0)),
        "auroc": float(roc_auc_score(all_true, all_probs)),
        "auprc": float(average_precision_score(all_true, all_probs)),
    }


def main():
    print("=" * 70)
    print("APRENDIZAJE FEDERADO MANUAL — FedAvg sobre 10 hospitales")
    print("=" * 70)

    # --- 1. Cargar y particionar datos ---
    df = pd.read_csv(DATA_PATH)
    data = preprocess(df)
    global_train, global_test = train_test_split_by_patient(data, test_size=0.2, seed=42)

    partitions = split_by_hospital(global_train, min_samples=500)
    sorted_hospitals = sorted(partitions.items(), key=lambda x: len(x[1].y), reverse=True)
    selected = dict(sorted_hospitals[:N_HOSPITALS_SIM])

    print(f"\nHospitales simulados: {N_HOSPITALS_SIM}")
    client_loaders = {}
    client_class_weights = {}
    for h_id, part in selected.items():
        loader = DataLoader(
            TensorDataset(torch.tensor(part.X), torch.tensor(part.y)),
            batch_size=BATCH_SIZE, shuffle=True,
        )
        client_loaders[h_id] = (loader, len(part.y))

        n_pos = part.y.sum()
        n_neg = len(part.y) - n_pos
        if n_pos > 0:
            client_class_weights[h_id] = torch.tensor(
                [1.0, n_neg / n_pos], dtype=torch.float32
            ).to(DEVICE)
        else:
            client_class_weights[h_id] = torch.tensor([1.0, 1.0], dtype=torch.float32).to(DEVICE)

        prev = part.y.mean() * 100
        print(f"  Hospital {h_id:3d}: n={len(part.y):5d}, prev.<30d={prev:.1f}%")

    global_test_loader = DataLoader(
        TensorDataset(torch.tensor(global_test.X), torch.tensor(global_test.y)),
        batch_size=512, shuffle=False,
    )
    print(f"\nTest global: {len(global_test.y):,} muestras")

    # --- 2. Inicializar modelo global ---
    global_model = DiabetesReadmissionModel(n_features=data.n_features).to(DEVICE)
    print(f"\nParámetros del modelo: {sum(p.numel() for p in global_model.parameters()):,}")

    # --- 3. Bucle federado ---
    print(f"\nEntrenamiento federado — {N_ROUNDS} rondas, {LOCAL_EPOCHS} épocas locales/ronda")
    eval_history = []

    for round_num in range(1, N_ROUNDS + 1):
        # Cada cliente recibe copia del modelo global y entrena localmente
        client_state_dicts = []
        client_weights = []

        for h_id, (loader, n_samples) in client_loaders.items():
            local_model = copy.deepcopy(global_model)
            local_state = train_local_client(
                local_model, loader, LOCAL_EPOCHS, LEARNING_RATE,
                client_class_weights[h_id],
            )
            client_state_dicts.append(local_state)
            client_weights.append(n_samples)

        # Servidor agrega con FedAvg
        aggregated_state = fed_avg(client_state_dicts, client_weights)
        global_model.load_state_dict(aggregated_state)

        # Evaluar modelo global agregado sobre test global
        metrics = evaluate_model(global_model, global_test_loader)
        eval_history.append({"round": round_num, **metrics})
        print(f"  Ronda {round_num:2d}/{N_ROUNDS} | loss={metrics['loss']:.4f} | "
              f"AUROC={metrics['auroc']:.4f} | AUPRC={metrics['auprc']:.4f} | "
              f"F1={metrics['f1_score']:.4f}")

    # --- 4. Reporte final ---
    print("\n" + "=" * 70)
    print("MÉTRICAS FINALES FEDERADO (test global)")
    print("=" * 70)
    final = eval_history[-1]
    print(f"  AUROC:    {final['auroc']:.4f}")
    print(f"  AUPRC:    {final['auprc']:.4f}")
    print(f"  F1-score: {final['f1_score']:.4f}")
    print(f"  Accuracy: {final['accuracy']:.4f}")

    # Comparar con baseline
    baseline_path = REPORTS_DIR / "baseline_metrics.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())["final_metrics"]
        print(f"\n  Comparación con baseline centralizado:")
        print(f"  {'':10s}   {'Centralizado':>12s}  {'Federado':>12s}  {'Δ':>8s}")
        for m in ["auroc", "auprc", "f1_score", "accuracy"]:
            b, f = baseline[m], final[m]
            print(f"  {m:10s}   {b:>12.4f}  {f:>12.4f}  {f-b:>+8.4f}")

    # Guardar
    results = {
        "experiment": "federated_learning_fedavg_manual",
        "config": {
            "n_rounds": N_ROUNDS, "n_hospitals": N_HOSPITALS_SIM,
            "local_epochs": LOCAL_EPOCHS, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "n_features": data.n_features,
        },
        "hospitals": [
            {"hospital_id": h_id, "n_samples": n_samples}
            for h_id, (_, n_samples) in client_loaders.items()
        ],
        "eval_history": eval_history,
        "final_metrics": final,
    }
    output = REPORTS_DIR / "federated_metrics.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {output}")

    model_path = REPORTS_DIR / "federated_model.pt"
    torch.save({
        "model_state_dict": global_model.state_dict(),
        "n_features": data.n_features,
        "feature_names": data.feature_names,
    }, model_path)
    print(f"Modelo: {model_path}")


if __name__ == "__main__":
    main()
