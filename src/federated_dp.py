"""Federación + Privacidad Diferencial (DP-SGD con Opacus).

Extiende federated_manual.py agregando privacidad diferencial en cada cliente:
- Cada cliente usa DP-SGD (Differentially Private SGD) durante el entrenamiento local
- Se añade ruido gaussiano calibrado a los gradientes
- Se mide el presupuesto de privacidad ε acumulado

Compara utilidad-privacidad con varios valores objetivo de ε ∈ [1.0, 5.0]
según lo declarado en la propuesta metodológica.

Uso:
    python src/federated_dp.py

Salidas:
    reports/federated_dp_metrics.json
    reports/privacy_utility_tradeoff.png
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
)

from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager

from preprocessing import preprocess, split_by_hospital, train_test_split_by_patient
from model import DiabetesReadmissionModel

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Configuración base — reducida para ejecución en CPU
N_ROUNDS = 4
LOCAL_EPOCHS = 1
N_HOSPITALS_SIM = 5
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

# Configuración de privacidad diferencial
# ε ∈ [1.0, 5.0] según propuesta
DELTA = 1e-5              # Presupuesto de fuga
MAX_GRAD_NORM = 1.0       # Cota de gradiente (para clipping)

torch.manual_seed(42)
np.random.seed(42)


def fed_avg(state_dicts, weights):
    """FedAvg — quita prefijos '_module.' que agrega Opacus."""
    total = sum(weights)
    avg_state = {}

    # Normalizar keys: quitar prefijos '_module.' si Opacus los agregó
    def clean_key(k):
        if k.startswith("_module."):
            return k[len("_module."):]
        return k

    ref_keys = [clean_key(k) for k in state_dicts[0].keys()]
    for i, key_clean in enumerate(ref_keys):
        original_key = list(state_dicts[0].keys())[i]
        stacked = torch.stack([
            sd[list(sd.keys())[i]].float() * (w / total)
            for sd, w in zip(state_dicts, weights)
        ])
        avg_state[key_clean] = stacked.sum(dim=0)
    return avg_state


def train_local_with_dp(model, loader, epochs, learning_rate, class_weights,
                         target_epsilon, target_delta, max_grad_norm, n_samples):
    """Entrena localmente con DP-SGD via Opacus.

    Opacus modifica el optimizador para:
    1. Recortar el gradiente por muestra a max_grad_norm
    2. Agregar ruido gaussiano calibrado
    3. Trackear el presupuesto ε acumulado
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    privacy_engine = PrivacyEngine()
    model, optimizer, loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        epochs=epochs,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        max_grad_norm=max_grad_norm,
    )

    for _ in range(epochs):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

    epsilon_spent = privacy_engine.get_epsilon(delta=target_delta)
    return model.state_dict(), epsilon_spent


def evaluate_model(model, loader):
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


def run_federated_dp_experiment(target_epsilon, client_loaders, client_class_weights,
                                  global_test_loader, n_features):
    """Ejecuta federación con DP para un valor específico de ε objetivo."""
    print(f"\n{'=' * 70}")
    print(f"EXPERIMENTO: ε objetivo = {target_epsilon}")
    print(f"{'=' * 70}")

    global_model = DiabetesReadmissionModel(n_features=n_features).to(DEVICE)
    eval_history = []
    epsilons_per_round = []

    for round_num in range(1, N_ROUNDS + 1):
        client_state_dicts = []
        client_weights = []
        round_epsilons = []

        for h_id, (loader, n_samples) in client_loaders.items():
            local_model = copy.deepcopy(global_model)
            try:
                local_state, eps_spent = train_local_with_dp(
                    local_model, loader, LOCAL_EPOCHS, LEARNING_RATE,
                    client_class_weights[h_id],
                    target_epsilon=target_epsilon,
                    target_delta=DELTA,
                    max_grad_norm=MAX_GRAD_NORM,
                    n_samples=n_samples,
                )
                round_epsilons.append(eps_spent)
                client_state_dicts.append(local_state)
                client_weights.append(n_samples)
            except Exception as e:
                print(f"    Error en hospital {h_id}: {e}")
                continue

        if not client_state_dicts:
            print(f"  Ronda {round_num}: ningún cliente entrenó")
            break

        aggregated_state = fed_avg(client_state_dicts, client_weights)
        global_model.load_state_dict(aggregated_state)

        metrics = evaluate_model(global_model, global_test_loader)
        avg_epsilon = np.mean(round_epsilons)
        epsilons_per_round.append(avg_epsilon)
        eval_history.append({"round": round_num, **metrics, "avg_epsilon_per_client": avg_epsilon})
        print(f"  Ronda {round_num:2d}/{N_ROUNDS} | AUROC={metrics['auroc']:.4f} | "
              f"F1={metrics['f1_score']:.4f} | ε≈{avg_epsilon:.3f}")

    return {
        "target_epsilon": target_epsilon,
        "eval_history": eval_history,
        "final_metrics": eval_history[-1] if eval_history else {},
        "epsilons_per_round": epsilons_per_round,
    }


def main():
    print("=" * 70)
    print("FEDERADO + PRIVACIDAD DIFERENCIAL — DP-SGD con Opacus")
    print("=" * 70)

    # Preparar datos
    df = pd.read_csv(DATA_PATH)
    data = preprocess(df)
    global_train, global_test = train_test_split_by_patient(data, test_size=0.2, seed=42)
    partitions = split_by_hospital(global_train, min_samples=500)
    sorted_hospitals = sorted(partitions.items(), key=lambda x: len(x[1].y), reverse=True)
    selected = dict(sorted_hospitals[:N_HOSPITALS_SIM])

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

    global_test_loader = DataLoader(
        TensorDataset(torch.tensor(global_test.X), torch.tensor(global_test.y)),
        batch_size=512, shuffle=False,
    )

    # Correr experimentos con extremos del rango ε ∈ [1.0, 5.0] según propuesta
    target_epsilons = [1.0, 5.0]
    all_results = []

    for target_eps in target_epsilons:
        result = run_federated_dp_experiment(
            target_eps, client_loaders, client_class_weights,
            global_test_loader, data.n_features,
        )
        all_results.append(result)

    # Resumen comparativo
    print("\n" + "=" * 70)
    print("RESUMEN — Trade-off Privacidad-Utilidad")
    print("=" * 70)
    # Cargar métricas de referencia
    baseline = json.loads((REPORTS_DIR / "baseline_metrics.json").read_text())["final_metrics"]
    federated = json.loads((REPORTS_DIR / "federated_metrics.json").read_text())["final_metrics"]

    print(f"\n  {'Configuración':<30} {'AUROC':>8} {'AUPRC':>8} {'F1':>8} {'ε real':>10}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    print(f"  {'Baseline centralizado':<30} "
          f"{baseline['auroc']:>8.4f} {baseline['auprc']:>8.4f} {baseline['f1_score']:>8.4f} {'∞':>10}")
    print(f"  {'Federado sin DP':<30} "
          f"{federated['auroc']:>8.4f} {federated['auprc']:>8.4f} {federated['f1_score']:>8.4f} {'∞':>10}")
    for r in all_results:
        if r["final_metrics"]:
            m = r["final_metrics"]
            eps_real = m.get("avg_epsilon_per_client", 0)
            print(f"  {'Federado + DP (ε obj=' + str(r['target_epsilon']) + ')':<30} "
                  f"{m['auroc']:>8.4f} {m['auprc']:>8.4f} {m['f1_score']:>8.4f} {eps_real:>10.3f}")

    # Guardar
    output = REPORTS_DIR / "federated_dp_metrics.json"
    output.write_text(json.dumps({
        "experiment": "federated_dp_sgd",
        "config": {
            "n_rounds": N_ROUNDS, "n_hospitals": N_HOSPITALS_SIM,
            "local_epochs": LOCAL_EPOCHS, "delta": DELTA,
            "max_grad_norm": MAX_GRAD_NORM,
        },
        "target_epsilons": target_epsilons,
        "results": all_results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {output}")


if __name__ == "__main__":
    main()
