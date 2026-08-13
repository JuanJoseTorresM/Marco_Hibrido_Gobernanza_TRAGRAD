"""Simulación de aprendizaje federado con Flower.

Simula un escenario multi-hospitalario:
- N hospitales (nodos) con sus datos locales privados
- 1 servidor central que agrega pesos con FedAvg
- Entrenamiento por rondas: cada ronda cada cliente entrena localmente
  y envía sus pesos al servidor

Comparación clave con baseline centralizado:
- Baseline centralizado: 1 modelo con acceso a todos los datos → AUROC ~0.67
- Federado: N modelos locales agregados sin compartir datos → AUROC objetivo cercano

Uso:
    python src/federated_train.py

Salidas:
    reports/federated_metrics.json
    reports/federated_model.pt
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix,
)

import flwr as fl
from flwr.common import NDArrays, Scalar, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

from preprocessing import preprocess, split_by_hospital, train_test_split_by_patient
from model import DiabetesReadmissionModel
from client import HospitalClient, set_parameters

# Rutas relativas al repositorio
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Configuración federación
N_ROUNDS = 8              # Rondas de federación
LOCAL_EPOCHS = 2          # Épocas por cliente por ronda
N_HOSPITALS_SIM = 10      # Nodos simulados (top-10 hospitales por volumen)
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


def prepare_clients_data(min_samples: int = 500):
    """Prepara datos federados: split global train/test, luego partición por hospital
    para clientes; el test global se usa para evaluación consolidada."""
    df = pd.read_csv(DATA_PATH)
    data = preprocess(df)

    # Split global patient-level en train/test (test se usa para evaluación consolidada)
    global_train, global_test = train_test_split_by_patient(data, test_size=0.2, seed=42)

    # Partición por hospital SOLO sobre el train global
    partitions = split_by_hospital(global_train, min_samples=min_samples)

    # Ordenar por tamaño desc y tomar top N
    sorted_hospitals = sorted(partitions.items(), key=lambda x: len(x[1].y), reverse=True)
    selected = dict(sorted_hospitals[:N_HOSPITALS_SIM])

    # Dividir cada partición en train/test locales para eval de cliente
    client_data = {}
    for h_id, part in selected.items():
        client_train, client_test = train_test_split_by_patient(part, test_size=0.2, seed=42)
        client_data[h_id] = (client_train, client_test)

    return client_data, global_test, data.n_features


def client_fn(cid: str) -> fl.client.Client:
    """Factory Flower para crear un cliente por CID (índice numérico)."""
    global _CLIENT_DATA, _N_FEATURES
    hospital_ids = list(_CLIENT_DATA.keys())
    h_id = hospital_ids[int(cid)]
    train_data, test_data = _CLIENT_DATA[h_id]
    return HospitalClient(
        hospital_id=h_id,
        train_data=train_data,
        test_data=test_data,
        n_features=_N_FEATURES,
        local_epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
    ).to_client()


def weighted_average(metrics: List[Tuple[int, Dict[str, Scalar]]]) -> Dict[str, Scalar]:
    """Promedio ponderado de métricas por número de muestras."""
    if not metrics:
        return {}
    total = sum(n for n, _ in metrics)
    aurocs = sum(n * m["auroc"] for n, m in metrics) / total
    f1s = sum(n * m["f1"] for n, m in metrics) / total
    return {"auroc": aurocs, "f1": f1s}


def evaluate_on_global_test(server_round: int, parameters: NDArrays,
                             config: Dict[str, Scalar]):
    """Evalúa el modelo global agregado sobre el conjunto de test global."""
    global _GLOBAL_TEST_LOADER, _N_FEATURES
    model = DiabetesReadmissionModel(n_features=_N_FEATURES).to(DEVICE)
    set_parameters(model, parameters)
    model.eval()

    all_probs, all_preds, all_true = [], [], []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in _GLOBAL_TEST_LOADER:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(X_batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_true.extend(y_batch.cpu().numpy())

    metrics = {
        "auroc": float(roc_auc_score(all_true, all_probs)),
        "auprc": float(average_precision_score(all_true, all_probs)),
        "f1": float(f1_score(all_true, all_preds, zero_division=0)),
        "accuracy": float(accuracy_score(all_true, all_preds)),
    }
    _EVAL_HISTORY.append({"round": server_round, **metrics})
    return total_loss / len(_GLOBAL_TEST_LOADER.dataset), metrics


def main():
    print("=" * 70)
    print("APRENDIZAJE FEDERADO — Flower + FedAvg")
    print("=" * 70)
    print(f"Nodos simulados (hospitales): {N_HOSPITALS_SIM}")
    print(f"Rondas de federación: {N_ROUNDS}")
    print(f"Épocas locales por ronda: {LOCAL_EPOCHS}")

    global _CLIENT_DATA, _N_FEATURES, _GLOBAL_TEST_LOADER, _EVAL_HISTORY
    _CLIENT_DATA, global_test, _N_FEATURES = prepare_clients_data()
    print(f"\nHospitales seleccionados y sus tamaños:")
    for h_id, (tr, te) in _CLIENT_DATA.items():
        prev = tr.y.mean() * 100
        print(f"  Hospital {h_id:3d}: train={len(tr.y):5d}, test={len(te.y):4d}, prev.<30d={prev:.1f}%")

    _GLOBAL_TEST_LOADER = DataLoader(
        TensorDataset(torch.tensor(global_test.X), torch.tensor(global_test.y)),
        batch_size=512, shuffle=False,
    )
    _EVAL_HISTORY = []
    print(f"\nTest set global: {len(global_test.y):,} muestras")

    # Inicializar modelo global
    initial_model = DiabetesReadmissionModel(n_features=_N_FEATURES)
    from client import get_parameters
    initial_parameters = ndarrays_to_parameters(get_parameters(initial_model))

    # Estrategia FedAvg
    strategy = FedAvg(
        fraction_fit=1.0,           # Todos los clientes participan cada ronda
        fraction_evaluate=1.0,
        min_fit_clients=N_HOSPITALS_SIM,
        min_evaluate_clients=N_HOSPITALS_SIM,
        min_available_clients=N_HOSPITALS_SIM,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters,
        evaluate_fn=evaluate_on_global_test,
    )

    print("\nIniciando simulación federada...")
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=N_HOSPITALS_SIM,
        config=fl.server.ServerConfig(num_rounds=N_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
    )

    # Resumen final
    print("\n" + "=" * 70)
    print("MÉTRICAS FINALES FEDERADO (evaluación sobre test global)")
    print("=" * 70)
    if _EVAL_HISTORY:
        for h in _EVAL_HISTORY:
            print(f"  Ronda {h['round']:2d} | AUROC={h['auroc']:.4f} | "
                  f"AUPRC={h['auprc']:.4f} | F1={h['f1']:.4f}")
        final = _EVAL_HISTORY[-1]
        print(f"\n  AUROC final: {final['auroc']:.4f}")
        print(f"  AUPRC final: {final['auprc']:.4f}")
        print(f"  F1 final:    {final['f1']:.4f}")
        print(f"  Accuracy:    {final['accuracy']:.4f}")

    # Guardar
    results = {
        "experiment": "federated_learning_fedavg",
        "config": {
            "n_rounds": N_ROUNDS,
            "n_hospitals": N_HOSPITALS_SIM,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "n_features": _N_FEATURES,
        },
        "hospitals": [
            {"hospital_id": h_id, "n_train": len(tr.y), "n_test": len(te.y)}
            for h_id, (tr, te) in _CLIENT_DATA.items()
        ],
        "eval_history": _EVAL_HISTORY,
        "final_metrics": _EVAL_HISTORY[-1] if _EVAL_HISTORY else {},
    }
    output = REPORTS_DIR / "federated_metrics.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMétricas guardadas: {output}")


if __name__ == "__main__":
    main()
