"""Cliente Flower para aprendizaje federado.

Cada instancia representa un hospital. El cliente:
1. Recibe el modelo global del servidor
2. Entrena localmente con sus datos (sin compartirlos)
3. Devuelve pesos actualizados al servidor

Compatible con Opacus para agregar DP-SGD en Día 3.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score

import flwr as fl
from flwr.common import NDArrays, Scalar

from model import DiabetesReadmissionModel

DEVICE = torch.device("cpu")


def get_parameters(model: nn.Module) -> NDArrays:
    """Extrae pesos del modelo como lista de arrays NumPy."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: NDArrays) -> None:
    """Carga pesos desde lista de arrays NumPy al modelo."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def train_local(model, loader, epochs, learning_rate, class_weights):
    """Entrena el modelo localmente durante N épocas."""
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


def eval_local(model, loader):
    """Evalúa el modelo localmente."""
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
    if len(set(all_true)) < 2:
        auroc = 0.5
    else:
        auroc = float(roc_auc_score(all_true, all_probs))
    return total_loss / len(loader.dataset), auroc, float(f1_score(all_true, all_preds, zero_division=0))


class HospitalClient(fl.client.NumPyClient):
    """Cliente Flower que representa un hospital.

    Cada hospital tiene sus datos locales y participa en el entrenamiento
    federado sin compartir los datos crudos, solo los pesos del modelo.
    """

    def __init__(self, hospital_id, train_data, test_data, n_features,
                 local_epochs=1, batch_size=128, learning_rate=1e-3):
        self.hospital_id = hospital_id
        self.n_features = n_features
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model = DiabetesReadmissionModel(n_features=n_features).to(DEVICE)

        # DataLoaders
        self.train_loader = DataLoader(
            TensorDataset(torch.tensor(train_data.X), torch.tensor(train_data.y)),
            batch_size=batch_size, shuffle=True,
        )
        self.test_loader = DataLoader(
            TensorDataset(torch.tensor(test_data.X), torch.tensor(test_data.y)),
            batch_size=batch_size, shuffle=False,
        )
        self.n_train = len(train_data.y)
        self.n_test = len(test_data.y)

        # Class weights
        n_pos = train_data.y.sum()
        n_neg = self.n_train - n_pos
        if n_pos > 0:
            self.class_weights = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32).to(DEVICE)
        else:
            self.class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32).to(DEVICE)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return get_parameters(self.model)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        train_local(self.model, self.train_loader, self.local_epochs,
                    self.learning_rate, self.class_weights)
        return get_parameters(self.model), self.n_train, {"hospital_id": self.hospital_id}

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        loss, auroc, f1 = eval_local(self.model, self.test_loader)
        return loss, self.n_test, {
            "auroc": auroc, "f1": f1, "hospital_id": self.hospital_id,
        }
