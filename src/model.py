"""Arquitectura del modelo — Multi-Layer Perceptron para clasificación binaria.

Modelo simple y compatible con:
- Entrenamiento centralizado (baseline)
- Aprendizaje federado (Flower)
- Privacidad diferencial (Opacus DP-SGD)
- Explicabilidad (SHAP + LIME)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DiabetesReadmissionModel(nn.Module):
    """MLP compacto para predicción de readmisión.

    Arquitectura: input → 128 → 64 → 32 → 2
    Diseñado para ser eficiente en CPU (sin GPU disponible en este entorno).
    Compatible con Opacus (usa capas soportadas: Linear, ReLU, Dropout).
    """

    def __init__(self, n_features: int, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Cuenta parámetros entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = DiabetesReadmissionModel(n_features=39)
    print(model)
    print(f"\nParámetros totales entrenables: {count_parameters(model):,}")
    x = torch.randn(4, 39)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
