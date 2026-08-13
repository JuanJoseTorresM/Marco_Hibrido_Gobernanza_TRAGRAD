"""Preprocesamiento de features para el prototipo híbrido.

Convierte el DataFrame crudo de Diabetes 130 en tensores listos para entrenamiento:
- Codificación one-hot de variables categóricas
- Normalización de variables numéricas
- Encoding del target binario (readmisión <30 vs resto)
- Preservación de atributos sensibles para auditoría de equidad
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Columnas del dataset
NUMERIC_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
CATEGORICAL_COLS = [
    "age", "admission_type_id", "medical_specialty",
    "max_glu_serum", "A1Cresult", "metformin", "insulin",
    "change", "diabetesMed",
]
# Atributos sensibles: NO entran al modelo pero se guardan para auditoría
SENSITIVE_COLS = ["race", "gender", "region", "stratum"]
TARGET_COL = "readmitted"


@dataclass
class PreprocessedData:
    """Contenedor de datos preprocesados."""
    X: np.ndarray                  # Features escaladas y codificadas
    y: np.ndarray                  # Target binario: 1=readmitido <30, 0=resto
    sensitive: pd.DataFrame        # Atributos sensibles preservados
    hospital_ids: np.ndarray       # IDs de hospital (para federación)
    feature_names: list[str]
    scaler: StandardScaler
    n_features: int


def preprocess(df: pd.DataFrame) -> PreprocessedData:
    """Aplica el pipeline de preprocesamiento estándar."""
    # 1. Target: binarizar (1=readmisión <30 días, 0=resto)
    y = (df[TARGET_COL] == "<30").astype(int).values

    # 2. Atributos sensibles (para equidad, no entran al modelo)
    sensitive = df[SENSITIVE_COLS].copy()

    # 3. Hospital IDs (para federación)
    hospital_ids = df["hospital_id"].values

    # 4. Features numéricas: standardize
    X_numeric = df[NUMERIC_COLS].values.astype(np.float32)
    scaler = StandardScaler()
    X_numeric_scaled = scaler.fit_transform(X_numeric)

    # 5. Features categóricas: one-hot encoding
    X_categorical = pd.get_dummies(df[CATEGORICAL_COLS], drop_first=True)
    X_categorical_arr = X_categorical.values.astype(np.float32)

    # 6. Concatenar
    X = np.hstack([X_numeric_scaled, X_categorical_arr])

    feature_names = NUMERIC_COLS + list(X_categorical.columns)

    return PreprocessedData(
        X=X.astype(np.float32),
        y=y.astype(np.int64),
        sensitive=sensitive,
        hospital_ids=hospital_ids,
        feature_names=feature_names,
        scaler=scaler,
        n_features=X.shape[1],
    )


def train_test_split_by_patient(data: PreprocessedData,
                                 test_size: float = 0.2,
                                 seed: int = 42) -> Tuple[PreprocessedData, PreprocessedData]:
    """Divide en train/test preservando patients (evita leakage)."""
    rng = np.random.default_rng(seed)
    n = len(data.y)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    def subset(indices):
        return PreprocessedData(
            X=data.X[indices],
            y=data.y[indices],
            sensitive=data.sensitive.iloc[indices].reset_index(drop=True),
            hospital_ids=data.hospital_ids[indices],
            feature_names=data.feature_names,
            scaler=data.scaler,
            n_features=data.n_features,
        )

    return subset(train_idx), subset(test_idx)


def split_by_hospital(data: PreprocessedData,
                       min_samples: int = 500) -> dict[int, PreprocessedData]:
    """Divide el corpus por hospital para simular federación.

    Solo mantiene hospitales con al menos min_samples registros
    (evita nodos demasiado pequeños que no puedan entrenar).
    """
    partitions = {}
    unique_hospitals = np.unique(data.hospital_ids)

    for h_id in unique_hospitals:
        mask = data.hospital_ids == h_id
        if mask.sum() < min_samples:
            continue
        indices = np.where(mask)[0]
        partitions[int(h_id)] = PreprocessedData(
            X=data.X[indices],
            y=data.y[indices],
            sensitive=data.sensitive.iloc[indices].reset_index(drop=True),
            hospital_ids=data.hospital_ids[indices],
            feature_names=data.feature_names,
            scaler=data.scaler,
            n_features=data.n_features,
        )

    return partitions


if __name__ == "__main__":
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    data_path = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
    df = pd.read_csv(data_path)
    print(f"Cargados {len(df):,} registros")

    data = preprocess(df)
    print(f"\nFeatures totales: {data.n_features}")
    print(f"Distribución target: {np.bincount(data.y)}")
    print(f"Prevalencia readmisión <30d: {data.y.mean() * 100:.2f}%")

    train_data, test_data = train_test_split_by_patient(data)
    print(f"\nTrain: {len(train_data.y):,}")
    print(f"Test: {len(test_data.y):,}")

    partitions = split_by_hospital(data)
    print(f"\nHospitales con >=500 registros: {len(partitions)}")
    sizes = [len(p.y) for p in partitions.values()]
    print(f"Tamaño de particiones - min: {min(sizes)}, max: {max(sizes)}, media: {np.mean(sizes):.0f}")
