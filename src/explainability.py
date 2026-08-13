"""Explicabilidad post-hoc con SHAP y LIME.

Aplica dos técnicas complementarias:

1. SHAP (SHapley Additive exPlanations):
   - Explicaciones globales: importancia media de features en todo el dataset
   - Basado en teoría de juegos (valores de Shapley)
   - Consistente y aditivo

2. LIME (Local Interpretable Model-agnostic Explanations):
   - Explicaciones locales: explica una predicción individual
   - Aproxima el modelo con un modelo lineal en la vecindad del punto
   - Útil para justificar decisiones clínicas individuales

Uso:
    python src/explainability.py

Salidas:
    reports/explainability_shap.json
    reports/explainability_lime_samples.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import shap
from lime.lime_tabular import LimeTabularExplainer

from preprocessing import preprocess, train_test_split_by_patient
from model import DiabetesReadmissionModel

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEVICE = torch.device("cpu")

# SHAP y LIME sobre muestras representativas (por tiempo de cómputo)
N_BACKGROUND = 100    # Muestras para background de SHAP
N_TO_EXPLAIN = 200    # Muestras a explicar con SHAP
N_LIME_SAMPLES = 5    # Ejemplos individuales para LIME

torch.manual_seed(42)
np.random.seed(42)


def load_model(model_path: Path, n_features: int) -> DiabetesReadmissionModel:
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = DiabetesReadmissionModel(n_features=n_features).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict_proba(model):
    """Wrapper para SHAP/LIME: devuelve probabilidades para clase 1."""
    def _predict(X):
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            logits = model(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs
    return _predict


def shap_global_analysis(model, X_background, X_to_explain, feature_names):
    """Análisis SHAP global — importancia media de features."""
    print(f"\n[SHAP] Analizando {len(X_to_explain)} muestras con background de {len(X_background)}...")

    explainer = shap.KernelExplainer(predict_proba(model), X_background)
    # Explicar solo clase positiva (readmisión <30d)
    shap_values = explainer.shap_values(X_to_explain, nsamples=50, silent=True)

    # SHAP para clase 1 (índice 1 en output)
    if isinstance(shap_values, list):
        shap_class1 = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_class1 = shap_values[:, :, 1]
    else:
        shap_class1 = shap_values

    # Importancia media absoluta por feature
    mean_abs_shap = np.abs(shap_class1).mean(axis=0)

    ranking = sorted(zip(feature_names, mean_abs_shap), key=lambda x: -x[1])
    print("\n  Top 15 features por importancia SHAP:")
    for i, (name, importance) in enumerate(ranking[:15], 1):
        bar = "█" * int(importance * 300)
        print(f"  {i:2d}. {name:35s} {importance:.4f} {bar}")

    return {
        "n_background": len(X_background),
        "n_explained": len(X_to_explain),
        "top_features": [
            {"rank": i + 1, "feature": name, "mean_abs_shap": float(imp)}
            for i, (name, imp) in enumerate(ranking[:30])
        ],
    }


def lime_local_explanations(model, X_train, X_to_explain, feature_names,
                             sensitive_df, n_samples=5):
    """Explicaciones LIME locales para casos individuales."""
    print(f"\n[LIME] Generando explicaciones para {n_samples} casos individuales...")

    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No readmisión", "Readmisión <30d"],
        discretize_continuous=True,
        random_state=42,
    )

    # Seleccionar casos de interés: diversidad de subgrupos
    indices = np.random.choice(len(X_to_explain), n_samples, replace=False)

    explanations = []
    predict_fn = predict_proba(model)

    for idx in indices:
        instance = X_to_explain[idx]
        exp = explainer.explain_instance(
            instance, predict_fn, num_features=10, num_samples=1000,
        )

        # Predicción del modelo
        prob = predict_fn(instance.reshape(1, -1))[0]

        # Features contribuyentes
        as_list = exp.as_list()

        # Info del paciente (atributos sensibles)
        patient_info = {}
        if idx < len(sensitive_df):
            patient_info = sensitive_df.iloc[idx].to_dict()

        explanation = {
            "instance_idx": int(idx),
            "predicted_probability": {"no_readmit": float(prob[0]), "readmit_30d": float(prob[1])},
            "predicted_class": int(np.argmax(prob)),
            "patient_attributes": {k: str(v) for k, v in patient_info.items()},
            "top_contributing_features": [
                {"feature_rule": str(f), "weight": float(w)}
                for f, w in as_list
            ],
        }
        explanations.append(explanation)

        print(f"\n  Caso {idx}: prob(readmit<30)={prob[1]:.3f}")
        print(f"    Perfil: {', '.join(f'{k}={v}' for k, v in patient_info.items())}")
        print(f"    Factores contribuyentes principales:")
        for f, w in as_list[:5]:
            direction = "aumenta" if w > 0 else "reduce"
            print(f"      • {f[:60]:60s} → {direction} riesgo ({w:+.4f})")

    return explanations


def main():
    print("=" * 70)
    print("EXPLICABILIDAD — SHAP (global) + LIME (local)")
    print("=" * 70)

    # Cargar datos
    df = pd.read_csv(DATA_PATH)
    data = preprocess(df)
    train_data, test_data = train_test_split_by_patient(data, test_size=0.2, seed=42)
    print(f"Test set: {len(test_data.y):,} muestras")

    # Cargar modelo federado (el más representativo del marco)
    model = load_model(REPORTS_DIR / "federated_model.pt", data.n_features)
    print("Modelo cargado: federated_model.pt")

    # SHAP global
    rng = np.random.default_rng(42)
    idx_bg = rng.choice(len(train_data.X), N_BACKGROUND, replace=False)
    X_bg = train_data.X[idx_bg]

    idx_explain = rng.choice(len(test_data.X), N_TO_EXPLAIN, replace=False)
    X_ex = test_data.X[idx_explain]

    shap_result = shap_global_analysis(model, X_bg, X_ex, data.feature_names)

    output_shap = REPORTS_DIR / "explainability_shap.json"
    output_shap.write_text(json.dumps({
        "experiment": "shap_global_analysis",
        "model": "federated_model.pt",
        "shap_analysis": shap_result,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {output_shap}")

    # LIME local
    lime_explanations = lime_local_explanations(
        model, train_data.X, test_data.X, data.feature_names,
        test_data.sensitive, n_samples=N_LIME_SAMPLES,
    )

    output_lime = REPORTS_DIR / "explainability_lime_samples.json"
    output_lime.write_text(json.dumps({
        "experiment": "lime_local_explanations",
        "model": "federated_model.pt",
        "n_samples": N_LIME_SAMPLES,
        "explanations": lime_explanations,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {output_lime}")

    # Reporte consolidado
    print("\n" + "=" * 70)
    print("CONSISTENCIA SHAP-LIME — features top compartidas")
    print("=" * 70)
    top_shap = {f["feature"] for f in shap_result["top_features"][:10]}
    top_lime_features = set()
    for exp in lime_explanations:
        for f in exp["top_contributing_features"][:5]:
            # Extraer nombre de feature del rule
            rule = f["feature_rule"]
            for feat_name in data.feature_names:
                if feat_name in rule:
                    top_lime_features.add(feat_name)
                    break

    intersection = top_shap & top_lime_features
    print(f"Features top SHAP (10):     {len(top_shap)}")
    print(f"Features en top LIME (5):    {len(top_lime_features)}")
    print(f"Intersección SHAP ∩ LIME:    {len(intersection)}")
    print(f"Features en intersección:    {sorted(intersection)}")


if __name__ == "__main__":
    main()
