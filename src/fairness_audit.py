"""Auditoría de equidad interseccional con Fairlearn.

Evalúa disparidad entre subgrupos demográficos:
- Race (Caucasian, AfricanAmerican, Hispanic, Asian, Other)
- Gender (Female, Male)
- Region (Norte, Centro, Sur, Occidente, Oriente)
- Stratum (1-6, estrato socioeconómico colombiano)

E intersecciones críticas:
- Race × Stratum (raza × nivel socioeconómico)
- Gender × Region (género × región geográfica)

Detecta si el modelo tiene sesgos que podrían amplificar
desigualdades sanitarias existentes en poblaciones vulnerables.

Uso:
    python src/fairness_audit.py

Salidas:
    reports/fairness_audit.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from fairlearn.metrics import (
    MetricFrame, selection_rate, demographic_parity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, recall_score,
)

from preprocessing import preprocess, train_test_split_by_patient
from model import DiabetesReadmissionModel

# Rutas relativas al repositorio
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


def load_model(model_path: Path, n_features: int) -> DiabetesReadmissionModel:
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model = DiabetesReadmissionModel(n_features=n_features).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def get_predictions(model, X):
    """Devuelve predicciones binarias y probabilidades."""
    with torch.no_grad():
        X_t = torch.tensor(X)
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)
    return preds, probs


def audit_by_attribute(y_true, y_pred, y_prob, sensitive_col, attr_name):
    """Métricas por subgrupo de un atributo sensible."""
    metric_fns = {
        "selection_rate": selection_rate,
        "accuracy": accuracy_score,
        "precision": lambda y, y_hat: precision_score(y, y_hat, zero_division=0),
        "recall (TPR)": lambda y, y_hat: recall_score(y, y_hat, zero_division=0),
    }
    frame = MetricFrame(
        metrics=metric_fns,
        y_true=y_true, y_pred=y_pred,
        sensitive_features=sensitive_col,
    )

    result = {
        "attribute": attr_name,
        "by_group": frame.by_group.to_dict(),
        "overall": frame.overall.to_dict(),
        "differences": {k: float(frame.difference(method="between_groups")[k])
                        for k in metric_fns},
        "ratios": {k: float(frame.ratio(method="between_groups")[k])
                   for k in metric_fns},
    }

    try:
        dp_diff = demographic_parity_difference(
            y_true, y_pred, sensitive_features=sensitive_col
        )
        eo_diff = equalized_odds_difference(
            y_true, y_pred, sensitive_features=sensitive_col
        )
        result["demographic_parity_difference"] = float(dp_diff)
        result["equalized_odds_difference"] = float(eo_diff)
    except Exception:
        result["demographic_parity_difference"] = None
        result["equalized_odds_difference"] = None

    return result


def intersectional_audit(y_true, y_pred, sensitive_df, attrs):
    """Auditoría interseccional entre pares de atributos sensibles."""
    combined = sensitive_df[attrs].astype(str).agg(" × ".join, axis=1).values
    unique = np.unique(combined)
    result = {"intersection": " × ".join(attrs), "by_group": {}}
    for g in unique:
        mask = combined == g
        if mask.sum() < 30:
            continue
        result["by_group"][g] = {
            "n": int(mask.sum()),
            "selection_rate": float(y_pred[mask].mean()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
            "recall": float(recall_score(y_true[mask], y_pred[mask], zero_division=0)),
            "true_prevalence": float(y_true[mask].mean()),
        }
    # Diferencias entre grupos
    rates = [g["selection_rate"] for g in result["by_group"].values()]
    if rates:
        result["max_selection_rate_diff"] = float(max(rates) - min(rates))
    return result


def audit_model(model, test_data, model_name):
    """Ejecuta la auditoría completa sobre un modelo."""
    print(f"\n{'=' * 70}")
    print(f"MODELO: {model_name}")
    print(f"{'=' * 70}")

    y_pred, y_prob = get_predictions(model, test_data.X)
    y_true = test_data.y

    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    print(f"\nMétricas globales:")
    print(f"  AUROC: {overall['auroc']:.4f} | F1: {overall['f1_score']:.4f} | "
          f"Acc: {overall['accuracy']:.4f}")

    # Auditoría por cada atributo sensible individual
    sensitive_df = test_data.sensitive
    audits = {}
    for attr in ["race", "gender", "region", "stratum"]:
        if attr not in sensitive_df.columns:
            continue
        audit = audit_by_attribute(y_true, y_pred, y_prob, sensitive_df[attr].values, attr)
        audits[attr] = audit
        print(f"\n  Auditoría por '{attr}':")
        print(f"    Demographic parity diff:  {audit['demographic_parity_difference']:.4f}")
        print(f"    Equalized odds diff:      {audit['equalized_odds_difference']:.4f}")
        print(f"    Δ selection rate:         {audit['differences']['selection_rate']:.4f}")
        print(f"    Δ recall (TPR):           {audit['differences']['recall (TPR)']:.4f}")
        # Mostrar tasas por subgrupo
        for group, sel_rate in audit["by_group"]["selection_rate"].items():
            print(f"      {str(group):20s}: selection_rate={sel_rate:.4f}")

    # Auditorías interseccionales
    intersections = [
        ["race", "stratum"],
        ["gender", "region"],
    ]
    intersectional = []
    for pair in intersections:
        result = intersectional_audit(y_true, y_pred, sensitive_df, pair)
        intersectional.append(result)
        print(f"\n  Interseccional '{' × '.join(pair)}':")
        print(f"    Δ selection rate max-min: {result.get('max_selection_rate_diff', 0):.4f}")

    return {
        "model_name": model_name,
        "overall": overall,
        "audits_per_attribute": audits,
        "intersectional": intersectional,
    }


def main():
    print("=" * 70)
    print("AUDITORÍA DE EQUIDAD INTERSECCIONAL — Fairlearn")
    print("=" * 70)

    # Cargar datos
    df = pd.read_csv(DATA_PATH)
    data = preprocess(df)
    _, global_test = train_test_split_by_patient(data, test_size=0.2, seed=42)
    print(f"Test set: {len(global_test.y):,} muestras")

    # Auditar modelos: baseline centralizado y federado sin DP
    all_audits = []

    # 1. Baseline centralizado
    baseline_model = load_model(REPORTS_DIR / "baseline_model.pt", data.n_features)
    all_audits.append(audit_model(baseline_model, global_test, "Baseline Centralizado"))

    # 2. Federado sin DP
    fed_model = load_model(REPORTS_DIR / "federated_model.pt", data.n_features)
    all_audits.append(audit_model(fed_model, global_test, "Federado sin DP"))

    # Guardar
    output = REPORTS_DIR / "fairness_audit.json"
    output.write_text(json.dumps({
        "experiment": "fairness_audit_intersectional",
        "n_test_samples": len(global_test.y),
        "audits": all_audits,
    }, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"\nGuardado: {output}")

    # Resumen ejecutivo
    print("\n" + "=" * 70)
    print("RESUMEN EJECUTIVO — Detección de sesgos")
    print("=" * 70)
    for audit in all_audits:
        print(f"\n{audit['model_name']}:")
        for attr, a in audit["audits_per_attribute"].items():
            dp = a.get("demographic_parity_difference")
            eo = a.get("equalized_odds_difference")
            flag_dp = "⚠️ ALERTA" if dp and dp > 0.10 else "✓"
            flag_eo = "⚠️ ALERTA" if eo and eo > 0.10 else "✓"
            print(f"  {attr:10s} | DP diff={dp:.4f} {flag_dp} | EO diff={eo:.4f} {flag_eo}")


if __name__ == "__main__":
    main()
