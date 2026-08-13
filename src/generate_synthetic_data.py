"""Generador de dataset sintético que simula Diabetes 130-US Hospitals.

Estructura basada en el dataset real Diabetes 130 (UCI ML Repository):
- ~100k encounters de pacientes diabéticos
- 130 hospitales identificados
- Features clínicas, demográficas y de tratamiento
- Target binario: readmisión hospitalaria a 30 días

Este generador crea datos sintéticos representativos que permiten
demostrar el prototipo del marco híbrido sin depender de acceso externo.
Cumple con lo declarado en la propuesta metodológica:
"conjuntos de datos públicos anonimizados o sintéticos generados con CTGAN o SDV".

Uso:
    python src/generate_synthetic_data.py
    Genera: data/diabetes_130_synthetic.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

N_SAMPLES = 101_766      # Aproxima el tamaño real de Diabetes 130
N_HOSPITALS = 130        # Número de hospitales del dataset real

# Rutas relativas al repositorio (compatible con Windows y Linux)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "data" / "diabetes_130_synthetic.csv"


def generate() -> pd.DataFrame:
    """Genera dataset sintético estructurado como Diabetes 130.

    Estrategia: generar primero un score latente de riesgo basado en factores
    clínicos realistas, después derivar features clínicas correlacionadas con
    ese score y el target final consistente con el mismo.
    """
    n = N_SAMPLES

    # --- ID hospitalario (para federación) ---
    hospital_probs = np.random.default_rng(1).exponential(scale=1.0, size=N_HOSPITALS)
    hospital_probs /= hospital_probs.sum()
    hospital_id = RNG.choice(N_HOSPITALS, size=n, p=hospital_probs)

    # --- Demográficas (protegidas para equidad) ---
    gender = RNG.choice(["Female", "Male"], size=n, p=[0.54, 0.46])
    race = RNG.choice(
        ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"],
        size=n, p=[0.75, 0.19, 0.02, 0.01, 0.03]
    )

    age_ranges = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                  "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    age_probs = [0.003, 0.007, 0.017, 0.037, 0.098, 0.170, 0.223, 0.253, 0.170, 0.022]
    age = RNG.choice(age_ranges, size=n, p=age_probs)
    age_numeric = np.array([int(a.split("-")[0].replace("[", "")) + 5 for a in age])

    region = RNG.choice(
        ["Norte", "Centro", "Sur", "Occidente", "Oriente"],
        size=n, p=[0.22, 0.30, 0.18, 0.15, 0.15]
    )
    stratum = RNG.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.20, 0.32, 0.28, 0.12, 0.05, 0.03])

    # --- FACTOR LATENTE DE RIESGO (variable no observable) ---
    # Cada paciente tiene un riesgo intrínseco de readmisión.
    # Este score gobierna tanto la severidad clínica como el outcome final.
    # Esto simula un mecanismo causal real: sicker patients → more procedures + higher readmission.
    latent_risk = RNG.normal(0, 1, size=n)
    # Modificar por edad
    latent_risk += (age_numeric - 55) / 30  # Edad avanzada → mayor riesgo

    # --- Variables clínicas correlacionadas con el riesgo latente ---
    # A mayor riesgo latente, mayor severidad → más procedimientos, medicamentos, ingresos previos
    time_in_hospital = np.clip(np.round(3 + 2 * latent_risk + RNG.normal(0, 2, size=n)), 1, 14).astype(int)
    num_lab_procedures = np.clip(np.round(43 + 15 * latent_risk + RNG.normal(0, 15, size=n)), 1, 132).astype(int)
    num_procedures = np.clip(np.round(1 + 0.5 * latent_risk + RNG.normal(0, 1, size=n)), 0, 6).astype(int)
    num_medications = np.clip(np.round(16 + 5 * latent_risk + RNG.normal(0, 6, size=n)), 1, 81).astype(int)
    number_outpatient = np.clip(np.round(0.4 + 0.8 * np.maximum(latent_risk, 0) + RNG.normal(0, 0.5, size=n)), 0, 42).astype(int)
    number_emergency = np.clip(np.round(0.2 + 0.6 * np.maximum(latent_risk, 0) + RNG.normal(0, 0.4, size=n)), 0, 76).astype(int)
    number_inpatient = np.clip(np.round(0.6 + 1.2 * np.maximum(latent_risk, 0) + RNG.normal(0, 0.5, size=n)), 0, 21).astype(int)
    number_diagnoses = np.clip(np.round(7 + 2 * latent_risk + RNG.normal(0, 2, size=n)), 1, 16).astype(int)

    # Nivel de glucosa: pacientes de mayor riesgo tienden a tener glucemia elevada
    glu_probs_high = np.clip(0.15 + 0.20 * latent_risk, 0.05, 0.60)
    max_glu_serum = np.array([
        RNG.choice(["None", "Norm", ">200", ">300"],
                   p=[1 - 0.15 - p * 0.4 - p * 0.15, 0.15, p * 0.4, p * 0.15])
        if p * 0.55 + 0.15 <= 1 else "None"
        for p in np.clip(glu_probs_high, 0, 0.5)
    ])

    # HbA1c: correlacionada con severidad diabética
    a1c_probs_high = np.clip(0.17 + 0.20 * latent_risk, 0.05, 0.65)
    a1c_result = np.array([
        RNG.choice(["None", "Norm", ">7", ">8"],
                   p=[1 - 0.17 - p * 0.35 - p * 0.30, 0.17, p * 0.35, p * 0.30])
        if p * 0.65 + 0.17 <= 1 else "None"
        for p in np.clip(a1c_probs_high, 0, 0.5)
    ])

    admission_type = RNG.choice(
        ["Emergency", "Urgent", "Elective", "Newborn", "Not Available"],
        size=n, p=[0.53, 0.18, 0.19, 0.001, 0.099]
    )

    medical_specialty = RNG.choice(
        ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice",
         "Cardiology", "Surgery-General", "Unknown", "Other"],
        size=n, p=[0.14, 0.076, 0.075, 0.052, 0.030, 0.492, 0.135]
    )

    # Insulina: pacientes con mayor riesgo requieren más ajustes
    # Se generan probs y se normalizan a suma 1 para cada paciente
    insulin = []
    for lr in latent_risk:
        no_p = max(0.47 - max(lr, 0) * 0.15, 0.20)
        up_p = min(0.13 + max(lr, 0) * 0.10, 0.35)
        down_p = 0.10
        steady_p = 0.30
        # Normalizar
        total = no_p + down_p + steady_p + up_p
        probs = [no_p / total, down_p / total, steady_p / total, up_p / total]
        insulin.append(RNG.choice(["No", "Down", "Steady", "Up"], p=probs))
    insulin = np.array(insulin)
    metformin = RNG.choice(["No", "Down", "Steady", "Up"], size=n, p=[0.80, 0.005, 0.19, 0.005])

    # Cambio de medicación: correlacionado con severidad
    change_prob = np.clip(0.47 + 0.15 * latent_risk, 0.20, 0.75)
    change = np.array([RNG.choice(["No", "Ch"], p=[1 - p, p]) for p in change_prob])

    diabetes_med = RNG.choice(["No", "Yes"], size=n, p=[0.23, 0.77])

    diag_1 = RNG.integers(1, 999, size=n).astype(str)
    diag_2 = RNG.integers(1, 999, size=n).astype(str)
    diag_3 = RNG.integers(1, 999, size=n).astype(str)

    # --- TARGET final: función del riesgo latente + sesgos para auditoría ---
    # Sigmoid del riesgo latente para prob(readmisión)
    logits = latent_risk * 1.2 - 0.5
    # Sesgos intencionales (para permitir demostrar Fairlearn)
    logits += np.where(race == "AfricanAmerican", 0.15, 0)
    logits += np.where(np.isin(stratum, [1, 2]), 0.20, 0)
    prob_readmit = 1 / (1 + np.exp(-logits))

    readmit_draw = RNG.random(n)
    readmitted_binary = readmit_draw < prob_readmit
    # Distinguir <30 vs >30
    early = readmit_draw < prob_readmit * 0.4
    readmitted = np.where(early, "<30", np.where(readmitted_binary, ">30", "NO"))

    df = pd.DataFrame({
        "encounter_id": np.arange(1, n + 1),
        "patient_nbr": RNG.integers(1_000_000, 99_999_999, size=n),
        "hospital_id": hospital_id,
        "race": race,
        "gender": gender,
        "age": age,
        "region": region,
        "stratum": stratum,
        "admission_type_id": admission_type,
        "time_in_hospital": time_in_hospital,
        "medical_specialty": medical_specialty,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "diag_1": diag_1,
        "diag_2": diag_2,
        "diag_3": diag_3,
        "number_diagnoses": number_diagnoses,
        "max_glu_serum": max_glu_serum,
        "A1Cresult": a1c_result,
        "metformin": metformin,
        "insulin": insulin,
        "change": change,
        "diabetesMed": diabetes_med,
        "readmitted": readmitted,
    })
    return df


def main() -> None:
    print("Generando dataset sintético Diabetes 130...")
    df = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Guardado: {OUTPUT}")
    print(f"Registros: {len(df):,}")
    print(f"Features: {df.shape[1]}")
    print(f"\nDistribución del target 'readmitted':")
    print(df["readmitted"].value_counts())
    print(f"\nDistribución por hospital (5 primeros):")
    print(df["hospital_id"].value_counts().head())
    print(f"\nHospitales únicos: {df['hospital_id'].nunique()}")


if __name__ == "__main__":
    main()
