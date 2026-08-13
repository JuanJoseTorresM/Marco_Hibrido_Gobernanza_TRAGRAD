# Prototipo Fase 2 — Marco Híbrido de Gobernanza para IA en Decisiones Clínicas

**Trabajo de Grado — Ingeniería de Sistemas, Universidad Santo Tomás Tunja**

Autores: Juan José Torres Mojica · Luis Miguel Cipagauta Pardo

## Descripción

Prototipo funcional que demuestra la integración de cinco componentes del marco híbrido propuesto para gobernanza de sistemas de IA en decisiones clínicas en Colombia:

1. **Aprendizaje federado** (FedAvg) — colaboración multi-hospital sin compartir datos crudos
2. **Privacidad diferencial** (DP-SGD con Opacus) — garantías formales de protección de pacientes
3. **Explicabilidad** (SHAP + LIME) — justificación algorítmica global y local
4. **Auditoría de equidad interseccional** (Fairlearn) — detección de sesgos en subgrupos
5. **Capa de gobernanza declarativa** (YAML) — verificación automática de cumplimiento

## Stack técnico

- Python 3.12
- PyTorch 2.13 (modelos)
- Opacus 1.6 (privacidad diferencial)
- Fairlearn 0.14 (auditoría de equidad)
- SHAP 0.52 + LIME (explicabilidad)
- Flower 1.33 (aprendizaje federado, con simulación manual)

## Estructura del repositorio

```
prototipo_fase2/
├── config/
│   └── config.yaml                  # Umbrales de gobernanza declarativos
├── data/
│   └── diabetes_130_synthetic.csv   # Dataset sintético estructurado como Diabetes 130
├── src/
│   ├── generate_synthetic_data.py   # Generador del dataset
│   ├── preprocessing.py             # Feature engineering
│   ├── model.py                     # MLP en PyTorch
│   ├── baseline_centralized.py      # Entrenamiento centralizado (referencia)
│   ├── federated_manual.py          # Simulación FedAvg manual (10 hospitales)
│   ├── federated_dp.py              # Federación + DP-SGD (ε ∈ [1.0, 5.0])
│   ├── fairness_audit.py            # Auditoría interseccional de equidad
│   ├── explainability.py            # SHAP global + LIME local
│   ├── governance.py                # Verificación automática de umbrales
│   ├── analysis_fase3.py            # Análisis crítico Fase 3
│   └── client.py                    # Cliente Flower (con Ray)
├── reports/                         # Salidas de cada experimento
└── docs/                            # Documentación técnica
```

## Ejecución completa

```bash
# 1. Generar dataset sintético
python src/generate_synthetic_data.py

# 2. Entrenar baseline centralizado (referencia)
python src/baseline_centralized.py

# 3. Federación (10 hospitales)
python src/federated_manual.py

# 4. Federación + privacidad diferencial (ε=1.0 y ε=5.0)
python src/federated_dp.py

# 5. Auditoría de equidad
python src/fairness_audit.py

# 6. Explicabilidad SHAP + LIME
python src/explainability.py

# 7. Verificación de gobernanza
python src/governance.py

# 8. Análisis crítico Fase 3
python src/analysis_fase3.py
```

## Resultados sintetizados

### Comparativo de configuraciones

| Configuración | AUROC | AUPRC | F1 | ε |
|---|---:|---:|---:|---:|
| Baseline centralizado | 0.6658 | 0.3177 | 0.4076 | ∞ |
| Federado (10 hospitales) | 0.6647 | 0.3175 | 0.4094 | ∞ |
| Federado + DP (ε=5.0) | 0.6464 | 0.2937 | 0.0000 | 4.996 |
| Federado + DP (ε=1.0) | 0.6253 | 0.2724 | 0.0000 | 0.995 |

### Auditoría de gobernanza automática

- **29 verificaciones ejecutadas**
- **27 pasaron / 2 fallaron** (93.1% cumplimiento)
- **0 fallas críticas**
- Fallas detectadas correctamente: equidad interseccional race × stratum
  amplificada por federación sin DP (justifica capa de gobernanza)

## Limitaciones conocidas

Los datos utilizados son sintéticos por restricciones temporales del cronograma
y acceso a datasets reales. Esta estrategia fue declarada explícitamente en la
propuesta metodológica ("datos sintéticos con CTGAN o SDV"). La arquitectura
del prototipo es agnóstica al origen de los datos.

## Alineación normativa

- Ley 1581 de 2012 (Habeas Data)
- CONPES 4144 de 2025 (Política Nacional de IA)
- Ley 1751 de 2015 (Ley Estatutaria de Salud)

## Reproducibilidad

Todas las corridas fijan `seed=42` para NumPy y PyTorch. Los resultados son
deterministas dado el mismo dataset y configuración.
