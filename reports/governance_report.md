# Reporte de Cumplimiento de Gobernanza

**Proyecto:** Marco híbrido de gobernanza para IA en decisiones clínicas — Colombia  
**Fecha:** 2026-08-13 16:50:16  
**Marco regulatorio:** Ley 1581/2012 — Habeas Data, CONPES 4144/2025 — Política Nacional de IA, Ley 1751/2015 — Ley Estatutaria de Salud  

## Resumen ejecutivo

| Métrica | Valor |
|---|---|
| Total de verificaciones | 29 |
| Pasadas | 27 |
| Fallidas | 2 |
| Fallas críticas | 0 |
| Tasa de cumplimiento | 93.1% |

## Componente: privacy

| Verificación | Esperado | Actual | Estado | Severidad |
|---|---|---|---|---|
| epsilon_dentro_umbral (target=1.0) | `< 5.5` | `0.995` | ✅ Cumple | critical |
| epsilon_dentro_umbral (target=5.0) | `< 5.5` | `4.996` | ✅ Cumple | critical |

## Componente: fairness

| Verificación | Esperado | Actual | Estado | Severidad |
|---|---|---|---|---|
| Baseline Centralizado | DP diff (race) | `<= 0.1` | `0.0193` | ✅ Cumple | normal |
| Baseline Centralizado | EO diff (race) | `<= 0.1` | `0.0683` | ✅ Cumple | normal |
| Baseline Centralizado | DP diff (gender) | `<= 0.1` | `0.002` | ✅ Cumple | normal |
| Baseline Centralizado | EO diff (gender) | `<= 0.1` | `0.0107` | ✅ Cumple | normal |
| Baseline Centralizado | DP diff (region) | `<= 0.1` | `0.0236` | ✅ Cumple | normal |
| Baseline Centralizado | EO diff (region) | `<= 0.1` | `0.0381` | ✅ Cumple | normal |
| Baseline Centralizado | DP diff (stratum) | `<= 0.1` | `0.0469` | ✅ Cumple | normal |
| Baseline Centralizado | EO diff (stratum) | `<= 0.1` | `0.0682` | ✅ Cumple | normal |
| Baseline Centralizado | Δ interseccional (race × stratum) | `<= 0.15` | `0.1442` | ✅ Cumple | normal |
| Baseline Centralizado | Δ interseccional (gender × region) | `<= 0.15` | `0.0396` | ✅ Cumple | normal |
| Federado sin DP | DP diff (race) | `<= 0.1` | `0.0306` | ✅ Cumple | normal |
| Federado sin DP | EO diff (race) | `<= 0.1` | `0.1336` | ❌ Falla | high |
| Federado sin DP | DP diff (gender) | `<= 0.1` | `0.0037` | ✅ Cumple | normal |
| Federado sin DP | EO diff (gender) | `<= 0.1` | `0.0081` | ✅ Cumple | normal |
| Federado sin DP | DP diff (region) | `<= 0.1` | `0.0139` | ✅ Cumple | normal |
| Federado sin DP | EO diff (region) | `<= 0.1` | `0.0695` | ✅ Cumple | normal |
| Federado sin DP | DP diff (stratum) | `<= 0.1` | `0.0578` | ✅ Cumple | normal |
| Federado sin DP | EO diff (stratum) | `<= 0.1` | `0.0649` | ✅ Cumple | normal |
| Federado sin DP | Δ interseccional (race × stratum) | `<= 0.15` | `0.1977` | ❌ Falla | high |
| Federado sin DP | Δ interseccional (gender × region) | `<= 0.15` | `0.0449` | ✅ Cumple | normal |

## Componente: explainability

| Verificación | Esperado | Actual | Estado | Severidad |
|---|---|---|---|---|
| SHAP top-K features | `>= 10` | `30` | ✅ Cumple | normal |
| LIME número de explicaciones | `>= 1` | `5` | ✅ Cumple | normal |

## Componente: federated_learning

| Verificación | Esperado | Actual | Estado | Severidad |
|---|---|---|---|---|
| hospitales_por_ronda | `>= 3` | `10` | ✅ Cumple | critical |
| raw_data_transmission | `false` | `false (arquitectura)` | ✅ Cumple | critical |

## Componente: model_utility

| Verificación | Esperado | Actual | Estado | Severidad |
|---|---|---|---|---|
| AUROC federado | `>= 0.6` | `0.6647` | ✅ Cumple | high |
| AUPRC federado | `>= 0.25` | `0.3175` | ✅ Cumple | normal |
| pérdida AUROC vs baseline | `<= 0.1` | `0.0009` | ✅ Cumple | normal |
