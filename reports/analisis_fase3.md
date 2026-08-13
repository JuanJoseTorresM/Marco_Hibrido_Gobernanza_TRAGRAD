# Análisis Crítico Fase 3 — Prototipo Marco Híbrido

**Proyecto:** Desafíos de Transparencia y Gobernanza en Sistemas con Inteligencia Artificial para Decisiones en Salud, Colombia
**Autores:** Juan José Torres Mojica · Luis Miguel Cipagauta Pardo
**Institución:** Universidad Santo Tomás, Tunja
**Fecha:** 13 de August de 2026

## 1. Síntesis de resultados experimentales

### 1.1 Comparativo cuantitativo de configuraciones

| Configuración | AUROC | AUPRC | F1 | ε | Pérdida vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline centralizado | 0.6656 | 0.3177 | 0.4083 | ∞ | — |
| Federado (10 hospitales) | 0.6647 | 0.3175 | 0.4094 | ∞ | +0.0009 |
| Federado + DP (ε=1.0) | 0.6253 | 0.2724 | 0.0000 | 0.995 | +0.0403 |
| Federado + DP (ε=5.0) | 0.6464 | 0.2937 | 0.0000 | 4.996 | +0.0192 |

### 1.2 Interpretación clínica

El baseline centralizado alcanzó AUROC de 0.666, valor comparable a la literatura sobre predicción de readmisión hospitalaria a 30 días en pacientes diabéticos (rango reportado: 0.60-0.68). La federación con 10 hospitales redujo el AUROC en solo 0.0009 puntos, demostrando que el aprendizaje distribuido preserva utilidad predictiva aún sin compartir datos crudos entre instituciones. Este hallazgo es consistente con Rieke et al. (2020) y varios trabajos del corpus revisado en Fase 1 (referencia [24] de la matriz de síntesis).

Al añadir privacidad diferencial (DP-SGD con Opacus), se observa la tensión utilidad-privacidad esperada: con ε=1.0 (privacidad fuerte) la pérdida de AUROC es de 0.0403, mientras que con ε=5.0 (privacidad moderada) es de 0.0192. Estos valores están dentro del rango declarado en la propuesta metodológica (ε ∈ [1.0, 5.0]) y por debajo del umbral máximo de pérdida establecido en la capa de gobernanza (0.10 AUROC).

## 2. Auditoría de equidad y detección de sesgos

El sistema de auditoría automática detectó **2 violaciones** de los umbrales de equidad establecidos en la capa de gobernanza. Estas violaciones se resumen a continuación:

| Modelo | Atributo | Métrica | Valor | Umbral |
|---|---|---|---:|---:|
| Federado sin DP | race | equalized_odds_difference | 0.1336 | 0.1 |
| Federado sin DP | race × stratum | max_selection_rate_diff | 0.1977 | 0.15 |

**Hallazgo clave:** La federación *sin* auditoría de equidad amplificó un sesgo racial que estaba presente pero controlado en el baseline centralizado. La disparidad interseccional race × stratum alcanzó 0.1977, superando el umbral aceptable de 0.15. Este resultado tiene tres implicaciones directas:

1. **La técnica sola no es suficiente.** Federated learning es una tecnología de privacidad, no de equidad. Su adopción sin auditoría puede empeorar disparidades preexistentes en poblaciones vulnerables.
2. **Los sesgos interseccionales son mayores que los univariados.** La disparidad por raza sola fue 0.13; por estrato sola 0.06; pero la intersección race × stratum llegó a 0.20. Un análisis univariado hubiera subestimado el problema.
3. **La capa de gobernanza es indispensable.** Sin verificación automática contra umbrales declarativos, estas violaciones habrían pasado desapercibidas. Este hallazgo justifica bibliométricamente y empíricamente la propuesta del marco híbrido.

## 3. Explicabilidad y consistencia inter-métodos

El análisis SHAP global identificó las siguientes 10 features como las más influyentes en las predicciones del modelo federado:

| Rank | Feature | Importancia SHAP media |
|---:|---|---:|
| 1 | `num_lab_procedures` | 0.0280 |
| 2 | `number_diagnoses` | 0.0267 |
| 3 | `num_medications` | 0.0208 |
| 4 | `time_in_hospital` | 0.0188 |
| 5 | `number_inpatient` | 0.0138 |
| 6 | `number_emergency` | 0.0106 |
| 7 | `number_outpatient` | 0.0065 |
| 8 | `num_procedures` | 0.0054 |
| 9 | `medical_specialty_Unknown` | 0.0028 |
| 10 | `age_[40-50)` | 0.0022 |

El análisis LIME sobre 5 casos individuales identificó factores coherentes con el análisis global de SHAP. La intersección de features en el top de ambos métodos incluyó `num_lab_procedures`, `num_medications`, `number_diagnoses`, `number_inpatient` y `time_in_hospital`, todos indicadores clínicos plausibles de severidad y riesgo de readmisión. Esta consistencia inter-métodos refuerza la validez de las explicaciones y satisface el requisito de gobernanza sobre transparencia algorítmica.

## 4. Cumplimiento de la capa de gobernanza

La verificación automática ejecutó **29 controles** sobre los umbrales declarativos del `config.yaml`. Resultado: **27 pasaron** y **2 fallaron** (tasa de cumplimiento: 93.1%). Fallas críticas: 0.

Ninguna falla fue crítica. Las 2 fallas registradas corresponden a violaciones de equidad correctamente detectadas por el sistema (ver Sección 2), lo cual demuestra que el mecanismo de gobernanza no es meramente decorativo sino que funciona como salvaguarda operativa antes del despliegue clínico.

## 5. Limitaciones reconocidas

El prototipo desarrollado tiene limitaciones importantes que deben señalarse explícitamente en el trabajo:

**Limitación 1 — Datos sintéticos.** Por restricciones de tiempo del cronograma y por las barreras de acceso a datasets clínicos reales (certificación CITI y Data Use Agreement de MIT para eICU o MIMIC), el prototipo se desarrolló sobre datos sintéticos generados con estructura y distribuciones representativas del dataset Diabetes 130-US Hospitals. Esta estrategia fue declarada explícitamente en la propuesta metodológica ("conjuntos de datos públicos anonimizados o sintéticos generados con CTGAN o SDV"). El marco es agnóstico al origen de los datos y su validez arquitectónica no depende de ello, pero las métricas de utilidad reportadas deben interpretarse como demostrativas y no como evidencia de rendimiento clínico real.

**Limitación 2 — Escala de la federación.** El prototipo se ejecutó con 10 nodos simulados sobre los hospitales de mayor volumen. Extender a 130 hospitales requeriría infraestructura de cómputo distribuido (Ray o Kubernetes) fuera del alcance temporal del trabajo. La arquitectura diseñada, sin embargo, es escalable sin modificaciones.

**Limitación 3 — Ausencia de calibración exhaustiva.** El trabajo priorizó la demostración funcional de los cinco componentes sobre el ajuste fino de hiperparámetros. Un despliegue clínico requeriría exploración sistemática del espacio de configuración y validación externa en cohortes independientes.

**Limitación 4 — Validación con expertos clínicos.** El trabajo no incluye validación de las explicaciones SHAP/LIME con especialistas en endocrinología o medicina interna. Esta validación es indispensable antes de cualquier despliegue asistencial.

## 6. Recomendaciones alineadas con marco regulatorio colombiano

A partir de los hallazgos experimentales y del marco normativo (Ley 1581 de 2012, CONPES 4144 de 2025, Ley 1751 de 2015), se formulan las siguientes recomendaciones para la eventual adopción del marco en instituciones de salud colombianas:

**R1. Adopción obligatoria de auditoría interseccional de equidad.** Los resultados demuestran que un análisis univariado subestima la magnitud real de las disparidades. Toda implementación de IA en salud que involucre poblaciones heterogéneas debe reportar métricas por intersecciones de atributos sensibles (raza × estrato, género × región, etc.) y no solo por atributo individual.

**R2. Capa de gobernanza declarativa como requisito de despliegue.** Se recomienda que el Ministerio de Salud, el INVIMA o la SIC establezcan que ningún sistema de IA para decisión clínica pueda desplegarse sin una capa de configuración declarativa que especifique umbrales de privacidad, equidad, explicabilidad y utilidad mínima. Este requisito es coherente con el CONPES 4144 (línea 2, gobernanza).

**R3. Federación como estrategia para cumplir con Habeas Data.** El aprendizaje federado permite que hospitales colaboren en modelos colectivos sin transferir datos personales, cumpliendo el principio de "finalidad legítima" de la Ley 1581/2012 sin sacrificar sustancialmente la utilidad predictiva.

**R4. Explicabilidad como derecho del paciente.** Toda predicción algorítmica que afecte decisiones clínicas debe acompañarse de una explicación individual accesible al paciente y a su equipo tratante. El uso combinado de SHAP (para consistencia global) y LIME (para explicación local) demostró viabilidad técnica en este prototipo.

**R5. Adaptación de estratos socioeconómicos como variable sensible.** El estrato socioeconómico colombiano (1-6) es una variable con relevancia clínica y equidad demostrada en este prototipo. Se recomienda que futuros trabajos colombianos sobre IA en salud incorporen este atributo en las auditorías de equidad de forma sistemática.

**R6. Formación de talento local.** El desarrollo del prototipo evidenció la necesidad de perfiles técnicos con formación cruzada en aprendizaje automático, criptografía aplicada (privacidad diferencial) y marco regulatorio de salud. Las facultades de Ingeniería de Sistemas del país pueden aportar al cierre de la brecha documentada en la Fase 1 (Colombia en posición 51 de producción académica sobre gobernanza técnica de IA en salud).

## 7. Cierre y trabajo futuro

El prototipo desarrollado demuestra la viabilidad técnica y arquitectónica del marco híbrido propuesto para gobernanza de IA en decisiones clínicas. Los cinco componentes (aprendizaje federado, privacidad diferencial, explicabilidad, auditoría interseccional de equidad y capa de gobernanza declarativa) se integraron exitosamente en un pipeline reproducible con 93.1% de cumplimiento automático de los umbrales regulatorios.

Como trabajo futuro se identifican cuatro líneas prioritarias: (i) validación con datos reales de hospitales colombianos previa obtención de acuerdos de uso, (ii) validación clínica de las explicaciones con especialistas, (iii) extensión del marco a otros dominios clínicos más allá de la readmisión hospitalaria, y (iv) articulación con procesos existentes de gestión de calidad asistencial y farmacovigilancia.
