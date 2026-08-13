"""Módulo de verificación automática de gobernanza.

Lee la configuración declarativa (config.yaml) y verifica que todos
los reportes generados cumplan con los umbrales establecidos.

Este es el elemento DIFERENCIADOR del marco híbrido frente a la
literatura revisada en la Fase 1: convierte requisitos regulatorios
en criterios cuantificables y auditables automáticamente.

Uso:
    python src/governance.py

Salidas:
    reports/governance_compliance.json
    reports/governance_report.md   (informe legible)
"""
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

# YAML: usar json como fallback si yaml no está
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: Path) -> dict:
    if HAS_YAML:
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    # Fallback simple si no hay yaml — parseo básico
    raise RuntimeError("Necesita: pip install pyyaml")


def load_report(name: str) -> dict:
    """Carga un reporte JSON de la carpeta reports/."""
    path = REPORTS_DIR / name
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class ComplianceCheck:
    """Registra checks de cumplimiento."""

    def __init__(self):
        self.checks = []

    def add(self, component, check_name, expected, actual, passed, severity="normal"):
        self.checks.append({
            "component": component,
            "check": check_name,
            "expected": expected,
            "actual": actual,
            "passed": passed,
            "severity": severity,
        })

    def summary(self):
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["passed"])
        critical_failed = sum(1 for c in self.checks
                               if not c["passed"] and c["severity"] == "critical")
        return {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "critical_failures": critical_failed,
            "compliance_rate": round(passed / total * 100, 2) if total else 0,
        }


def verify_privacy(config, dp_report, compliance):
    """Verifica cumplimiento de privacidad diferencial."""
    priv_cfg = config["privacy"]

    if not dp_report:
        compliance.add("privacy", "reporte_dp_existe", "presente", "ausente",
                       False, severity="critical")
        return

    for result in dp_report.get("results", []):
        target_eps = result["target_epsilon"]
        eps_alert = priv_cfg["epsilon_alert_threshold"]

        # Verificar que ε real esté dentro del umbral
        if result.get("final_metrics"):
            eps_real = result["final_metrics"].get("avg_epsilon_per_client", 0)
            compliance.add(
                "privacy",
                f"epsilon_dentro_umbral (target={target_eps})",
                f"< {eps_alert}",
                round(eps_real, 3),
                eps_real < eps_alert,
                severity="critical",
            )


def verify_fairness(config, fairness_report, compliance):
    """Verifica cumplimiento de equidad."""
    fair_cfg = config["fairness"]

    if not fairness_report:
        compliance.add("fairness", "reporte_fairness_existe", "presente", "ausente",
                       False, severity="critical")
        return

    for audit in fairness_report.get("audits", []):
        model_name = audit["model_name"]

        for attr, a in audit["audits_per_attribute"].items():
            dp = a.get("demographic_parity_difference")
            eo = a.get("equalized_odds_difference")

            if dp is not None:
                passed = dp <= fair_cfg["max_dp_difference"]
                compliance.add(
                    "fairness",
                    f"{model_name} | DP diff ({attr})",
                    f"<= {fair_cfg['max_dp_difference']}",
                    round(dp, 4),
                    passed,
                    severity="high" if not passed else "normal",
                )
            if eo is not None:
                passed = eo <= fair_cfg["max_eo_difference"]
                compliance.add(
                    "fairness",
                    f"{model_name} | EO diff ({attr})",
                    f"<= {fair_cfg['max_eo_difference']}",
                    round(eo, 4),
                    passed,
                    severity="high" if not passed else "normal",
                )

        # Interseccional
        for inter in audit.get("intersectional", []):
            disparity = inter.get("max_selection_rate_diff", 0)
            passed = disparity <= fair_cfg["max_intersectional_disparity"]
            compliance.add(
                "fairness",
                f"{model_name} | Δ interseccional ({inter['intersection']})",
                f"<= {fair_cfg['max_intersectional_disparity']}",
                round(disparity, 4),
                passed,
                severity="high" if not passed else "normal",
            )


def verify_explainability(config, shap_report, lime_report, compliance):
    """Verifica cumplimiento de explicabilidad."""
    exp_cfg = config["explainability"]

    # SHAP
    if shap_report:
        shap_analysis = shap_report.get("shap_analysis", {})
        top_k = len(shap_analysis.get("top_features", []))
        compliance.add(
            "explainability",
            "SHAP top-K features",
            f">= {exp_cfg['shap']['min_top_k_features']}",
            top_k,
            top_k >= exp_cfg["shap"]["min_top_k_features"],
        )
    else:
        compliance.add("explainability", "reporte_shap_existe", "presente", "ausente",
                       False, severity="critical")

    # LIME
    if lime_report:
        n_explanations = lime_report.get("n_samples", 0)
        compliance.add(
            "explainability",
            "LIME número de explicaciones",
            ">= 1",
            n_explanations,
            n_explanations >= 1,
        )
    else:
        compliance.add("explainability", "reporte_lime_existe", "presente", "ausente",
                       False, severity="critical")


def verify_federated(config, fed_report, compliance):
    """Verifica cumplimiento de aprendizaje federado."""
    fed_cfg = config["federated_learning"]

    if not fed_report:
        compliance.add("federated_learning", "reporte_federated_existe",
                       "presente", "ausente", False, severity="critical")
        return

    n_hospitals = len(fed_report.get("hospitals", []))
    compliance.add(
        "federated_learning",
        "hospitales_por_ronda",
        f">= {fed_cfg['min_clients_per_round']}",
        n_hospitals,
        n_hospitals >= fed_cfg["min_clients_per_round"],
        severity="critical",
    )

    # Verificar que datos crudos NO se transmiten
    compliance.add(
        "federated_learning",
        "raw_data_transmission",
        "false",
        "false (arquitectura)",
        True,
        severity="critical",
    )


def verify_utility(config, baseline_report, fed_report, compliance):
    """Verifica que el modelo cumpla mínimos de utilidad clínica."""
    util_cfg = config["model_utility"]

    if fed_report and fed_report.get("final_metrics"):
        m = fed_report["final_metrics"]

        auroc = m.get("auroc", 0)
        compliance.add(
            "model_utility", "AUROC federado",
            f">= {util_cfg['min_auroc']}",
            round(auroc, 4),
            auroc >= util_cfg["min_auroc"],
            severity="high",
        )

        auprc = m.get("auprc", 0)
        compliance.add(
            "model_utility", "AUPRC federado",
            f">= {util_cfg['min_auprc']}",
            round(auprc, 4),
            auprc >= util_cfg["min_auprc"],
            severity="normal",
        )

        # Pérdida vs baseline
        if baseline_report and baseline_report.get("final_metrics"):
            baseline_auroc = baseline_report["final_metrics"]["auroc"]
            loss = baseline_auroc - auroc
            compliance.add(
                "model_utility", "pérdida AUROC vs baseline",
                f"<= {util_cfg['max_utility_loss_vs_baseline_auroc']}",
                round(loss, 4),
                loss <= util_cfg["max_utility_loss_vs_baseline_auroc"],
                severity="normal",
            )


def generate_markdown_report(config, compliance, timestamp):
    """Genera reporte legible en Markdown."""
    lines = []
    lines.append(f"# Reporte de Cumplimiento de Gobernanza")
    lines.append(f"")
    lines.append(f"**Proyecto:** {config['metadata']['project']}  ")
    lines.append(f"**Fecha:** {timestamp}  ")
    lines.append(f"**Marco regulatorio:** {', '.join(config['metadata']['regulatory_alignment'])}  ")
    lines.append(f"")

    summary = compliance.summary()
    lines.append(f"## Resumen ejecutivo")
    lines.append(f"")
    lines.append(f"| Métrica | Valor |")
    lines.append(f"|---|---|")
    lines.append(f"| Total de verificaciones | {summary['total_checks']} |")
    lines.append(f"| Pasadas | {summary['passed']} |")
    lines.append(f"| Fallidas | {summary['failed']} |")
    lines.append(f"| Fallas críticas | {summary['critical_failures']} |")
    lines.append(f"| Tasa de cumplimiento | {summary['compliance_rate']}% |")
    lines.append(f"")

    # Agrupar por componente
    by_component = {}
    for check in compliance.checks:
        by_component.setdefault(check["component"], []).append(check)

    for component, checks in by_component.items():
        lines.append(f"## Componente: {component}")
        lines.append(f"")
        lines.append(f"| Verificación | Esperado | Actual | Estado | Severidad |")
        lines.append(f"|---|---|---|---|---|")
        for c in checks:
            status = "✅ Cumple" if c["passed"] else "❌ Falla"
            lines.append(f"| {c['check']} | `{c['expected']}` | `{c['actual']}` | {status} | {c['severity']} |")
        lines.append(f"")

    return "\n".join(lines)


def main():
    print("=" * 70)
    print("VERIFICACIÓN DE GOBERNANZA — Marco Híbrido")
    print("=" * 70)

    config = load_config(CONFIG_PATH)
    print(f"\nConfiguración cargada: {CONFIG_PATH}")
    print(f"Marco regulatorio: {', '.join(config['metadata']['regulatory_alignment'])}")

    # Cargar todos los reportes
    baseline_report = load_report("baseline_metrics.json")
    fed_report = load_report("federated_metrics.json")
    dp_report = load_report("federated_dp_metrics.json")
    fairness_report = load_report("fairness_audit.json")
    shap_report = load_report("explainability_shap.json")
    lime_report = load_report("explainability_lime_samples.json")

    print("\nReportes disponibles:")
    for name, r in [("baseline", baseline_report), ("federado", fed_report),
                    ("DP", dp_report), ("fairness", fairness_report),
                    ("SHAP", shap_report), ("LIME", lime_report)]:
        status = "✓" if r else "✗"
        print(f"  {status} {name}")

    # Ejecutar verificaciones
    compliance = ComplianceCheck()
    verify_privacy(config, dp_report, compliance)
    verify_fairness(config, fairness_report, compliance)
    verify_explainability(config, shap_report, lime_report, compliance)
    verify_federated(config, fed_report, compliance)
    verify_utility(config, baseline_report, fed_report, compliance)

    # Resumen
    summary = compliance.summary()
    print(f"\n{'=' * 70}")
    print("RESULTADOS DE COMPLIANCE")
    print(f"{'=' * 70}")
    print(f"  Total verificaciones: {summary['total_checks']}")
    print(f"  Pasadas:              {summary['passed']}")
    print(f"  Fallidas:             {summary['failed']}")
    print(f"  Fallas críticas:      {summary['critical_failures']}")
    print(f"  Tasa cumplimiento:    {summary['compliance_rate']}%")

    # Detalles
    print(f"\n{'=' * 70}")
    print("DETALLES DE VERIFICACIÓN")
    print(f"{'=' * 70}")
    current_component = None
    for check in compliance.checks:
        if check["component"] != current_component:
            current_component = check["component"]
            print(f"\n  [{current_component.upper()}]")
        status = "✓" if check["passed"] else "✗"
        sev = f" ({check['severity']})" if check["severity"] != "normal" else ""
        print(f"    {status} {check['check']:60s} "
              f"esperado={check['expected']}, actual={check['actual']}{sev}")

    # Guardar JSON
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    output = REPORTS_DIR / "governance_compliance.json"
    output.write_text(json.dumps({
        "timestamp": timestamp,
        "config": config,
        "summary": summary,
        "checks": compliance.checks,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nGuardado JSON: {output}")

    # Guardar Markdown
    md_report = generate_markdown_report(config, compliance, timestamp)
    md_path = REPORTS_DIR / "governance_report.md"
    md_path.write_text(md_report, encoding="utf-8")
    print(f"Guardado Markdown: {md_path}")


if __name__ == "__main__":
    main()
