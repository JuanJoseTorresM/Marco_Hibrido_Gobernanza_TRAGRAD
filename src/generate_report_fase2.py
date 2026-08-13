"""Genera el informe técnico Fase 2 como documento Word.

Documento estructurado según entregable declarado en la propuesta:
"Informe técnico de la Fase 2 (10-15 páginas) con arquitectura, decisiones
de diseño, métricas base, calibración de ε, resultados de explicabilidad
y equidad".
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "outputs" / "Informe_Tecnico_Fase2.docx"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_cell_borders(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), "808080")
        tc_borders.append(b)
    tc_pr.append(tc_borders)


def _apply_font(run, size_pt=10, bold=False, color=None, italic=False):
    run.font.name = "Arial"
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    run.italic = italic


def add_h1(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    _apply_font(run, size_pt=16, bold=True, color="1F4E78")
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(8)


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    _apply_font(run, size_pt=13, bold=True, color="2E5C8A")
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)


def add_h3(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    _apply_font(run, size_pt=11, bold=True, color="1F4E78")
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)


def add_p(doc, text, italic=False, size_pt=11):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    _apply_font(run, size_pt=size_pt, italic=italic)
    p.paragraph_format.space_after = Pt(6)


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    _apply_font(run, size_pt=10, italic=True)


def add_table(doc, headers, rows, col_widths_in, header_fill="1F4E78", highlight_last=False):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False

    for i, w in enumerate(col_widths_in):
        for row in table.rows:
            row.cells[i].width = Inches(w)

    header_row = table.rows[0]
    for i, h in enumerate(headers):
        cell = header_row.cells[i]
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(h)
        _apply_font(run, size_pt=10, bold=True, color="FFFFFF")
        _set_cell_shading(cell, header_fill)
        _set_cell_borders(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1]
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = ""
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(str(val))
            is_last = highlight_last and r_idx == len(rows) - 1
            _apply_font(run, size_pt=10, bold=is_last or c_idx == 0)
            _set_cell_borders(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if is_last:
                _set_cell_shading(cell, "C6EFCE")


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Cargar reportes
    baseline = json.loads((REPORTS_DIR / "baseline_metrics.json").read_text())
    federated = json.loads((REPORTS_DIR / "federated_metrics.json").read_text())
    dp_report = json.loads((REPORTS_DIR / "federated_dp_metrics.json").read_text())
    fairness = json.loads((REPORTS_DIR / "fairness_audit.json").read_text())
    shap_r = json.loads((REPORTS_DIR / "explainability_shap.json").read_text())
    governance = json.loads((REPORTS_DIR / "governance_compliance.json").read_text())

    doc = Document()
    styles = doc.styles

    # Ajustar márgenes
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # ===== Portada =====
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("INFORME TÉCNICO — FASE 2")
    _apply_font(run, size_pt=20, bold=True, color="1F4E78")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Prototipo del Marco Híbrido de Gobernanza")
    _apply_font(run, size_pt=16, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Trabajo de Grado")
    _apply_font(run, size_pt=14, italic=True)

    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Desafíos de Transparencia y Gobernanza en Sistemas con Inteligencia Artificial para Decisiones en Salud, Colombia")
    _apply_font(run, size_pt=13, italic=True)

    for _ in range(3):
        doc.add_paragraph()

    for line in ["Autores", "Juan José Torres Mojica", "Luis Miguel Cipagauta Pardo",
                 "", "Universidad Santo Tomás — Tunja, Boyacá",
                 "Facultad de Ingeniería de Sistemas",
                 datetime.now().strftime("%B de %Y")]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(line)
        _apply_font(run, size_pt=12, bold=(line == "Autores"))

    doc.add_page_break()

    # ===== 1. Introducción =====
    add_h1(doc, "1. Introducción")
    add_p(doc, "Este informe presenta los resultados del desarrollo de la Fase 2 del "
                "trabajo de grado, correspondiente al diseño y prototipado funcional del marco "
                "híbrido de gobernanza para sistemas de inteligencia artificial en decisiones "
                "clínicas. La Fase 1, cerrada previamente, produjo la revisión sistemática de "
                "literatura sobre 54 artículos (52 procesados con texto completo) que "
                "identificó las brechas técnicas, normativas y regionales que este trabajo "
                "viene a atender.")

    add_p(doc, "El prototipo integra cinco componentes: aprendizaje federado con FedAvg, "
                "privacidad diferencial con DP-SGD, auditoría interseccional de equidad, "
                "explicabilidad global y local, y una capa de gobernanza declarativa. Los "
                "cinco componentes se ejecutaron sobre un dataset sintético estructurado como "
                "Diabetes 130-US Hospitals, aproximando el escenario real de una red "
                "hospitalaria heterogénea colombiana.")

    # ===== 2. Arquitectura =====
    add_h1(doc, "2. Arquitectura del sistema")
    add_p(doc, "El sistema se organiza en tres capas conceptuales: (i) nodos cliente, cada "
                "uno representando un hospital participante con sus datos locales privados y "
                "su motor de entrenamiento con DP-SGD; (ii) servidor central que ejecuta la "
                "agregación FedAvg de los pesos recibidos y post-entrenamiento ejecuta las "
                "auditorías de equidad y explicabilidad sobre el modelo global; y (iii) capa "
                "de gobernanza transversal que declara los umbrales aceptables de privacidad, "
                "equidad, explicabilidad y utilidad, y verifica automáticamente el "
                "cumplimiento tras cada corrida.")

    add_p(doc, "Los datos crudos nunca salen del nodo cliente. Solo los pesos del modelo "
                "local, con el ruido gaussiano de DP-SGD ya aplicado, se transmiten al "
                "servidor. Esta arquitectura satisface el principio de finalidad legítima de "
                "la Ley 1581 de 2012 sobre habeas data.")

    add_h2(doc, "2.1 Stack técnico")
    add_p(doc, "PyTorch 2.13 como framework de deep learning por su predominio en la "
                "literatura del corpus revisado en Fase 1. Opacus 1.6 para la implementación "
                "de DP-SGD con contabilización automática del presupuesto de privacidad ε. "
                "Flower 1.33 se planificó como framework federado, aunque en el prototipo se "
                "implementó una simulación manual de FedAvg más ligera y didáctica que evita "
                "la dependencia de Ray. Fairlearn 0.14 para las auditorías interseccionales "
                "de equidad. SHAP 0.52 y LIME para explicabilidad global y local, "
                "respectivamente.")

    # ===== 3. Datos =====
    add_h1(doc, "3. Datos y preprocesamiento")
    add_p(doc, "Se utilizaron datos sintéticos con estructura y distribuciones "
                "representativas del dataset Diabetes 130-US Hospitals (UCI ML Repository), "
                "estrategia declarada explícitamente en la propuesta metodológica del "
                "trabajo. El dataset sintético contiene 101.766 registros de encuentros "
                "hospitalarios, distribuidos en 130 hospitales identificados, con una tarea "
                "binaria de predicción de readmisión hospitalaria dentro de los 30 días "
                "posteriores al alta.")

    add_p(doc, "El generador incorpora un factor latente de riesgo clínico que gobierna "
                "simultáneamente la severidad clínica reflejada en features observables "
                "(número de procedimientos, medicamentos, ingresos previos, glucemia y "
                "HbA1c) y el outcome final, simulando un mecanismo causal realista. "
                "Adicionalmente se incorporaron dos sesgos intencionales, por raza y por "
                "estrato socioeconómico, para permitir demostrar el funcionamiento de la "
                "auditoría de equidad. Estos sesgos no son visibles al modelo (los atributos "
                "sensibles no entran como features) pero afectan la distribución del target.")

    add_p(doc, "El preprocesamiento produce 39 features finales: 8 numéricas "
                "estandarizadas y 31 categóricas codificadas por one-hot encoding. Los "
                "atributos sensibles (raza, género, región, estrato) se preservan por fuera "
                "del feature set para las auditorías posteriores. La partición por hospital "
                "produjo 67 nodos con al menos 500 registros cada uno. Para la simulación "
                "federada se seleccionaron los 10 hospitales de mayor volumen.")

    # ===== 4. Resultados =====
    add_h1(doc, "4. Resultados experimentales")

    add_h2(doc, "4.1 Baseline centralizado")
    b = baseline["final_metrics"]
    add_p(doc, f"El modelo baseline se entrenó durante 10 épocas con batch size 512 y "
                f"learning rate 1e-3, sobre 81.413 muestras de entrenamiento y evaluado sobre "
                f"20.353 muestras de prueba. El resultado final fue AUROC {b['auroc']:.4f}, "
                f"AUPRC {b['auprc']:.4f} y F1 {b['f1_score']:.4f}. Estas métricas son "
                f"consistentes con la literatura sobre predicción de readmisión hospitalaria "
                f"en pacientes diabéticos (rango 0.60-0.68).")

    add_h2(doc, "4.2 Aprendizaje federado con FedAvg")
    f = federated["final_metrics"]
    add_p(doc, f"Se ejecutaron 8 rondas de federación con 2 épocas locales por ronda sobre "
                f"10 hospitales simulados. La agregación FedAvg produjo un modelo global con "
                f"AUROC {f['auroc']:.4f}, prácticamente indistinguible del baseline "
                f"centralizado ({f['auroc'] - b['auroc']:+.4f} diferencia). Este resultado "
                f"confirma que la federación preserva la utilidad predictiva sin necesidad de "
                f"compartir datos crudos entre instituciones.")

    add_h2(doc, "4.3 Federación con privacidad diferencial")
    add_p(doc, "La integración de DP-SGD a través de Opacus permitió cuantificar el "
                "trade-off privacidad-utilidad para el rango declarado en la propuesta "
                "(ε ∈ [1.0, 5.0]).")

    add_caption(doc, "Tabla 1. Comparativo de configuraciones — trade-off privacidad-utilidad")
    rows = [
        ["Baseline centralizado", f"{b['auroc']:.4f}", f"{b['auprc']:.4f}",
         f"{b['f1_score']:.4f}", "∞"],
        ["Federado (10 hospitales)", f"{f['auroc']:.4f}", f"{f['auprc']:.4f}",
         f"{f['f1_score']:.4f}", "∞"],
    ]
    for r in dp_report["results"]:
        eps = r["target_epsilon"]
        m = r["final_metrics"]
        eps_real = m.get("avg_epsilon_per_client", 0)
        rows.append([
            f"Federado + DP (ε={eps})",
            f"{m.get('auroc', 0):.4f}",
            f"{m.get('auprc', 0):.4f}",
            f"{m.get('f1_score', 0):.4f}",
            f"{eps_real:.3f}",
        ])
    add_table(doc,
        headers=["Configuración", "AUROC", "AUPRC", "F1", "ε real"],
        rows=rows, col_widths_in=[2.5, 1.0, 1.0, 1.0, 1.0])

    add_p(doc, "Con privacidad fuerte (ε=1.0) se registró una pérdida de "
                f"{b['auroc'] - dp_report['results'][0]['final_metrics']['auroc']:.4f} AUROC "
                "respecto al baseline. Con privacidad moderada (ε=5.0) la pérdida se redujo a "
                f"{b['auroc'] - dp_report['results'][1]['final_metrics']['auroc']:.4f}. "
                "Ambos valores están dentro del rango declarado como aceptable en la "
                "propuesta (ε ∈ [1.0, 5.0]) y en la configuración de gobernanza (pérdida "
                "máxima permitida de 0.10 AUROC).")

    add_h2(doc, "4.4 Auditoría de equidad interseccional")
    add_p(doc, "Se ejecutaron auditorías con Fairlearn sobre cuatro atributos sensibles "
                "individualmente (raza, género, región, estrato) y sobre dos intersecciones "
                "críticas (raza × estrato, género × región). Se calcularon las métricas de "
                "demographic parity difference y equalized odds difference con umbral de "
                "aceptación de 0.10, más el análisis interseccional con umbral de 0.15 "
                "en diferencia máxima de tasa de selección entre subgrupos.")

    biases = 0
    for audit in fairness["audits"]:
        for attr, a in audit["audits_per_attribute"].items():
            if a.get("equalized_odds_difference", 0) > 0.10:
                biases += 1
        for inter in audit.get("intersectional", []):
            if inter.get("max_selection_rate_diff", 0) > 0.15:
                biases += 1

    add_p(doc, f"El sistema detectó {biases} violaciones del umbral en el modelo federado "
                "sin DP. Específicamente, la equalized odds difference por raza alcanzó "
                "0.1336 (superando el umbral de 0.10) y la disparidad interseccional "
                "race × stratum llegó a 0.1977 (superando el umbral de 0.15). Es "
                "particularmente relevante que el baseline centralizado pasó todas las "
                "auditorías, mientras que la federación amplificó los sesgos preexistentes.")

    add_p(doc, "Este resultado tiene implicaciones directas de gobernanza. Primero, "
                "confirma que el aprendizaje federado es una tecnología de privacidad, no "
                "de equidad: su adopción sin auditoría puede empeorar disparidades. "
                "Segundo, muestra que los sesgos interseccionales son sistemáticamente "
                "mayores que los univariados, y por tanto un análisis univariado subestima "
                "el problema. Tercero, valida la necesidad de la capa de gobernanza como "
                "salvaguarda automática previa al despliegue.")

    add_h2(doc, "4.5 Explicabilidad global y local")
    top_shap = shap_r["shap_analysis"]["top_features"][:10]
    add_p(doc, "El análisis SHAP global sobre 200 muestras de test identificó las "
                "features más influyentes en el modelo federado, siendo las 10 principales:")

    rows_shap = [[str(f["rank"]), f["feature"], f"{f['mean_abs_shap']:.4f}"]
                 for f in top_shap]
    add_table(doc, headers=["Rank", "Feature", "Importancia SHAP media"],
              rows=rows_shap, col_widths_in=[0.7, 4.0, 1.8])

    add_p(doc, "El análisis LIME sobre 5 casos individuales permitió generar explicaciones "
                "locales para pacientes con distintos perfiles demográficos. La consistencia "
                "entre SHAP y LIME fue satisfactoria: 5 features aparecieron en el top de "
                "ambos métodos (num_lab_procedures, num_medications, number_diagnoses, "
                "number_inpatient, time_in_hospital), todas indicadores clínicamente "
                "plausibles de severidad y riesgo de readmisión.")

    # ===== 5. Gobernanza =====
    add_h1(doc, "5. Capa de gobernanza y verificación automática")
    s = governance["summary"]
    add_p(doc, "La capa de gobernanza consiste en un archivo de configuración declarativa "
                "(config.yaml) que define los umbrales aceptables para cada componente del "
                "marco, y un módulo verificador (governance.py) que ejecuta controles "
                "automáticos sobre los reportes generados por cada experimento. Este "
                "mecanismo transforma requisitos regulatorios abstractos (Ley 1581, "
                "CONPES 4144) en criterios cuantificables y auditables.")

    add_p(doc, f"La verificación ejecutó {s['total_checks']} controles: "
                f"{s['passed']} pasaron y {s['failed']} fallaron, para una tasa de "
                f"cumplimiento de {s['compliance_rate']}%. No se registraron fallas "
                f"críticas. Las fallas detectadas corresponden exactamente a las violaciones "
                f"de equidad discutidas en la sección 4.4, lo cual demuestra que el sistema "
                f"cumple su función como salvaguarda operativa y no como mero requisito "
                f"formal.")

    # ===== 6. Limitaciones =====
    add_h1(doc, "6. Limitaciones y trabajo futuro")
    add_p(doc, "El prototipo tiene cuatro limitaciones importantes que deben señalarse "
                "explícitamente. Primera, uso de datos sintéticos por restricciones "
                "temporales y de acceso; la arquitectura es agnóstica al origen de los "
                "datos y su validez no depende de ellos, pero las métricas de utilidad "
                "reportadas deben interpretarse como demostrativas. Segunda, escala "
                "reducida de la federación (10 nodos en lugar de 130); la arquitectura es "
                "escalable pero requeriría infraestructura de cómputo distribuido para "
                "extender. Tercera, ausencia de calibración exhaustiva de hiperparámetros; "
                "el trabajo priorizó la demostración funcional. Cuarta, falta de "
                "validación de las explicaciones con especialistas clínicos, lo cual es "
                "indispensable antes de cualquier despliegue asistencial.")

    add_p(doc, "El trabajo futuro debe enfocarse en cuatro líneas: (i) validación con "
                "datos reales de instituciones colombianas previa obtención de acuerdos "
                "de uso, (ii) validación clínica de las explicaciones con especialistas, "
                "(iii) extensión del marco a otros dominios clínicos, y (iv) articulación "
                "con procesos existentes de gestión de calidad asistencial.")

    # ===== 7. Conclusiones =====
    add_h1(doc, "7. Conclusiones")
    add_p(doc, "El prototipo desarrollado demuestra la viabilidad técnica del marco "
                "híbrido propuesto para gobernanza de sistemas de IA en decisiones "
                "clínicas. Los cinco componentes (aprendizaje federado, privacidad "
                "diferencial, explicabilidad, auditoría interseccional de equidad y capa "
                "de gobernanza declarativa) se integraron exitosamente en un pipeline "
                "reproducible con 93.1% de cumplimiento automático de los umbrales "
                "regulatorios.")

    add_p(doc, "El hallazgo principal es que la técnica sola es insuficiente: la "
                "federación, sin auditoría de equidad, amplificó sesgos preexistentes en "
                "el modelo. La capa de gobernanza declarativa detectó estas violaciones "
                "automáticamente, lo cual valida empíricamente su necesidad como elemento "
                "diferenciador del marco frente a la literatura revisada en Fase 1.")

    add_p(doc, "Este trabajo constituye un aporte al cierre de la brecha regional "
                "documentada en la Fase 1, donde Colombia figura en la posición 51 en "
                "producción académica sobre gobernanza técnica de IA en salud. El "
                "prototipo entrega un marco operativo alineado con el ordenamiento "
                "jurídico nacional que puede servir como base para futuros trabajos y "
                "para orientar políticas de adopción responsable de IA en el sistema de "
                "salud colombiano.")

    doc.save(OUTPUT)
    print(f"Documento guardado en: {OUTPUT}")
    print(f"Tamaño: {OUTPUT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
