"""Build the written report DOCX from generated tables and figures."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
TABLES = REPORTS / "tables"
OUT = REPORTS / "When_ML_Fails_Report.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(8.5)


def style_table(table) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)


def add_table_from_rows(doc: Document, headers, rows, title: str | None = None):
    if title:
        p = doc.add_paragraph()
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(9.5)
    table = doc.add_table(rows=1, cols=len(headers))
    style_table(table)
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        set_cell_text(hdr.cells[i], str(h), bold=True)
        set_cell_shading(hdr.cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], str(value), bold=False)
    return table


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(80, 80, 80)


def add_figure(doc: Document, filename: str, caption: str, width: float = 5.8) -> None:
    path = FIGS / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def metric_fmt(mean, std):
    return f"{mean:.3f} +/- {std:.3f}"


def build() -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.72)
    sec.right_margin = Inches(0.72)

    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)
    styles["Heading 1"].font.name = "Calibri"
    styles["Heading 1"].font.size = Pt(16)
    styles["Heading 1"].font.bold = True
    styles["Heading 2"].font.name = "Calibri"
    styles["Heading 2"].font.size = Pt(12.5)
    styles["Heading 2"].font.bold = True

    # Cover page
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("When Machine Learning Fails")
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor(31, 78, 121)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Diagnosing and Repairing Shortcut Learning in a Non-Linear Model")
    run.bold = True
    run.font.size = Pt(16)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Dataset: UCI Online Shoppers Purchasing Intention (UCI 468)\n").bold = True
    p.add_run("Model family: Random Forest tree-based ensemble\n")
    p.add_run("Main failure mode: shortcut learning / spurious correlation\n")
    p.add_run("Bonus failure mode: class imbalance")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Course: Introduction to Artificial Intelligence and Machine Learning\n")
    p.add_run("Centrale Casablanca - ECC Spring 2026\n")
    p.add_run("Team: [Student 1], [Student 2], [Student 3]\n")
    p.add_run("Date: May 2026")

    doc.add_paragraph("Key result: a Random Forest reaches 0.900 +/- 0.006 accuracy in the normal test setting, but when PageValues is set to zero at inference, purchase recall collapses from 0.525 +/- 0.023 to 0.002 +/- 0.001. Removing PageValues and selecting a recall-oriented threshold gives a corrected model whose purchase recall remains 0.823 +/- 0.046 whether PageValues is present or masked.")

    doc.add_page_break()

    # Section 1
    doc.add_heading("1. Research question and chosen dataset", level=1)
    doc.add_paragraph(
        "Research question. Does a non-linear model trained on the Online Shoppers Purchasing Intention dataset rely on PageValues as a shortcut for the Revenue label, so that its apparently strong in-distribution performance collapses when PageValues is unavailable or unstable at inference time? If yes, can a corrected pipeline that removes PageValues and uses a validation-selected, recall-oriented decision threshold be more robust under the same counterfactual deployment?"
    )
    doc.add_paragraph(
        "This question is falsifiable. The shortcut hypothesis would be contradicted if masking or permuting PageValues produced no substantial degradation, if PageValues were not dominant in the feature diagnostics, or if perturbing unrelated control features caused a similar degradation."
    )
    doc.add_paragraph(
        "The chosen dataset is UCI Online Shoppers Purchasing Intention (UCI 468). The task is binary classification: predict whether a web session ends in a purchase (Revenue=True). The dataset contains 12,330 sessions and 17 predictor features. The target distribution is imbalanced: 10,422 non-purchase sessions and 1,908 purchase sessions, so purchase sessions represent only 15.5 percent of the data. This dataset is well suited to the project because it naturally admits shortcut learning, temporal/month effects, and class imbalance."
    )

    add_table_from_rows(
        doc,
        ["Item", "Value used in the project"],
        [
            ["Task", "Binary classification of purchase intention"],
            ["Target", "Revenue: False=no purchase, True=purchase"],
            ["Instances", "12,330 web sessions"],
            ["Predictors", "17: behavioral counts/durations, analytics metrics, month, traffic and visitor metadata"],
            ["Positive class", "1,908 sessions = 15.5%"],
            ["Negative class", "10,422 sessions = 84.5%"],
            ["Main diagnostic feature", "PageValues, treated as an unstable shortcut candidate"],
            ["Non-linear model", "Random Forest, a tree-based ensemble"],
        ],
        "Table 1. Dataset and modeling setup.",
    )
    add_figure(doc, "fig01_class_distribution.png", "Figure 1. The positive class is rare, which makes aggregate accuracy misleading.", 5.2)
    add_figure(doc, "fig02_pagevalues_by_class.png", "Figure 2. PageValues is far larger in purchase sessions, suggesting a possible shortcut.", 5.4)

    doc.add_paragraph(
        "The framing follows the ML lifecycle studied in class: define the target and objective, inspect the data, choose a model family, fit parameters on the training set, tune decisions on validation data, and evaluate once on held-out test data. Categorical identifiers such as Browser, Region, TrafficType, OperatingSystems, Month, VisitorType and Weekend are one-hot encoded rather than interpreted as ordinal numeric quantities."
    )

    # Section 2
    doc.add_heading("2. Reference model and observed symptom", level=1)
    doc.add_paragraph(
        "Reference model. The reference model is a Random Forest classifier using all available predictors, including PageValues. It is intentionally not class-weighted and uses the standard 0.5 decision threshold. Categorical features are one-hot encoded, and numerical features are passed through unchanged. The experiment is repeated over five fixed random seeds with a stratified train/validation/test protocol."
    )
    doc.add_paragraph(
        "Observed symptom. In the normal test setting the reference model appears strong: accuracy is 0.900 +/- 0.006, PR-AUC is 0.725 +/- 0.024, and purchase recall is 0.525 +/- 0.023. However, when PageValues is set to zero at inference time, accuracy remains deceptively high at 0.845 +/- 0.000 because most sessions are non-purchases, while purchase recall collapses to 0.002 +/- 0.001. This is a catastrophic failure for the business-relevant class: almost every purchasing session is missed."
    )

    comp = pd.read_csv(TABLES / "main_comparison_for_report.csv")
    label_map = {
        "Broken\nnormal": "Broken RF, normal",
        "Broken\nPageValues=0": "Broken RF, PageValues=0",
        "Broken\npermute PageValues": "Broken RF, permute PageValues",
        "Broken\npermute Weekend": "Broken RF, permute Weekend",
        "Corrected\nnormal": "Corrected RF, normal",
        "Corrected\nPageValues=0": "Corrected RF, PageValues=0",
    }
    rows = []
    for _, r in comp.iterrows():
        rows.append([
            label_map.get(r["label"], r["label"]),
            metric_fmt(r["accuracy_mean"], r["accuracy_std"]),
            metric_fmt(r["recall_mean"], r["recall_std"]),
            metric_fmt(r["f2_mean"], r["f2_std"]),
            metric_fmt(r["pr_auc_mean"], r["pr_auc_std"]),
        ])
    add_table_from_rows(doc, ["Pipeline / scenario", "Accuracy", "Purchase recall", "F2", "PR-AUC"], rows, "Table 2. Main results, mean +/- std over five random seeds.")

    add_figure(doc, "fig06_cm_broken_normal.png", "Figure 3. Normal test: the broken model detects some purchases, but already misses many of them.", 4.5)
    add_figure(doc, "fig07_cm_broken_masked.png", "Figure 4. Counterfactual deployment: once PageValues is masked, the broken model almost never predicts purchase.", 4.5)

    # Keep the importance table and its figure together on a fresh page.
    doc.add_page_break()
    imp = pd.read_csv(TABLES / "broken_grouped_gini_importance_seed4.csv").head(6)
    rows = [[r["feature"], f"{r['gini_importance']:.3f}"] for _, r in imp.iterrows()]
    add_table_from_rows(doc, ["Grouped feature", "Random Forest impurity importance"], rows, "Table 3. Top grouped feature importances in the broken model, seed 4.")
    add_figure(doc, "fig09_grouped_feature_importance.png", "Figure 5. PageValues is the dominant grouped feature in the broken model.", 5.7)

    # Section 3
    doc.add_heading("3. Causal hypothesis and controlled experiment", level=1)
    doc.add_paragraph(
        "Causal hypothesis. PageValues acts as a shortcut: the model is not only learning general browsing behavior but also exploiting an analytics-derived feature that is strongly associated with the outcome. If this feature is unavailable, delayed, recomputed differently, or shifted in production, the learned decision rule is no longer valid."
    )
    doc.add_paragraph(
        "Controlled test. The experimental control is the normal held-out test set. The treatment is a test-time intervention on PageValues while keeping the training data, trained model, labels and all other features fixed. Two interventions are used: setting PageValues to zero and randomly permuting PageValues across test rows. A negative control permutes Weekend, a weak contextual feature that should not carry the same shortcut. A second contextual control permutes Month, because the project statement explicitly suggests month-based shortcuts for this dataset; the effect is small compared with PageValues."
    )
    doc.add_paragraph(
        "This design isolates the suspected cause. If the failure were caused only by random seed variability or by a generic sensitivity to perturbation, then permuting Weekend or Month would cause a comparable collapse. That is not observed. PageValues perturbation is the only treatment that drives recall close to zero under the default decision rule."
    )
    add_figure(doc, "fig04_recall_shortcut_failure.png", "Figure 6. The PageValues intervention causes a collapse in purchase recall; the Weekend control does not.", 6.2)
    doc.add_paragraph(
        "The PageValues=0 intervention is more severe than permutation, but both point in the same direction. With PageValues permuted, purchase recall drops from 0.525 +/- 0.023 to 0.121 +/- 0.012 and PR-AUC drops from 0.725 +/- 0.024 to 0.218 +/- 0.006. With PageValues set to zero, recall is only 0.002 +/- 0.001. By contrast, permuting Weekend leaves recall approximately unchanged at 0.522 +/- 0.022. The controlled experiment therefore supports the shortcut hypothesis."
    )

    # Section 4
    doc.add_heading("4. Proposed correction and evaluation", level=1)
    doc.add_paragraph(
        "Correction. The corrected pipeline attacks the identified cause rather than only masking the symptom. It removes PageValues from the feature set, so the model cannot rely on the unstable shortcut. Because removing the shortcut makes the class imbalance more visible, the corrected Random Forest uses balanced_subsample class weighting, a shallower hypothesis space (max_depth=10, min_samples_leaf=10), and a decision threshold selected on the validation set to maximize F2. F2 is used because missed purchases are treated as more costly than false purchase alerts."
    )
    doc.add_paragraph(
        "Evaluation. The corrected model is not designed to win aggregate accuracy. It is designed to remain usable when the shortcut breaks. Under the same PageValues=0 counterfactual, corrected purchase recall is 0.823 +/- 0.046 and F2 is 0.577 +/- 0.010. The same values are obtained in the normal and masked settings because PageValues is not used. This invariance is the central repair: the corrected model is less accurate overall, but it no longer collapses under the failure mode that the experiment exposed."
    )
    add_figure(doc, "fig05_before_after_metrics.png", "Figure 7. The corrected model sacrifices aggregate accuracy but preserves recall and F2 under the PageValues counterfactual.", 6.1)
    add_figure(doc, "fig08_cm_corrected_masked.png", "Figure 8. Corrected model under PageValues masking: many false positives remain, but purchase detection no longer collapses.", 4.5)

    doc.add_paragraph(
        "Interpreting the trade-off. The corrected PR-AUC is lower than the broken model's normal PR-AUC because PageValues is genuinely predictive in the static dataset. The purpose of the correction is not to claim that PageValues is useless; it is to avoid a fragile deployment assumption. If a production system can prove that PageValues is available, stable and not label-leaking at the required prediction time, then the business might keep it. If not, the robust model is the safer choice."
    )

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run("Brief bonus investigation: class imbalance. ").bold = True
    p.add_run(
        "The second failure mode is treated briefly. The positive class is artificially downsampled in the training data to 15%, 10%, 5% and 2%, while the test set is unchanged. The unweighted Random Forest with a 0.5 threshold collapses toward the majority class as imbalance becomes severe: purchase recall falls from 0.500 +/- 0.007 at 15% positives to 0.031 +/- 0.015 at 2% positives. The weighted, stable model with a validation-selected F2 threshold remains much more recall-oriented, with 0.818 +/- 0.106 recall at 2% positives. This supports the course warning that high accuracy can hide rare-class failure."
    )
    add_figure(doc, "fig10_bonus_imbalance_recall.png", "Figure 9. Bonus stress test: unweighted recall collapses as the positive class becomes rarer.", 6.0)

    # Section 5
    doc.add_heading("5. Threats to validity", level=1)
    threats = [
        ("Random variability", "The main experiment uses five seeds and reports standard deviations, but more seeds would improve precision. The main conclusion is stable because the PageValues collapse is orders of magnitude larger than the seed-to-seed variation."),
        ("Test-set size", "Each test split has about 2,466 sessions and about 382 positive sessions. This is enough to see the collapse, but confidence intervals would be preferable for production decisions."),
        ("Counterfactual realism", "Setting PageValues to zero is a deliberately harsh deployment simulation. It models a feature being unavailable or delayed, not every possible real-world shift. The permutation test partly addresses this by using a less extreme perturbation."),
        ("Feature semantics", "The interpretation that PageValues is unstable depends on when the feature is computed in a real e-commerce system. If PageValues is available before the decision and is stable across time, removing it may be unnecessarily conservative."),
        ("Confounding", "The corrected model changes several things at once: it removes PageValues, adds class weighting, regularizes tree complexity and changes the threshold. The invariance to PageValues specifically comes from feature removal, while the recall improvement also depends on weighting and threshold selection."),
        ("Feature importance bias", "Impurity-based Random Forest importances can be biased toward continuous features. That is why the report also uses controlled masking and permutation, which are stronger evidence than importance alone."),
        ("Generalization beyond this dataset", "The conclusion is dataset-specific. The broader lesson is not that PageValues is always bad, but that analytics features with downstream semantics must be stress-tested before deployment."),
        ("Data leakage", "All preprocessing is fitted inside scikit-learn pipelines on the training split only. The test set is not used for threshold selection. The remaining leakage risk is semantic: whether PageValues itself encodes information that would not be available at prediction time."),
    ]
    for name, text in threats:
        p = doc.add_paragraph(style=None)
        p.style = doc.styles["Normal"]
        p.add_run(f"{name}. ").bold = True
        p.add_run(text)

    # Section 6
    doc.add_heading("6. Conclusion and what you learned", level=1)
    doc.add_paragraph(
        "The project forced a non-linear model to fail in a controlled way. The reference Random Forest looks excellent under a random test split, but the controlled PageValues intervention reveals a catastrophic shortcut: the model stops detecting purchases when the shortcut is unavailable. The corrected model removes the shortcut and uses a decision rule aligned with the rare purchase class. It is less impressive on aggregate accuracy, but it is more robust to the specific failure mode under investigation."
    )
    doc.add_paragraph(
        "The main lesson is that a high benchmark score is not an explanation. A model can be accurate for the wrong reason. Debugging machine learning systems requires a precise research question, a falsifiable causal hypothesis, a control condition, a targeted correction, and a self-critical validity analysis. This is exactly the difference between simply training a model and understanding why it can be wrong."
    )
    doc.add_paragraph(
        "References used: Sakar, C. & Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, DOI 10.24432/C5F88Q; Sakar et al. (2019), Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks; ECC Spring 2026 course lectures on ML lifecycle, feature engineering, train/validation/test evaluation, non-linear models and ensemble learning; ECC Spring 2026 mini-project brief, When Machine Learning Fails."
    )

    # Footer with page number placeholder cannot be easily inserted without fields; keep clean.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
