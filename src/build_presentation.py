"""
Builds the 5-Slide Executive Hackathon Presentation (PPTX) adhering strictly
to the Interdisciplinary Datathon 2026 Booklet format ("MAXIMUM FIVE SLIDES"):
  Slide 1: Domain, Problem Statement, Stakeholder & Objectives
  Slide 2: Dataset Source, Multi-Folder Reconciliation, Quality Checks & Preprocessing
  Slide 3: EDA Charts & Three Important Observations
  Slide 4: Methodology, Baseline/Models, Evaluation Metrics & Results
  Slide 5: Recommendations, Ethical Safeguards, Limitations, Dashboard & Future Scope
"""
from __future__ import annotations

import json
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from config import DATA_DIR, DELIVERABLES_DIR, FIGURES_DIR, MODELS_DIR

NAVY = RGBColor(20, 54, 93)
BLUE = RGBColor(31, 78, 120)
TEAL = RGBColor(27, 153, 139)
CORAL = RGBColor(217, 79, 79)
AMBER = RGBColor(232, 153, 35)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(244, 247, 251)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title_text: str, subtitle_text: str, slide_num: int):
    # Top navy band
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(11.3), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title_text
    p0.font.size = Pt(22)
    p0.font.bold = True
    p0.font.color.rgb = WHITE

    p1 = tf.add_paragraph()
    p1.text = subtitle_text
    p1.font.size = Pt(11.5)
    p1.font.color.rgb = RGBColor(203, 213, 225)

    # Slide pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.95), Inches(0.28), Inches(0.95), Inches(0.45))
    pill.fill.solid()
    pill.fill.fore_color.rgb = TEAL
    pill.line.fill.background()
    ptf = pill.text_frame
    ptf.paragraphs[0].text = f"Slide {slide_num}/5"
    ptf.paragraphs[0].alignment = PP_ALIGN.CENTER
    ptf.paragraphs[0].font.size = Pt(11)
    ptf.paragraphs[0].font.bold = True
    ptf.paragraphs[0].font.color.rgb = WHITE


def add_card(slide, left, top, width, height, title: str, bullets: list[str], accent=BLUE, title_size=13, body_size=11):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(226, 232, 240)
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.14), Inches(width - 0.32), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(body_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(4)


def build_presentation() -> str:
    audit = json.loads((DATA_DIR / "data_audit_summary.json").read_text(encoding="utf-8"))
    modeling_res = json.loads((MODELS_DIR / "modeling_results.json").read_text(encoding="utf-8"))
    interp_res = json.loads((MODELS_DIR / "interpretability_fairness_report.json").read_text(encoding="utf-8"))
    model_tbl = pd.read_csv(MODELS_DIR / "model_comparison_table.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # --- SLIDE 1 ---
    s1 = prs.slides.add_slide(blank_layout)
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = LIGHT_BG
    add_header(
        s1,
        "Employee Attrition & Workforce Retention Insights",
        "Interdisciplinary Data Science Datathon 2026  •  Domain F: Human Resources",
        1,
    )
    add_card(
        s1, 0.45, 1.3, 6.1, 2.7,
        "Problem Statement & Stakeholder",
        [
            "Organizations lose institutional knowledge, productivity, and replacement budget when high-potential employees depart unexpectedly.",
            "Primary Stakeholders: CHRO, HR People Analytics, Department Heads, and Workforce Planning Teams.",
            "Core Mission: Quantify attrition drivers across roles, tenure, workload, and pay — and design proactive, organization-level retention programs.",
        ],
        accent=CORAL,
    )
    add_card(
        s1, 6.78, 1.3, 6.1, 2.7,
        "Project Objectives",
        [
            "Measure & test statistical significance of attrition patterns across roles, departments, overtime, and tenure cohorts.",
            "Build a strictly zero-leakage, high-accuracy ML benchmark comparing baseline linear, tree ensembles, and meta-ensembles.",
            "Audit model interpretability (SHAP / Odds Ratios) and algorithmic fairness (Gender & Age parity via Reweighing).",
            "Deliver an interactive HR analytics dashboard + actionable aggregate interventions.",
        ],
        accent=BLUE,
    )
    champ = modeling_res["champion_model"]
    champ_cv = modeling_res["cv_results"][champ]
    c_test = modeling_res["test_results"][champ]["at_oof_f1_opt"]
    c_test_50 = modeling_res["test_results"][champ]["at_0_50"]
    roi = modeling_res["roi_simulation"]
    fr_g = interp_res["fairness_and_reweighing_audit"]["gender_audit"]
    fr_a = interp_res["fairness_and_reweighing_audit"]["age_group_audit"]
    n_eng = modeling_res["split_summary"]["engineered_encoded_feature_count"]
    n_models = len(model_tbl)

    add_card(
        s1, 0.45, 4.25, 12.43, 2.85,
        "Key Headline Impact & Ethical Boundary",
        [
            "Data Rigor: Reconciled both workspace dataset archives (1,470 rows × 35 features, SHA-256 identical) preventing 1,470 duplicate rows; validated BayesianRidge MICE imputation (R² = 0.888 on Income).",
            f"Modeling Result: {champ} + Feature Engineering achieved {champ_cv['cv_roc_auc_mean']:.4f} CV ROC-AUC ({champ_cv['cv_pr_auc_mean']:.4f} PR-AUC) and {c_test['roc_auc']:.4f} Test ROC-AUC ({c_test['pr_auc']:.4f} PR-AUC = {c_test['pr_auc']/0.16:.1f}× lift; {c_test_50['accuracy']*100:.2f}% Acc @ t=0.50).",
            f"Estimated Business Impact: Proactive supportive outreach reaches {roi['true_positives_reached']}/{roi['actual_leavers_in_test']} test leavers, yielding ~${roi['net_estimated_savings_on_test_cohort_usd']:,.0f} net savings (~${roi['annualized_org_scale_savings_usd']:,.0f} annualized).",
            "MANDATORY ETHICS GUARDRAIL: Synthetic benchmark only; predictions MUST NEVER be used for individual punitive profiling, firing, or promotion denial.",
        ],
        accent=TEAL,
    )

    # --- SLIDE 2 ---
    s2 = prs.slides.add_slide(blank_layout)
    s2.background.fill.solid()
    s2.background.fill.fore_color.rgb = LIGHT_BG
    add_header(
        s2,
        "Dataset Provenance, Quality Checks & Zero-Leakage Preprocessing",
        "Reconciling Kaggle & IBM AIF360 Sources • Synthetic Benchmark Verification • Leakage-Free Feature Engineering",
        2,
    )
    add_card(
        s2, 0.45, 1.3, 6.1, 2.8,
        "1. Multi-Folder Source & Synthetic Provenance",
        [
            "Sources: archive/WA_Fn-UseC_-HR-Employee-Attrition.csv & employee-attrition-aif360-master/data/emp_attrition.csv.",
            "Verification: Exact SHA-256 checksum match (a5c31e38...7659); deduplication prevented 1,470 duplicate rows.",
            "Nature & License: Fictional/synthetic IBM data-scientist benchmark (1,470 records × 35 cols, ODbL v1.0 / DbCL v1.0) — NOT real IBM staff.",
            "Target Imbalance: 1,233 Retained (83.88%) vs 237 Attrited (16.12%) — 5.20 : 1 class imbalance.",
        ],
        accent=BLUE,
    )
    add_card(
        s2, 6.78, 1.3, 6.1, 2.8,
        "2. Data Quality & Caution-Field Audit",
        [
            "0 Missing Values across 51,450 cells; 0 exact row duplicates; 0 duplicate EmployeeNumbers.",
            "Dropped 3 zero-variance constants (EmployeeCount=1, Over18='Y', StandardHours=80) + arbitrary ID (EmployeeNumber 1..2068).",
            "Domain Invariants Passed: 0 violations (YearsAtCompany <= TotalWorkingYears, Age - WorkingYears >= 14).",
            "Caution Note: PerformanceRating only takes values 3 & 4 (1 & 2 absent); Gender/Age protected for fairness audits only.",
        ],
        accent=AMBER,
    )
    add_card(
        s2, 0.45, 4.3, 12.43, 2.8,
        f"3. Zero-Leakage Preprocessing, MICE Imputation & Domain Engineering (30 Clean → {n_eng} Encoded Features)",
        [
            "Strict Stratified 80/20 Split FIRST (1,176 Train / 294 Locked Test) — MICE BayesianRidge imputer (R²=0.888 on Income), scalers, encoders, and group baselines fit ONLY on training folds.",
            "Row-Wise Domain Ratios & Non-Linear Cliffs: FirstYearTenureFlag, NoStockFlag, LowRatingCount, FreqTravel_x_OverTime, BurnoutRiskIndex, LogMonthlyIncome, SatisfactionMin, AvgTenurePerCompany.",
            "Custom Leak-Free GroupRelativeFeatureTransformer: Fits median MonthlyIncome per (JobRole, JobLevel) & mean promotion lag ONLY on training folds, computing IncomeToPeerMedianRatio without target or test leakage.",
        ],
        accent=TEAL,
    )

    # --- SLIDE 3 ---
    s3 = prs.slides.add_slide(blank_layout)
    s3.background.fill.solid()
    s3.background.fill.fore_color.rgb = LIGHT_BG
    add_header(
        s3,
        "Exploratory Data Analysis & Three Core Workforce Observations",
        "Chi-Square (Cramér's V) & Mann-Whitney U Statistical Testing Across 1,470 Records",
        3,
    )
    s3.shapes.add_picture(str(FIGURES_DIR / "fig02_department_and_jobrole_attrition.png"), Inches(0.42), Inches(1.22), width=Inches(6.2))
    s3.shapes.add_picture(str(FIGURES_DIR / "fig03_overtime_travel_wlb_heatmap.png"), Inches(6.72), Inches(1.22), width=Inches(6.2))
    add_card(
        s3, 0.42, 4.75, 12.48, 2.45,
        "Three Statistically Validated Insights (All p < 1e-10)",
        [
            "Obs 1 — OverTime Is the #1 Risk Multiplier (V=0.243, p=8.16e-21): OverTime staff leave at 30.5% vs 10.4% (2.93×); compounding with Bad WLB pushes attrition to 45.5%, and Frequent Travel + OverTime hits 41.9%.",
            "Obs 2 — Acute Role & Early-Tenure Hotspots: Sales Reps have the highest rate (39.8%, 33/83), Lab Techs the highest headcount loss (62/259, 23.9%), and 0–1 yr hires leave at 34.9% (4.3× higher than 11+ yr staff at 8.1%).",
            "Obs 3 — Pay, Equity & Satisfaction Cushion Turnover: Leavers earn $3,202 median vs $5,204 for stayers (r=-0.311, p=2.95e-14) across every education tier; StockOptionLevel=0 leaves at 24.4% vs 7.6%–9.4% for Levels 1–2.",
        ],
        accent=CORAL,
        title_size=12.5,
        body_size=10.5,
    )

    # --- SLIDE 4 ---
    s4 = prs.slides.add_slide(blank_layout)
    s4.background.fill.solid()
    s4.background.fill.fore_color.rgb = LIGHT_BG
    add_header(
        s4,
        "Methodology, Model Benchmark & Locked Test Evaluation",
        f"{n_models} Models Benchmarked • Optuna TPE Tuning • Stacking & Soft-Voting • Out-of-Fold Threshold Optimization",
        4,
    )
    s4.shapes.add_picture(str(FIGURES_DIR / "fig09_model_comparison_cv_and_ablation.png"), Inches(0.42), Inches(1.22), width=Inches(6.25))
    s4.shapes.add_picture(str(FIGURES_DIR / "fig10_roc_pr_calibration_curves.png"), Inches(6.75), Inches(1.22), width=Inches(6.15))

    summary_bullets = [
        f"Champion Selected via 5-Fold CV Only: {champ} (CV ROC-AUC {champ_cv['cv_roc_auc_mean']:.4f}, PR-AUC {champ_cv['cv_pr_auc_mean']:.4f}; 5×2 Repeated CV {modeling_res['repeated_5x3_cv_validation'][champ]['repeated_5x3_roc_auc_mean']:.4f}) beating AdaBoost (0.8150), XGBoost (0.8320), CatBoost (0.8435), and Raw Baseline (0.8403).",
        f"Locked Test Set (n=294): ROC-AUC = {c_test['roc_auc']:.4f}, PR-AUC = {c_test['pr_auc']:.4f} ({c_test['pr_auc']/0.16:.1f}× over 0.160 baseline), Brier = {c_test['brier_score']:.4f} (best calibrated!).",
        f"Operating Threshold Trade-Off: At OOF-tuned t={c_test['threshold']:.2f} → Acc={c_test['accuracy']*100:.2f}%, F1={c_test['f1']:.4f}, Rec={c_test['recall']*100:.1f}%, Prec={c_test['precision']*100:.1f}% (vs t=0.50 → Acc={c_test_50['accuracy']*100:.2f}%, Prec={c_test_50['precision']*100:.1f}%). Stacking achieves 87.76% Acc & 0.5714 F1.",
        "Top Drivers (SHAP & Permutation): OverTime (ROC-AUC drop 0.107), YearsInCurrentRole, LowRatingCount, AvgTenurePerCompany, SatisfactionMin, LogMonthlyIncome.",
    ]
    add_card(s4, 0.42, 4.58, 12.48, 2.65, "Evaluation Summary & Why Regularized Linear + Engineered Features Won", summary_bullets, accent=TEAL, title_size=12, body_size=10.3)

    # --- SLIDE 5 ---
    s5 = prs.slides.add_slide(blank_layout)
    s5.background.fill.solid()
    s5.background.fill.fore_color.rgb = LIGHT_BG
    add_header(
        s5,
        "Recommendations, Ethical Safeguards, Limitations & Dashboard",
        "Actionable Retention Playbook • AIF360 Reweighing Fairness Audit • Interactive Decision Support",
        5,
    )
    s5.shapes.add_picture(str(FIGURES_DIR / "fig13_fairness_audit_and_error_analysis.png"), Inches(0.42), Inches(1.22), width=Inches(6.35))
    add_card(
        s5, 6.92, 1.22, 5.98, 2.85,
        "Aggregate Retention Recommendations",
        [
            "Overtime & Travel Guardrails: Cap chronic overtime in Sales/Lab teams; rotate travel schedules & offer comp-time.",
            "Early-Career & Role Tracks: Structured 30/90/180-day mentoring for 0–1 yr hires (34.9% attrition) & Level 1→2 promotion clarity for Lab Techs / Sales Reps.",
            "Compensation & Equity Parity: Audit sub-median pay bands ($3,202 vs $5,204) and broaden StockOptionLevel=0 retention incentives.",
        ],
        accent=TEAL,
        title_size=12.5,
        body_size=10.3,
    )
    add_card(
        s5, 6.92, 4.22, 5.98, 2.95,
        "Ethical Safeguards, Limitations & Future Scope",
        [
            f"NO Individual Profiling: Error analysis confirms missed senior leavers & satisfied false alarms; Age <30 shows DIR={fr_a['champion_model_test']['disparate_impact_ratio']:.3f} disparity (fixed to {fr_a['xgb_after_kamiran_calders_reweighing']['disparate_impact_ratio']:.3f} via Kamiran-Calders Reweighing).",
            "Correlation != Causation: Cross-sectional synthetic snapshot; validate retention programs via anonymous surveys & team pilots.",
            "Live Portal & Guided Tour: Self-contained 6-view HTML Portal (dashboard/hr_attrition_dashboard.html) with 11-step Guided Tour, Pie/Radar/Scatter charts & live Scenario Predictor.",
        ],
        accent=CORAL,
        title_size=12.5,
        body_size=10.3,
    )
    add_card(
        s5, 0.42, 4.95, 6.35, 2.22,
        "Fairness & ROI Snapshot",
        [
            f"Gender Parity: DIR = {fr_g['champion_model_test']['disparate_impact_ratio']:.3f} (near-exact 1.00 parity).",
            f"Age Parity Mitigation: Reweighing boosts Age DIR {fr_a['xgb_before_reweighing']['disparate_impact_ratio']:.3f} → {fr_a['xgb_after_kamiran_calders_reweighing']['disparate_impact_ratio']:.3f} while raising Test AUC.",
            "Interactive Portal: dashboard/hr_attrition_dashboard.html (live Guided Tour + ROI simulator).",
        ],
        accent=BLUE,
        title_size=12,
        body_size=10.3,
    )

    out_pptx = DELIVERABLES_DIR / "Datathon_2026_HR_Attrition_Presentation.pptx"
    prs.save(out_pptx)
    return str(out_pptx)


if __name__ == "__main__":
    p = build_presentation()
    print("Presentation generated successfully:", p)
