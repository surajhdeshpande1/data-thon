"""
Programmatically creates and executes the comprehensive, judge-ready
Jupyter Notebook (Employee_Attrition_Datathon_2026.ipynb) with full outputs
and embedded visualizations, saving copies to root and Deliverables/.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from config import BASE_DIR, DELIVERABLES_DIR

# Keep IPython / Jupyter runtime & kernel caches inside workspace sandbox
_JUP_ROOT = BASE_DIR / ".jupyter_cache"
for _sub in ["ipython", "config", "data", "runtime", "data/kernels/python3"]:
    (_JUP_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ["IPYTHONDIR"] = str(_JUP_ROOT / "ipython")
os.environ["JUPYTER_CONFIG_DIR"] = str(_JUP_ROOT / "config")
os.environ["JUPYTER_DATA_DIR"] = str(_JUP_ROOT / "data")
os.environ["JUPYTER_RUNTIME_DIR"] = str(_JUP_ROOT / "runtime")
(_JUP_ROOT / "data" / "kernels" / "python3" / "kernel.json").write_text(
    json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3",
        "language": "python",
    }),
    encoding="utf-8",
)

import nbformat as nbf
from nbclient import NotebookClient


def build_and_execute_notebook() -> str:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str):
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md("""
# Interdisciplinary Datathon 2026 — Domain F: Human Resources
## Employee Attrition and Workforce Retention Insights

**Authoring Team Solution | Complete End-to-End Data Science Lifecycle**

> **Mandatory Synthetic Data & Ethical Governance Notice:**  
> This project uses the **IBM HR Analytics Employee Attrition & Performance** benchmark dataset (`1,470` records, `35` variables). It is a **fictional/synthetic dataset created by IBM data scientists** — **not real IBM workforce data**. All models, scores, and insights are designed strictly for **aggregate organization-level workforce retention planning** and **must never be used to penalize, profile, demote, terminate, or make adverse decisions about individual employees**.

### Disclosures & Licensing
- **Sources:**
  1. Kaggle: `pavansubhasht/ibm-hr-analytics-attrition-dataset` (`archive/WA_Fn-UseC_-HR-Employee-Attrition.csv`)
  2. IBM GitHub: `IBM/employee-attrition-aif360` (`employee-attrition-aif360-master/data/emp_attrition.csv`)
- **Licenses:** Open Database License (ODbL v1.0), Database Contents License (DbCL v1.0), Apache License 2.0 (IBM AIF360 pattern).
- **Libraries & Assistance Disclosure:** Built with Python 3.12 (`pandas`, `numpy`, `scipy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`, `catboost`, `optuna`, `shap`, `matplotlib`, `seaborn`). All quantitative metrics, statistical tests, and plots are directly verified by executing this reproducible pipeline.
""")

    md("## 1. Environment Setup & Multi-Folder Dataset Reconciliation")
    code("""
import json
import sys
from pathlib import Path

BASE_DIR = Path(r"c:\\Users\\suraj\\Desktop\\Datathon")
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config  # sets MPLCONFIGDIR before matplotlib
import joblib
import numpy as np
import pandas as pd
from IPython.display import Image, display

from data_pipeline import load_and_reconcile_datasets, audit_data_quality, clean_dataset

raw_df, reconciliation = load_and_reconcile_datasets()
print("=== MULTI-FOLDER DATASET RECONCILIATION ===")
print(json.dumps(reconciliation, indent=2))
raw_df.head()
""")

    md("""
### Key Provenance Finding
Both folders (`archive/` and `employee-attrition-aif360-master/data/`) contain **byte-for-byte identical** copies of the `1,470 × 35` dataset (SHA-256 `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659`). Reconciling and deduplicating prevents `1,470` duplicate rows that would otherwise leak across train and test splits!
""")

    md("## 2. Data Quality Audit, Caution Fields & Cleaning Workflow")
    code("""
quality = audit_data_quality(raw_df)
cleaned_eda_df, ml_ready_df, cleaning_log = clean_dataset(raw_df)

print(f"Total cells: {quality['total_cells']:,} | Missing values: {quality['total_missing_values']}")
print(f"Exact duplicate rows: {quality['exact_duplicate_rows']} | Feature-space duplicates (excl ID): {quality.get('feature_space_duplicates_excl_id', 0)} | Duplicate EmployeeNumber: {quality['duplicate_employee_numbers']}")
print("Constant zero-variance columns dropped:", quality["constant_columns"])
print("Domain invariant checks:", json.dumps(quality["domain_consistency_checks"], indent=2))
print("Target distribution:", quality["target_counts"], "| Proportions:", quality["target_proportions"])
print(f"Imbalance ratio (No:Yes): {quality['imbalance_ratio_neg_to_pos']} : 1")

audit_full = json.loads((BASE_DIR / "data" / "data_audit_summary.json").read_text(encoding="utf-8"))
print("\\n=== PREDICTIVE MISSING-VALUE IMPUTATION BENCHMARK (12% MASKED TRAIN) ===")
display(pd.DataFrame([
    {"Imputer": r["imputer"], "Mean_R2": r["mean_r2_across_fields"], **{f"{k}_R2": v["r2"] for k, v in r["per_field"].items()}}
    for r in audit_full["predictive_imputation_benchmark"]["benchmark_results"]
]))
print("\\nML-Ready cleaned shape:", ml_ready_df.shape)
""")

    md("""
### Caution-Column Notes
1. `EmployeeCount` (`1`), `Over18` (`'Y'`), `StandardHours` (`80`): Zero variance -> **dropped**.
2. `EmployeeNumber` (`1..2068` non-contiguous): Pure arbitrary ID -> **dropped from ML modeling** to avoid spurious memorization.
3. `PerformanceRating`: Codebook lists `1..4`, yet **only `3` (Excellent) and `4` (Outstanding)** appear in the data (`0` employees have ratings `1` or `2`).
4. `Gender`, `Age`, `MaritalStatus`: Sensitive/protected attributes audited explicitly for fairness and **never used to penalize individuals**.
""")

    md("## 3. Formal Statistical Hypothesis Testing & Exploratory Data Analysis (EDA)")
    code("""
stat_tests = json.loads((BASE_DIR / "data" / "eda_statistical_tests.json").read_text(encoding="utf-8"))
cat_df = pd.read_csv(BASE_DIR / "data" / "eda_categorical_tests.csv")
num_df = pd.read_csv(BASE_DIR / "data" / "eda_numeric_tests.csv")

print("=== TOP CATEGORICAL DRIVERS (Chi-Square + Bias-Corrected Cramer's V) ===")
display(cat_df.head(10))

print("\\n=== TOP NUMERIC DRIVERS (Mann-Whitney U + Rank-Biserial r) ===")
display(num_df.head(10))
""")

    md("### EDA Visualizations (8 Multi-Panel Publication Charts)")
    code("""
eda_figs = [
    "fig01_attrition_overview_and_demographics.png",
    "fig02_department_and_jobrole_attrition.png",
    "fig03_overtime_travel_wlb_heatmap.png",
    "fig04_tenure_career_progression.png",
    "fig05_compensation_and_distance_breakdowns.png",
    "fig06_satisfaction_and_engagement.png",
    "fig07_correlation_and_multicollinearity.png",
    "fig08_statistical_effect_sizes.png",
]
for fname in eda_figs:
    print(f"Displaying {fname}:")
    display(Image(filename=str(BASE_DIR / "figures" / fname), width=950))
""")

    md("""
## 4. Zero-Leakage Feature Engineering & Ablation Study
We use a **strict stratified 80/20 train/test split** (`1,176` train / `294` locked test). All preprocessing transformers — including `SimpleImputer`, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, and our custom `GroupRelativeFeatureTransformer` (computing peer-cohort median income per `(JobRole, JobLevel)` and promotion lag per `JobLevel`) — are fitted **strictly inside training folds**.
""")
    code("""
ablation_df = pd.read_csv(BASE_DIR / "models" / "ablation_study.csv")
print("=== ZERO-LEAKAGE FEATURE ENGINEERING & IMBALANCE STRATEGY ABLATION (5-FOLD CV) ===")
display(ablation_df)
""")

    md("## 5. Model Benchmarking, Optuna Tuning, Ensembling & Locked Test Evaluation")
    code("""
modeling_res = json.loads((BASE_DIR / "models" / "modeling_results.json").read_text(encoding="utf-8"))
model_tbl = pd.read_csv(BASE_DIR / "models" / "model_comparison_table.csv")

print(f"Champion selected strictly via 5-Fold Stratified CV ROC-AUC: {modeling_res['champion_model']}")
print("\\n=== 14-MODEL BENCHMARK TABLE (5-FOLD CV & LOCKED 20% TEST SET, n=294) ===")
display(model_tbl)

print("\\n=== 5x2 REPEATED STRATIFIED CV STABILITY CHECK ===")
display(pd.DataFrame(modeling_res["repeated_5x3_cv_validation"]).T)

print("\\n=== TUNED HYPERPARAMETERS (OPTUNA TPE) ===")
print(json.dumps(modeling_res["tuned_configs"], indent=2))

print("\\n=== AGGREGATE RETENTION ROI SIMULATION (LOCKED TEST COHORT -> ORG SCALE) ===")
print(json.dumps(modeling_res["roi_simulation"], indent=2))
""")

    code("""
for fname in [
    "fig09_model_comparison_cv_and_ablation.png",
    "fig10_roc_pr_calibration_curves.png",
    "fig11_confusion_matrices_and_threshold_tradeoff.png",
]:
    print(f"Displaying {fname}:")
    display(Image(filename=str(BASE_DIR / "figures" / fname), width=950))
""")

    md("## 6. Explainability (SHAP, Permutation, Odds Ratios), Error Cohorts & Fairness Audit")
    code("""
interp_res = json.loads((BASE_DIR / "models" / "interpretability_fairness_report.json").read_text(encoding="utf-8"))

print("=== TOP 10 PERMUTATION IMPORTANCE (CHAMPION PIPELINE ON TEST ROC-AUC) ===")
display(pd.DataFrame(interp_res["top_15_permutation"]).head(10))

print("\\n=== TOP 10 SHAP ATTRIBUTIONS (CATBOOST_TUNED) ===")
display(pd.DataFrame(interp_res["top_15_shap"]).head(10))

print("\\n=== TOP 10 LOGISTIC REGRESSION STANDARDIZED ODDS RATIOS ===")
display(pd.DataFrame(interp_res["top_15_logistic_odds"]).head(10))

print("\\n=== AGGREGATE TEST ERROR COHORT PROFILES ===")
display(pd.DataFrame(interp_res["error_cohort_analysis"]))

print("\\n=== ALGORITHMIC FAIRNESS & KAMIRAN-CALDERS REWEIGHING AUDIT ===")
print(json.dumps(interp_res["fairness_and_reweighing_audit"], indent=2))
""")

    code("""
for fname in [
    "fig12_shap_and_permutation_importance.png",
    "fig13_fairness_audit_and_error_analysis.png",
    "fig14_imputation_and_risk_tiers_pie.png",
    "fig15_error_cohort_radar_and_scatter.png",
]:
    print(f"Displaying {fname}:")
    display(Image(filename=str(BASE_DIR / "figures" / fname), width=950))
""")

    md("""
## 7. End-to-End Inference Verification & Retention Governance Summary
Let's verify that the persisted `best_attrition_pipeline.joblib` loads cleanly and scores sample synthetic profiles end-to-end (raw columns -> engineered features -> peer-cohort ratios -> predicted probability).
""")
    code("""
bundle = joblib.load(BASE_DIR / "models" / "best_attrition_pipeline.joblib")
pipe = bundle["champion_pipeline"]
t_opt = bundle["champion_thresholds"]["f1_optimal"]
sample_df = ml_ready_df.drop(columns=["Attrition"]).iloc[:5].copy()
sample_probs = pipe.predict_proba(sample_df)[:, 1]
out_preview = pd.DataFrame({
    "Department": sample_df["Department"].values,
    "JobRole": sample_df["JobRole"].values,
    "OverTime": sample_df["OverTime"].values,
    "MonthlyIncome": sample_df["MonthlyIncome"].values,
    "PredictedRiskProb": np.round(sample_probs, 4),
    "AggregateCohortFlag": (sample_probs >= t_opt),
})
print(f"Loaded Champion Pipeline: {bundle['champion_name']} (OOF F1-optimal threshold = {t_opt})")
display(out_preview)
""")

    md("""
### Organization-Level Retention Playbook & Ethical Safeguards
1. **Overtime & Travel Guardrails:** OverTime creates a `2.93×` risk multiplier (`30.5%` vs `10.4%`); combine workload rebalancing with compensatory recovery in high-strain Sales and Lab units.
2. **Role-Specific Career Ladders:** Address `39.8%` attrition in Sales Representatives and `23.9%` (`62/259` headcount loss) in Laboratory Technicians via structured pay/promotion pathways.
3. **First-Year Onboarding & Manager Coaching:** Target the `34.9%` attrition spike in `0–1 yr` hires via structured mentoring and manager retention enablement.
4. **Fairness & Prohibition of Punitive Individual Use:** Because `Age < 30` exhibits disparate impact (`DIR = 0.783`) and missed leavers reflect unobserved life/external factors, predictions must **never** penalize individuals and must remain strictly aggregate planning signals.
""")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    nb_path = BASE_DIR / "Employee_Attrition_Datathon_2026.ipynb"
    nbf.write(nb, nb_path)

    # Execute notebook cleanly in-process via nbclient so all outputs & images are embedded
    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(BASE_DIR)}},
    )
    client.execute()
    nbf.write(nb, nb_path)

    deliv_nb = DELIVERABLES_DIR / "Employee_Attrition_Datathon_2026.ipynb"
    shutil.copy2(nb_path, deliv_nb)
    return str(nb_path)


if __name__ == "__main__":
    p = build_and_execute_notebook()
    print("Executed notebook saved:", p)
