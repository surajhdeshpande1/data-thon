# Interdisciplinary Datathon 2026 — Domain F: Human Resources
## Employee Attrition and Workforce Retention Insights

### Mandatory Synthetic Data & Ethical Governance Notice
- **Dataset:** IBM HR Analytics Employee Attrition & Performance (`1,470` records × `35` variables).
- **Nature:** **Fictional / synthetic benchmark dataset** created by IBM data scientists (NOT real IBM workforce records).
- **Permitted Use:** Aggregate organization-level retention analysis and supportive intervention planning.
- **Prohibited Use:** Must **never** be used to profile, penalize, demote, deny raises/promotions to, or terminate individual employees.

### Deliverables Map
- **Industry-Standard Analytics Portal (with 11-Step Interactive Guided Tour):** [hr_attrition_dashboard.html](dashboard/hr_attrition_dashboard.html) (copy in [Deliverables](Deliverables/hr_attrition_dashboard.html)) — opens offline in any browser with 6 views, Dark/Light mode, Donut/Pie charts, Pipeline Flow diagram, Predictive Imputation benchmark, Age-vs-Income Scatter plot, Burnout Heatmap, interactive ROC/PR curves, Threshold & ROI Simulator, exact-parity Live What-If Predictor with Radial Gauge, 6-axis Radar chart, and AIF360 Fairness 4/5ths dashboard.
- **Ultra-Detailed Word Judge Guide:** [Employee_Attrition_Complete_Judge_Guide.docx](Deliverables/Employee_Attrition_Complete_Judge_Guide.docx) (also in project root) — 20+ tables/callouts and all 15 figures embedded.
- **Executed Jupyter Notebook:** [Employee_Attrition_Datathon_2026.ipynb](Employee_Attrition_Datathon_2026.ipynb) (copy in [Deliverables](Deliverables/Employee_Attrition_Datathon_2026.ipynb)).
- **5-Slide Executive Presentation:** [Datathon_2026_HR_Attrition_Presentation.pptx](Deliverables/Datathon_2026_HR_Attrition_Presentation.pptx).
- **Cleaned Datasets, Imputation & Statistical Audits:** `data/cleaned_hr_attrition.csv`, `data/ml_ready_hr_attrition.csv`, `data/data_audit_summary.json`, `data/eda_statistical_tests.json`.
- **ML Pipeline, Benchmark & Out-of-Sample Predictions:** `models/best_attrition_pipeline.joblib`, `models/all_records_oof_predictions.csv`, `models/model_comparison_table.csv` (15 models), `models/ablation_study.csv`, `models/modeling_results.json`, `models/interpretability_fairness_report.json`.
- **15 High-Resolution Visual Diagrams (240 DPI):** `figures/fig01_*.png` through `figures/fig15_*.png` (including Donut, Pie, Scatter, Radar, Heatmap, ROC/PR/Calibration, SHAP, and Fairness charts).

### How to Reproduce End-to-End
```powershell
python run_all.py
```
