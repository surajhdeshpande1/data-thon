"""
Master end-to-end runner for the Interdisciplinary Datathon 2026
Domain F (Human Resources) — Employee Attrition & Workforce Retention Insights.
Runs all 7 pipeline stages sequentially without data leakage.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline import run_data_pipeline
from eda_analysis import run_eda_pipeline
from modeling import run_modeling_pipeline
from interpretability_fairness import run_interpretability_and_fairness
from build_extra_visuals import build_extra_visuals
from build_dashboard import build_dashboard
from build_presentation import build_presentation
from build_notebook import build_and_execute_notebook
from build_word_doc import build_word_doc


def main():
    print("1/8 Data reconciliation, audit & cleaning...")
    run_data_pipeline()
    print("2/8 Statistical EDA & 8 multi-panel figures...")
    run_eda_pipeline()
    print("3/8 Zero-leakage ML modeling, Optuna tuning, ensembles & test evaluation...")
    run_modeling_pipeline()
    print("4/8 SHAP, permutation importance, error cohorts & AIF360 fairness audit...")
    run_interpretability_and_fairness()
    build_extra_visuals()
    print("5/8 Interactive HTML dashboard...")
    build_dashboard()
    print("6/8 5-slide hackathon presentation...")
    build_presentation()
    print("7/8 Executed Jupyter Notebook...")
    build_and_execute_notebook()
    print("8/8 Ultra-detailed Word Judge Guide...")
    build_word_doc()
    print("\nALL 8 PIPELINE STAGES COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
