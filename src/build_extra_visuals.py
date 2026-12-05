"""
Generates additional visual diagrams (Pie/Donut charts, Predictive Imputation
comparison chart, Age-vs-Income Scatter Plot, and 6-Axis Radar/Spider Cohort diagram):
  - figures/fig14_imputation_and_risk_tiers_pie.png
  - figures/fig15_error_cohort_radar_and_scatter.png
"""
from __future__ import annotations

import json

import config  # sets MPLCONFIGDIR before matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_DIR, FIGURES_DIR, MODELS_DIR

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E0",
    "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})


def build_extra_visuals():
    audit = json.loads((DATA_DIR / "data_audit_summary.json").read_text(encoding="utf-8"))
    interp = json.loads((MODELS_DIR / "interpretability_fairness_report.json").read_text(encoding="utf-8"))
    all_oos = pd.read_csv(MODELS_DIR / "all_records_oof_predictions.csv")

    # --- FIG 14: Donut & Pie Charts + Predictive Imputation Comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8), layout="constrained")

    # Panel A: Donut Chart of Attrition Volume by Department
    dept_left = all_oos[all_oos["Attrition"] == 1]["Department"].value_counts()
    colors_a = ["#1F4E78", "#D94F4F", "#E89923"]
    wedges, texts, autotexts = axes[0].pie(
        dept_left.values,
        labels=dept_left.index,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p/100.*sum(dept_left.values)))})",
        startangle=140,
        colors=colors_a,
        pctdistance=0.76,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.5, "fontweight": "bold"},
    )
    axes[0].text(0, 0, f"237\nLeavers", ha="center", va="center", fontsize=12, fontweight="bold", color="#14365D")
    axes[0].set_title("A. Department Share of Total Departures\n(Donut Chart: Volume vs Rate View)")

    # Panel B: Pie Chart of Out-of-Sample Model Risk Tiers (n=1,470)
    tier_order = ["Low Risk", "Moderate Risk", "Elevated Risk", "High Risk"]
    tier_counts = all_oos["PredictedRiskTier"].value_counts().reindex(tier_order, fill_value=0)
    colors_b = ["#1B998B", "#2B6CB0", "#E89923", "#D94F4F"]
    axes[1].pie(
        tier_counts.values,
        labels=[f"{k}\n({v})" for k, v in zip(tier_order, tier_counts.values)],
        autopct="%1.1f%%",
        startangle=120,
        colors=colors_b,
        explode=(0.0, 0.0, 0.04, 0.08),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.2, "fontweight": "bold"},
    )
    axes[1].set_title("B. Out-of-Sample Predicted Risk Tiers (n = 1,470)\n(Pie Chart: Zero-Leakage OOF + Test Scores)")

    # Panel C: Predictive Missing-Value Imputation Grouped Bar Chart (R^2)
    imp_res = audit["predictive_imputation_benchmark"]["benchmark_results"]
    fields = ["MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "Age"]
    x = np.arange(len(fields))
    w = 0.25
    imp_colors = ["#1B998B", "#1F4E78", "#94A3B8"]
    short_names = ["MICE BayesianRidge (Mean R²=0.731)", "KNNImputer k=5 (Mean R²=0.649)", "Median Imputer (Mean R²=-0.076)"]
    for idx, (rec, col, sname) in enumerate(zip(imp_res, imp_colors, short_names)):
        vals = [max(0.0, rec["per_field"][f]["r2"]) for f in fields]
        bars = axes[2].bar(x + (idx - 1) * w, vals, width=w, color=col, label=sname)
        for b, f in zip(bars, fields):
            raw_r2 = rec["per_field"][f]["r2"]
            axes[2].text(
                b.get_x() + b.get_width() / 2,
                max(0.0, raw_r2) + 0.02,
                f"{raw_r2:.2f}",
                ha="center",
                fontsize=7.6,
                fontweight="bold",
            )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["Monthly\nIncome", "TotalWork\nYears", "YearsAt\nCompany", "Age"])
    axes[2].set_ylim(0, 1.08)
    axes[2].set_ylabel("Missing-Value Recovery R² (12% Masked)")
    axes[2].set_title("C. Predictive Imputation Benchmark\n(MICE Recovers Income at R² = 0.89 vs Median < 0)")
    axes[2].legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Portfolio Risk Breakdown & Predictive Data Imputation Benchmark", fontsize=14, fontweight="bold")
    out14 = FIGURES_DIR / "fig14_imputation_and_risk_tiers_pie.png"
    fig.savefig(out14)
    plt.close(fig)

    # --- FIG 15: Scatter Plot (Age vs Income) + 6-Axis Radar Cohort Chart ---
    fig = plt.figure(figsize=(16.5, 6.4), layout="constrained")
    ax0 = fig.add_subplot(1, 2, 1)
    stay = all_oos[all_oos["Attrition"] == 0]
    leave = all_oos[all_oos["Attrition"] == 1]
    ax0.scatter(stay["Age"], stay["MonthlyIncome"], c="#2B5B84", alpha=0.35, s=26, label="Retained (n=1,233)")
    ax0.scatter(leave["Age"], leave["MonthlyIncome"], c="#D94F4F", alpha=0.78, s=38, edgecolors="white", linewidth=0.4, label="Attrited (n=237)")
    ax0.axvline(35, color="#D94F4F", linestyle="--", linewidth=1.1, alpha=0.75)
    ax0.axhline(5000, color="#D94F4F", linestyle="--", linewidth=1.1, alpha=0.75)
    ax0.text(19, 17500, "High-Density Attrition Hotspot:\nAge < 35 yrs & Income < $5,000/mo", fontsize=9.2, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFF5F5", "edgecolor": "#D94F4F"})
    ax0.set_title("A. Age vs Monthly Income Scatter Explorer (n = 1,470)\n(Visualizing Early-Career Compensation Risk Zone)")
    ax0.set_xlabel("Employee Age (Years)")
    ax0.set_ylabel("Monthly Income ($)")
    ax0.legend(loc="upper right")

    # Panel B: 6-Axis Polar Radar Chart for Error Cohorts
    ax1 = fig.add_subplot(1, 2, 2, polar=True)
    cohorts = pd.DataFrame(interp["error_cohort_analysis"])
    dims = ["overtime_pct", "mean_income", "mean_age", "mean_tenure", "mean_jobsat", "mean_distance"]
    labels = ["OverTime %", "Monthly Income", "Age", "Company Tenure", "Job Satisfaction", "Commute Dist"]
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    c_norm = cohorts[dims].copy()
    for d in dims:
        mn, mx = c_norm[d].min(), c_norm[d].max()
        c_norm[d] = 0.2 + 0.8 * ((c_norm[d] - mn) / max(mx - mn, 1e-6))

    c_colors = {
        "TP (Caught Risk)": "#D94F4F",
        "FN (Missed Leaver)": "#E89923",
        "FP (False Alarm)": "#805AD5",
        "TN (Retained)": "#1B998B",
    }
    for i, row in cohorts.iterrows():
        vals = c_norm.loc[i, dims].tolist()
        vals += vals[:1]
        col = c_colors.get(row["Cohort"], "#1F4E78")
        ax1.plot(angles, vals, color=col, linewidth=2.2, label=f"{row['Cohort']} (n={int(row['count'])})")
        ax1.fill(angles, vals, color=col, alpha=0.14)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
    ax1.set_yticklabels([])
    ax1.set_ylim(0, 1.08)
    ax1.set_title("B. 6-Axis Error Cohort Radar Profile\n(Why Missed Senior Leavers & Satisfied False Alarms Differ)", pad=18)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)

    fig.suptitle("Workforce Risk Clustering & Multi-Dimensional Cohort Radar Analysis", fontsize=14, fontweight="bold")
    out15 = FIGURES_DIR / "fig15_error_cohort_radar_and_scatter.png"
    fig.savefig(out15)
    plt.close(fig)
    return [str(out14), str(out15)]


if __name__ == "__main__":
    figs = build_extra_visuals()
    for f in figs:
        print("Generated extra visual:", f)
