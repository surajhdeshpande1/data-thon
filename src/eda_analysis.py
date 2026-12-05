"""
Exploratory Data Analysis (EDA), Statistical Hypothesis Testing,
and High-Resolution Visualization Suite (8 multi-panel publication charts).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import config  # sets MPLCONFIGDIR before matplotlib import
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from config import (
    DATA_DIR,
    FIGURES_DIR,
    ORDINAL_CODEBOOK,
)

# Clean cohesive publication palette
PALETTE_ATTRITION = {"No": "#2B5B84", "Yes": "#D94F4F"}
ACCENT_BLUE = "#1F4E78"
ACCENT_TEAL = "#1B998B"
ACCENT_CORAL = "#D94F4F"
ACCENT_AMBER = "#E89923"
ACCENT_SLATE = "#4A5568"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E0",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E2E8F0",
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})


def compute_cramers_v(confusion_matrix: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V effect size for categorical association."""
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.to_numpy().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(n - 1, 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def run_statistical_tests(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run Chi-square tests (with Cramér's V) for categorical/ordinal variables
    and Mann-Whitney U + Welch t-test (with Rank-Biserial r & Cohen's d) for numeric variables.
    """
    categorical_cols = [
        "BusinessTravel", "Department", "Education", "EducationField",
        "EnvironmentSatisfaction", "Gender", "JobInvolvement", "JobLevel",
        "JobRole", "JobSatisfaction", "MaritalStatus", "OverTime",
        "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel",
        "WorkLifeBalance",
    ]
    numeric_cols = [
        "Age", "DailyRate", "DistanceFromHome", "HourlyRate", "MonthlyIncome",
        "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike",
        "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany",
        "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    ]

    cat_results: List[Dict[str, Any]] = []
    for col in categorical_cols:
        ct = pd.crosstab(df[col], df["Attrition"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        cramers_v = compute_cramers_v(ct)
        rates = (
            df.groupby(col)["AttritionFlag"]
            .agg(count="count", attrition_count="sum", attrition_rate="mean")
            .reset_index()
        )
        group_summary = {}
        for _, row in rates.iterrows():
            key = str(row[col])
            if col in ORDINAL_CODEBOOK:
                key = f"{int(row[col])} ({ORDINAL_CODEBOOK[col].get(int(row[col]), '')})"
            group_summary[key] = {
                "n": int(row["count"]),
                "left": int(row["attrition_count"]),
                "rate_pct": round(float(row["attrition_rate"]) * 100.0, 2),
            }
        cat_results.append({
            "feature": col,
            "chi2": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": float(p_val),
            "significant_0_05": bool(p_val < 0.05),
            "cramers_v": round(cramers_v, 4),
            "group_breakdown": group_summary,
        })
    cat_results.sort(key=lambda x: x["cramers_v"], reverse=True)

    num_results: List[Dict[str, Any]] = []
    stay = df[df["Attrition"] == "No"]
    leave = df[df["Attrition"] == "Yes"]
    for col in numeric_cols:
        s0 = stay[col].to_numpy(dtype=float)
        s1 = leave[col].to_numpy(dtype=float)
        u_stat, mw_p = stats.mannwhitneyu(s1, s0, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(s1, s0, equal_var=False)
        # Rank-biserial correlation: r = 1 - (2*U)/(n1*n0)
        n1, n0 = len(s1), len(s0)
        rank_biserial = float((2.0 * u_stat) / (n1 * n0) - 1.0)
        pooled_sd = np.sqrt(((n1 - 1) * np.var(s1, ddof=1) + (n0 - 1) * np.var(s0, ddof=1)) / (n1 + n0 - 2))
        cohens_d = float((np.mean(s1) - np.mean(s0)) / pooled_sd) if pooled_sd > 0 else 0.0
        pearson_r, pearson_p = stats.pearsonr(df[col], df["AttritionFlag"])
        spearman_r, spearman_p = stats.spearmanr(df[col], df["AttritionFlag"])
        num_results.append({
            "feature": col,
            "mean_stay": round(float(np.mean(s0)), 3),
            "mean_leave": round(float(np.mean(s1)), 3),
            "median_stay": round(float(np.median(s0)), 3),
            "median_leave": round(float(np.median(s1)), 3),
            "mann_whitney_p": float(mw_p),
            "welch_t_p": float(t_p),
            "significant_0_05": bool(mw_p < 0.05),
            "rank_biserial_r": round(rank_biserial, 4),
            "cohens_d": round(cohens_d, 4),
            "pearson_r": round(float(pearson_r), 4),
            "spearman_r": round(float(spearman_r), 4),
        })
    num_results.sort(key=lambda x: abs(x["rank_biserial_r"]), reverse=True)

    return {
        "categorical_chi2_tests": cat_results,
        "numeric_mann_whitney_tests": num_results,
    }


def make_fig01_overview_demographics(df: pd.DataFrame) -> str:
    """Fig 1: Overall class imbalance, Age band attrition, Marital Status & Gender."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Class imbalance bar with percentages
    counts = df["Attrition"].value_counts().reindex(["No", "Yes"])
    bars = axes[0].bar(
        ["Retained (No)", "Attrited (Yes)"],
        counts.values,
        color=[PALETTE_ATTRITION["No"], PALETTE_ATTRITION["Yes"]],
        width=0.55,
        edgecolor="#2D3748",
        linewidth=0.8,
    )
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 25,
            f"{cnt:,}\n({cnt/total*100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    axes[0].set_ylim(0, max(counts.values) * 1.2)
    axes[0].set_title("A. Target Class Balance (n = 1,470)\nImbalance Ratio = 5.20 : 1")
    axes[0].set_ylabel("Employee Headcount")

    # Panel B: Attrition rate by Age Band
    age_bins = pd.cut(df["Age"], bins=[17, 25, 32, 40, 50, 61], labels=["18-25", "26-32", "33-40", "41-50", "51-60"])
    age_grp = df.groupby(age_bins, observed=False)["AttritionFlag"].agg(["count", "sum", "mean"]).reset_index()
    bars_b = axes[1].bar(
        age_grp["Age"].astype(str),
        age_grp["mean"] * 100,
        color=ACCENT_BLUE,
        alpha=0.88,
        width=0.58,
    )
    for bar, row in zip(bars_b, age_grp.itertuples()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            row.mean * 100 + 0.8,
            f"{row.mean*100:.1f}%\n(n={row.count})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    axes[1].axhline(df["AttritionFlag"].mean() * 100, color=ACCENT_CORAL, linestyle="--", linewidth=1.4, label="Org Mean (16.1%)")
    axes[1].set_ylim(0, max(age_grp["mean"] * 100) * 1.26)
    axes[1].set_title("B. Attrition Rate by Age Group\n(Highest Risk in Early-Career 18-25)")
    axes[1].set_xlabel("Age Band (Years)")
    axes[1].set_ylabel("Attrition Rate (%)")
    axes[1].legend(loc="upper right")

    # Panel C: Marital Status x Gender grouped attrition rate
    mg = df.groupby(["MaritalStatus", "Gender"])["AttritionFlag"].agg(["count", "mean"]).reset_index()
    order_ms = ["Single", "Married", "Divorced"]
    sns.barplot(
        data=mg.assign(rate_pct=mg["mean"] * 100),
        x="MaritalStatus",
        y="rate_pct",
        hue="Gender",
        order=order_ms,
        palette={"Female": "#3B82F6", "Male": "#F59E0B"},
        ax=axes[2],
    )
    for p in axes[2].patches:
        h = p.get_height()
        if h > 0:
            axes[2].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2, h + 0.5), ha="center", fontsize=8.8, fontweight="bold")
    axes[2].axhline(df["AttritionFlag"].mean() * 100, color=ACCENT_CORAL, linestyle="--", linewidth=1.4)
    axes[2].set_ylim(0, 32)
    axes[2].set_title("C. Attrition Rate by Marital Status & Gender\n(Single Employees Show ~25.5% Attrition)")
    axes[2].set_xlabel("Marital Status")
    axes[2].set_ylabel("Attrition Rate (%)")

    fig.suptitle("Workforce Attrition Overview & Demographic Breakdown", fontsize=14, fontweight="bold", y=1.03)
    out = FIGURES_DIR / "fig01_attrition_overview_and_demographics.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig02_department_jobrole(df: pd.DataFrame) -> str:
    """Fig 2: Department & JobRole Attrition Rate (%) vs Headcount."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1, 1.45]}, layout="constrained")

    # Panel A: Department
    dept = df.groupby("Department")["AttritionFlag"].agg(["count", "sum", "mean"]).reset_index().sort_values("mean", ascending=False)
    bars_a = axes[0].bar(dept["Department"], dept["mean"] * 100, color=[ACCENT_CORAL, ACCENT_AMBER, ACCENT_BLUE], width=0.52)
    for bar, row in zip(bars_a, dept.itertuples()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            row.mean * 100 + 0.6,
            f"{row.mean*100:.1f}%\n({row.sum}/{row.count})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].axhline(df["AttritionFlag"].mean() * 100, color=ACCENT_SLATE, linestyle="--", linewidth=1.3, label="Org Avg (16.1%)")
    axes[0].set_ylim(0, 26)
    axes[0].set_title("A. Attrition Rate by Department")
    axes[0].set_ylabel("Attrition Rate (%)")
    axes[0].tick_params(axis="x", rotation=10)
    axes[0].legend()

    # Panel B: JobRole horizontal bars sorted by rate
    jr = df.groupby("JobRole")["AttritionFlag"].agg(["count", "sum", "mean"]).reset_index().sort_values("mean", ascending=True)
    colors_b = [ACCENT_CORAL if r >= 0.20 else (ACCENT_AMBER if r >= 0.14 else ACCENT_BLUE) for r in jr["mean"]]
    bars_b = axes[1].barh(jr["JobRole"], jr["mean"] * 100, color=colors_b, height=0.65)
    for bar, row in zip(bars_b, jr.itertuples()):
        axes[1].text(
            row.mean * 100 + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{row.mean*100:.1f}%  ({row.sum}/{row.count} left)",
            va="center",
            fontsize=9.2,
            fontweight="bold",
        )
    axes[1].axvline(df["AttritionFlag"].mean() * 100, color=ACCENT_SLATE, linestyle="--", linewidth=1.3, label="Org Avg (16.1%)")
    axes[1].set_xlim(0, 52)
    axes[1].set_title("B. Attrition Rate & Volume by Job Role\n(Sales Reps Highest Rate; Lab Techs Highest Headcount Loss)")
    axes[1].set_xlabel("Attrition Rate (%)")
    axes[1].legend(loc="lower right")

    fig.suptitle("Attrition Hotspots Across Departments and Job Roles", fontsize=14, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "fig02_department_and_jobrole_attrition.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig03_overtime_travel_wlb(df: pd.DataFrame) -> str:
    """Fig 3: OverTime risk multiplier, WLB heatmap, and BusinessTravel interaction."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    # Panel A: OverTime bar
    ot = df.groupby("OverTime")["AttritionFlag"].agg(["count", "sum", "mean"]).reindex(["No", "Yes"]).reset_index()
    bars = axes[0].bar(["No OverTime", "Works OverTime"], ot["mean"] * 100, color=[ACCENT_BLUE, ACCENT_CORAL], width=0.5)
    for bar, row in zip(bars, ot.itertuples()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            row.mean * 100 + 0.8,
            f"{row.mean*100:.1f}%\n({row.sum}/{row.count})",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ratio = ot.loc[1, "mean"] / ot.loc[0, "mean"]
    axes[0].set_ylim(0, 38)
    axes[0].set_title(f"A. OverTime Impact ({ratio:.2f}x Risk Multiplier)\n#1 Single Categorical Predictor")
    axes[0].set_ylabel("Attrition Rate (%)")

    # Panel B: Heatmap OverTime x WorkLifeBalance
    wlb_labels = {1: "1: Bad", 2: "2: Good", 3: "3: Better", 4: "4: Best"}
    piv_wlb = df.pivot_table(index="OverTime", columns="WorkLifeBalance", values="AttritionFlag", aggfunc="mean") * 100
    piv_wlb = piv_wlb.rename(columns=wlb_labels).reindex(["No", "Yes"])
    sns.heatmap(piv_wlb, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Attrition Rate (%)"}, ax=axes[1], linewidths=0.8)
    axes[1].set_title("B. OverTime × Work-Life Balance (%)\n(OverTime + Bad WLB Exceeds 42%)")
    axes[1].set_ylabel("OverTime")
    axes[1].set_xlabel("Work-Life Balance Rating")

    # Panel C: BusinessTravel x OverTime
    bt_order = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    bt = df.groupby(["BusinessTravel", "OverTime"])["AttritionFlag"].mean().reset_index()
    bt["rate_pct"] = bt["AttritionFlag"] * 100
    sns.barplot(
        data=bt,
        x="BusinessTravel",
        y="rate_pct",
        hue="OverTime",
        order=bt_order,
        palette={"No": ACCENT_BLUE, "Yes": ACCENT_CORAL},
        ax=axes[2],
    )
    for p in axes[2].patches:
        h = p.get_height()
        if h > 0:
            axes[2].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2, h + 0.7), ha="center", fontsize=8.8, fontweight="bold")
    axes[2].set_ylim(0, 48)
    axes[2].set_title("C. Business Travel × OverTime Interaction\n(Frequent Travel + OverTime = Severe Risk)")
    axes[2].set_xlabel("Business Travel Frequency")
    axes[2].set_ylabel("Attrition Rate (%)")
    axes[2].tick_params(axis="x", rotation=10)

    fig.suptitle("Workload, Travel Strain & Work-Life Balance Interaction Analysis", fontsize=14, fontweight="bold", y=1.03)
    out = FIGURES_DIR / "fig03_overtime_travel_wlb_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig04_tenure_career(df: pd.DataFrame) -> str:
    """Fig 4: Tenure brackets and career duration distributions by Attrition."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))

    # Panel A: Attrition rate across YearsAtCompany brackets
    ten_bins = pd.cut(df["YearsAtCompany"], bins=[-1, 1, 3, 6, 10, 45], labels=["0-1 yr", "2-3 yrs", "4-6 yrs", "7-10 yrs", "11+ yrs"])
    ten_grp = df.groupby(ten_bins, observed=False)["AttritionFlag"].agg(["count", "sum", "mean"]).reset_index()
    bars = axes[0].bar(ten_grp["YearsAtCompany"].astype(str), ten_grp["mean"] * 100, color=ACCENT_TEAL, width=0.56)
    for bar, row in zip(bars, ten_grp.itertuples()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            row.mean * 100 + 0.8,
            f"{row.mean*100:.1f}%\n({row.sum}/{row.count})",
            ha="center",
            fontsize=9.2,
            fontweight="bold",
        )
    axes[0].axhline(df["AttritionFlag"].mean() * 100, color=ACCENT_CORAL, linestyle="--", linewidth=1.4, label="Org Avg (16.1%)")
    axes[0].set_ylim(0, 42)
    axes[0].set_title("A. Attrition Rate by Company Tenure Bracket\n(First-Year Onboarding Window Most Vulnerable)")
    axes[0].set_xlabel("Years at Company")
    axes[0].set_ylabel("Attrition Rate (%)")
    axes[0].legend()

    # Panel B: Multi-metric career duration boxplot comparison
    career_cols = ["TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager", "YearsSinceLastPromotion"]
    melted = df[career_cols + ["Attrition"]].melt(id_vars="Attrition", var_name="TenureMetric", value_name="Years")
    sns.boxplot(
        data=melted,
        x="TenureMetric",
        y="Years",
        hue="Attrition",
        palette=PALETTE_ATTRITION,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("B. Career & Manager Tenure Distributions (Outliers Hidden for Clarity)\n(Leavers Have Consistently Shorter Tenure Across Metrics)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Years")
    axes[1].tick_params(axis="x", rotation=16)

    fig.suptitle("Tenure & Career Progression Patterns in Employee Attrition", fontsize=14, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "fig04_tenure_career_progression.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig05_compensation_distance(df: pd.DataFrame) -> str:
    """Fig 5: Monthly Income by Education & Attrition + DistanceFromHome by JobRole & Attrition + Income KDE."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0), layout="constrained")

    # Panel A: Monthly Income by Education and Attrition (Explicit Kaggle prompt check)
    edu_map = ORDINAL_CODEBOOK["Education"]
    plot_df = df.copy()
    plot_df["EducationLabel"] = plot_df["Education"].map(edu_map)
    edu_order = ["Below College", "College", "Bachelor", "Master", "Doctor"]
    sns.barplot(
        data=plot_df,
        x="EducationLabel",
        y="MonthlyIncome",
        hue="Attrition",
        order=edu_order,
        palette=PALETTE_ATTRITION,
        estimator=np.mean,
        errorbar=("ci", 95),
        ax=axes[0],
    )
    axes[0].set_title("A. Avg Monthly Income by Education & Attrition\n(Leavers Earn Consistently Less Within Every Tier)")
    axes[0].set_xlabel("Education Level")
    axes[0].set_ylabel("Mean Monthly Income ($)")
    axes[0].tick_params(axis="x", rotation=16)

    # Panel B: DistanceFromHome by JobRole and Attrition (Explicit Kaggle prompt check)
    dist_df = df.groupby(["JobRole", "Attrition"])["DistanceFromHome"].mean().reset_index()
    role_order = df.groupby("JobRole")["DistanceFromHome"].mean().sort_values(ascending=False).index.tolist()
    sns.barplot(
        data=dist_df,
        y="JobRole",
        x="DistanceFromHome",
        hue="Attrition",
        order=role_order,
        palette=PALETTE_ATTRITION,
        ax=axes[1],
    )
    axes[1].set_title("B. Mean Commute Distance by Job Role & Attrition\n(Longer Commutes Elevated Among Leavers in Most Roles)")
    axes[1].set_xlabel("Mean Distance From Home (Miles)")
    axes[1].set_ylabel("")

    # Panel C: MonthlyIncome KDE + JobLevel attrition
    sns.kdeplot(data=df[df["Attrition"] == "No"], x="MonthlyIncome", fill=True, color=PALETTE_ATTRITION["No"], alpha=0.35, label="Retained (No)", ax=axes[2])
    sns.kdeplot(data=df[df["Attrition"] == "Yes"], x="MonthlyIncome", fill=True, color=PALETTE_ATTRITION["Yes"], alpha=0.45, label="Attrited (Yes)", ax=axes[2])
    axes[2].axvline(df[df["Attrition"] == "No"]["MonthlyIncome"].median(), color=PALETTE_ATTRITION["No"], linestyle="--", linewidth=1.3, label="Median No ($5,204)")
    axes[2].axvline(df[df["Attrition"] == "Yes"]["MonthlyIncome"].median(), color=PALETTE_ATTRITION["Yes"], linestyle="--", linewidth=1.3, label="Median Yes ($3,202)")
    axes[2].set_title("C. Monthly Income Density by Attrition\n(Sharp Attrition Spike Below $4,000/mo)")
    axes[2].set_xlabel("Monthly Income ($)")
    axes[2].set_ylabel("Density")
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Compensation, Education & Commute Distance Drivers", fontsize=14, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "fig05_compensation_and_distance_breakdowns.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig06_satisfaction_stock(df: pd.DataFrame) -> str:
    """Fig 6: 4-panel breakdown of JobSatisfaction, EnvironmentSatisfaction, JobInvolvement, StockOptionLevel."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    specs = [
        ("JobSatisfaction", ORDINAL_CODEBOOK["JobSatisfaction"], "A. Job Satisfaction vs Attrition"),
        ("EnvironmentSatisfaction", ORDINAL_CODEBOOK["EnvironmentSatisfaction"], "B. Environment Satisfaction vs Attrition"),
        ("JobInvolvement", ORDINAL_CODEBOOK["JobInvolvement"], "C. Job Involvement vs Attrition"),
        ("StockOptionLevel", {0: "0 (None)", 1: "1 (Low)", 2: "2 (Medium)", 3: "3 (High)"}, "D. Stock Option Level vs Attrition"),
    ]
    for ax, (col, mapping, title) in zip(axes.flat, specs):
        grp = df.groupby(col)["AttritionFlag"].agg(["count", "sum", "mean"]).reset_index()
        labels = [f"{k}\n{mapping[int(k)]}" for k in grp[col]]
        bars = ax.bar(labels, grp["mean"] * 100, color=ACCENT_BLUE, alpha=0.88, width=0.55)
        for bar, row in zip(bars, grp.itertuples()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                row.mean * 100 + 0.7,
                f"{row.mean*100:.1f}%\n(n={row.count})",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.axhline(df["AttritionFlag"].mean() * 100, color=ACCENT_CORAL, linestyle="--", linewidth=1.3, label="Org Avg (16.1%)")
        ax.set_ylim(0, max(grp["mean"] * 100) * 1.28)
        ax.set_title(title)
        ax.set_ylabel("Attrition Rate (%)")
        ax.legend(loc="upper right")

    fig.suptitle("Workplace Satisfaction, Engagement & Equity Incentives vs Attrition", fontsize=14, fontweight="bold", y=1.01)
    out = FIGURES_DIR / "fig06_satisfaction_and_engagement.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig07_correlation_matrix(df: pd.DataFrame) -> str:
    """Fig 7: Correlation & Multicollinearity Matrix + Top Correlations with Attrition."""
    num_df = df.select_dtypes(include=[np.number]).copy()
    corr = num_df.corr()

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.8), gridspec_kw={"width_ratios": [1.45, 1]}, layout="constrained")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-0.8,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.8},
        linewidths=0.4,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("A. Numeric Feature Correlation & Multicollinearity Matrix\n(Note: JobLevel–MonthlyIncome r=0.95; Tenure Features r>0.75)")

    target_corr = corr["AttritionFlag"].drop("AttritionFlag").sort_values(key=abs, ascending=True)
    colors = [ACCENT_CORAL if v > 0 else ACCENT_BLUE for v in target_corr.values]
    axes[1].barh(target_corr.index, target_corr.values, color=colors, height=0.68)
    for i, (name, val) in enumerate(target_corr.items()):
        offset = 0.006 if val >= 0 else -0.006
        ha = "left" if val >= 0 else "right"
        axes[1].text(val + offset, i, f"{val:+.3f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")
    axes[1].axvline(0, color="#2D3748", linewidth=1)
    axes[1].set_xlim(-0.24, 0.24)
    axes[1].set_title("B. Linear Correlation with Attrition (Pearson r)\n(Negative = Protective; Positive = Risk Factor)")
    axes[1].set_xlabel("Pearson Correlation Coefficient (r)")

    fig.suptitle("Multicollinearity Audit & Linear Feature Associations with Attrition", fontsize=14, fontweight="bold", y=1.01)
    out = FIGURES_DIR / "fig07_correlation_and_multicollinearity.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def make_fig08_statistical_effect_sizes(stat_tests: Dict[str, Any]) -> str:
    """Fig 8: Statistical Effect Sizes (Cramér's V & Rank-Biserial r) with Significance."""
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.5), layout="constrained")
    cat_df = pd.DataFrame(stat_tests["categorical_chi2_tests"]).sort_values("cramers_v", ascending=True)
    colors_c = [ACCENT_CORAL if sig else "#A0AEC0" for sig in cat_df["significant_0_05"]]
    axes[0].barh(cat_df["feature"], cat_df["cramers_v"], color=colors_c, height=0.65)
    for i, row in enumerate(cat_df.itertuples()):
        sig_txt = "*" if row.significant_0_05 else "ns"
        axes[0].text(row.cramers_v + 0.005, i, f"{row.cramers_v:.3f} (p={row.p_value:.1e}, {sig_txt})", va="center", fontsize=8.3)
    axes[0].set_xlim(0, max(cat_df["cramers_v"]) * 1.56)
    axes[0].set_title("A. Categorical Association Strength (Cramér's V)\nRed = Statistically Significant (p < 0.05); Grey = Not Significant")
    axes[0].set_xlabel("Bias-Corrected Cramér's V")

    num_df = pd.DataFrame(stat_tests["numeric_mann_whitney_tests"]).copy()
    num_df["abs_r"] = num_df["rank_biserial_r"].abs()
    num_df = num_df.sort_values("abs_r", ascending=True)
    colors_n = [ACCENT_BLUE if sig else "#A0AEC0" for sig in num_df["significant_0_05"]]
    axes[1].barh(num_df["feature"], num_df["rank_biserial_r"], color=colors_n, height=0.65)
    for i, row in enumerate(num_df.itertuples()):
        ha = "left" if row.rank_biserial_r >= 0 else "right"
        off = 0.008 if row.rank_biserial_r >= 0 else -0.008
        axes[1].text(row.rank_biserial_r + off, i, f"{row.rank_biserial_r:+.3f} (p={row.mann_whitney_p:.1e})", va="center", ha=ha, fontsize=8.2)
    axes[1].axvline(0, color="#2D3748", linewidth=1)
    axes[1].set_xlim(-0.48, 0.28)
    axes[1].set_title("B. Numeric Effect Sizes (Mann-Whitney Rank-Biserial r)\nBlue = Significant (p < 0.05); Grey = Noise (e.g. Rates, PerformanceRating)")
    axes[1].set_xlabel("Rank-Biserial Correlation (Leave vs Stay)")

    fig.suptitle("Formal Statistical Hypothesis Testing & Effect-Size Ranking", fontsize=14, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "fig08_statistical_effect_sizes.png"
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def run_eda_pipeline() -> Dict[str, Any]:
    """Load cleaned EDA dataset, run statistical tests, and generate all 8 EDA figures."""
    eda_csv = DATA_DIR / "cleaned_hr_attrition.csv"
    df = pd.read_csv(eda_csv)

    stat_tests = run_statistical_tests(df)
    (DATA_DIR / "eda_statistical_tests.json").write_text(json.dumps(stat_tests, indent=2), encoding="utf-8")

    # Save tabular summaries for quick inspection & Word doc generation
    pd.DataFrame(stat_tests["categorical_chi2_tests"]).drop(columns=["group_breakdown"]).to_csv(
        DATA_DIR / "eda_categorical_tests.csv", index=False
    )
    pd.DataFrame(stat_tests["numeric_mann_whitney_tests"]).to_csv(
        DATA_DIR / "eda_numeric_tests.csv", index=False
    )

    figures = [
        make_fig01_overview_demographics(df),
        make_fig02_department_jobrole(df),
        make_fig03_overtime_travel_wlb(df),
        make_fig04_tenure_career(df),
        make_fig05_compensation_distance(df),
        make_fig06_satisfaction_stock(df),
        make_fig07_correlation_matrix(df),
        make_fig08_statistical_effect_sizes(stat_tests),
    ]
    return {"figures": figures, "stat_tests": stat_tests}


if __name__ == "__main__":
    res = run_eda_pipeline()
    print(f"Generated {len(res['figures'])} EDA charts:")
    for f in res["figures"]:
        print(" -", f)
    print("\nTop 5 Categorical Drivers (Cramer's V):")
    for item in res["stat_tests"]["categorical_chi2_tests"][:5]:
        print(f"  {item['feature']:25s} V={item['cramers_v']:.4f} p={item['p_value']:.2e}")
    print("\nTop 5 Numeric Drivers (|Rank-Biserial r|):")
    for item in res["stat_tests"]["numeric_mann_whitney_tests"][:5]:
        print(f"  {item['feature']:25s} r={item['rank_biserial_r']:+.4f} p={item['mann_whitney_p']:.2e}")
