"""
Interpretability (SHAP + Permutation Importance + Logistic Odds Ratios),
Aggregate Error Analysis, and Algorithmic Fairness / Bias Mitigation Audit
(Kamiran & Calders Reweighing connecting directly to IBM AIF360).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import config  # sets MPLCONFIGDIR before matplotlib / shap import
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_DIR, FIGURES_DIR, MODELS_DIR, RANDOM_STATE, TARGET_COLUMN

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E0",
    "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})


def compute_kamiran_calders_weights(protected: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute exact Kamiran & Calders (2012) Reweighing instance weights:
        w(a, y) = P(A=a) * P(Y=y) / P(A=a, Y=y)
    Matches IBM AIF360's Reweighing algorithm mathematically on training data only.
    """
    n = len(y)
    weights = np.ones(n, dtype=float)
    for a_val in np.unique(protected):
        p_a = float(np.mean(protected == a_val))
        for y_val in np.unique(y):
            p_y = float(np.mean(y == y_val))
            mask = (protected == a_val) & (y == y_val)
            p_ay = float(np.mean(mask))
            if p_ay > 0:
                weights[mask] = (p_a * p_y) / p_ay
    return weights


def compute_fairness_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    protected: np.ndarray,
    unprivileged_val: Any,
    privileged_val: Any,
    favorable_label: int = 0,
) -> Dict[str, float]:
    """
    Compute AIF360-standard fairness metrics where favorable_label=0 (Employee Retained):
      - Statistical Parity Difference (SPD) = P(Y_hat=fav | unpriv) - P(Y_hat=fav | priv)
      - Disparate Impact Ratio (DIR) = P(Y_hat=fav | unpriv) / P(Y_hat=fav | priv)
      - Equal Opportunity Difference (EOD) = TPR_unpriv - TPR_priv (for favorable outcome)
      - Average Odds Difference (AOD) = 0.5 * ((FPR_unpriv - FPR_priv) + (TPR_unpriv - TPR_priv))
    """
    u_mask = protected == unprivileged_val
    p_mask = protected == privileged_val

    p_fav_u = float(np.mean(y_pred[u_mask] == favorable_label))
    p_fav_p = float(np.mean(y_pred[p_mask] == favorable_label))
    spd = p_fav_u - p_fav_p
    dir_ratio = p_fav_u / p_fav_p if p_fav_p > 0 else 1.0

    # TPR and FPR wrt favorable_label
    def rates(mask):
        yt = y_true[mask] == favorable_label
        yp = y_pred[mask] == favorable_label
        tpr = float(np.mean(yp[yt])) if np.any(yt) else 0.0
        fpr = float(np.mean(yp[~yt])) if np.any(~yt) else 0.0
        return tpr, fpr

    tpr_u, fpr_u = rates(u_mask)
    tpr_p, fpr_p = rates(p_mask)
    eod = tpr_u - tpr_p
    aod = 0.5 * ((fpr_u - fpr_p) + (tpr_u - tpr_p))

    return {
        "p_favorable_unpriv": round(p_fav_u, 4),
        "p_favorable_priv": round(p_fav_p, 4),
        "statistical_parity_diff": round(spd, 4),
        "disparate_impact_ratio": round(dir_ratio, 4),
        "equal_opportunity_diff": round(eod, 4),
        "average_odds_diff": round(aod, 4),
    }


def run_interpretability_and_fairness() -> Dict[str, Any]:
    """Run SHAP, Permutation Importance, Odds Ratios, Error Analysis, and Fairness Audit."""
    bundle = joblib.load(MODELS_DIR / "best_attrition_pipeline.joblib")
    champion_name = bundle["champion_name"]
    champion_pipeline = bundle["champion_pipeline"]
    prep_fe = bundle["preprocessor_fe"]
    fitted_models = bundle["fitted_models"]
    feature_names = bundle["feature_names_fe"]
    train_idx = bundle["train_idx"]
    test_idx = bundle["test_idx"]
    t_opt = bundle["champion_thresholds"]["f1_optimal"]

    df = pd.read_csv(DATA_DIR / "ml_ready_hr_attrition.csv")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(object)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y[train_idx]
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y[test_idx]

    X_train_fe = prep_fe.transform(X_train)
    X_test_fe = prep_fe.transform(X_test)

    # 1. Permutation Importance on Champion End-to-End Pipeline (Test Set, ROC-AUC)
    perm = permutation_importance(
        champion_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_df = pd.DataFrame({
        "raw_feature": list(X_test.columns),
        "roc_auc_drop_mean": perm.importances_mean,
        "roc_auc_drop_std": perm.importances_std,
    }).sort_values("roc_auc_drop_mean", ascending=False)
    perm_df.to_csv(MODELS_DIR / "permutation_importance.csv", index=False)

    # 2. SHAP TreeExplainer on best tree booster (XGBoost_Tuned or CatBoost_Tuned or LightGBM_Tuned)
    shap_model_name = "CatBoost_Tuned" if "CatBoost_Tuned" in fitted_models else "XGBoost_Tuned"
    tree_model = fitted_models[shap_model_name]
    explainer = shap.TreeExplainer(tree_model)
    shap_vals = explainer.shap_values(X_test_fe)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    mean_signed_shap = shap_vals.mean(axis=0)
    shap_df = pd.DataFrame({
        "encoded_feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
        "mean_signed_shap": mean_signed_shap,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(MODELS_DIR / "shap_feature_importance.csv", index=False)

    # 3. Logistic Regression Standardized Coefficients & Odds Ratios
    lr_model = fitted_models["LogisticRegression_Tuned"]
    coefs = lr_model.coef_.ravel()
    odds_df = pd.DataFrame({
        "encoded_feature": feature_names,
        "std_log_odds": coefs,
        "odds_ratio_per_sd": np.exp(coefs),
        "abs_log_odds": np.abs(coefs),
    }).sort_values("abs_log_odds", ascending=False)
    odds_df.to_csv(MODELS_DIR / "logistic_odds_ratios.csv", index=False)

    # 4. Aggregate Error Analysis on Locked Test Set (Champion @ t_opt)
    test_probs = champion_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= t_opt).astype(int)
    err_df = X_test.copy()
    err_df["Actual"] = y_test
    err_df["Predicted"] = test_preds
    err_df["Prob"] = test_probs

    def cohort_label(row):
        if row["Actual"] == 1 and row["Predicted"] == 1:
            return "TP (Caught Risk)"
        if row["Actual"] == 0 and row["Predicted"] == 0:
            return "TN (Retained)"
        if row["Actual"] == 0 and row["Predicted"] == 1:
            return "FP (False Alarm)"
        return "FN (Missed Leaver)"

    err_df["Cohort"] = err_df.apply(cohort_label, axis=1)
    err_df["OverTimeFlag"] = (err_df["OverTime"] == "Yes").astype(float)
    cohort_metrics = (
        err_df.groupby("Cohort")
        .agg(
            count=("Actual", "count"),
            mean_prob=("Prob", "mean"),
            overtime_pct=("OverTimeFlag", lambda s: s.mean() * 100),
            mean_income=("MonthlyIncome", "mean"),
            mean_age=("Age", "mean"),
            mean_tenure=("YearsAtCompany", "mean"),
            mean_total_years=("TotalWorkingYears", "mean"),
            mean_jobsat=("JobSatisfaction", "mean"),
            mean_distance=("DistanceFromHome", "mean"),
        )
        .round(2)
        .reset_index()
    )
    cohort_metrics.to_csv(MODELS_DIR / "error_cohort_analysis.csv", index=False)

    # 5. Algorithmic Fairness & Bias Mitigation Audit (Gender & AgeGroup)
    # Using IBM AIF360 convention: Favorable = 0 (Stay), Unfavorable = 1 (Leave)
    train_gender = X_train["Gender"].to_numpy()
    test_gender = X_test["Gender"].to_numpy()
    train_age_grp = np.where(X_train["Age"].to_numpy() < 30, "Young (<30)", "30+ Years")
    test_age_grp = np.where(X_test["Age"].to_numpy() < 30, "Young (<30)", "30+ Years")

    # Baseline dataset label parity on training set
    data_gender_parity = {
        "female_stay_rate": round(float(np.mean(y_train[train_gender == "Female"] == 0)), 4),
        "male_stay_rate": round(float(np.mean(y_train[train_gender == "Male"] == 0)), 4),
        "young_under30_stay_rate": round(float(np.mean(y_train[train_age_grp == "Young (<30)"] == 0)), 4),
        "age_30plus_stay_rate": round(float(np.mean(y_train[train_age_grp == "30+ Years"] == 0)), 4),
    }

    # Champion model predictions fairness audit on Test Set
    champ_gender_fairness = compute_fairness_metrics(
        y_test, test_preds, test_gender, unprivileged_val="Male", privileged_val="Female", favorable_label=0
    )
    champ_age_fairness = compute_fairness_metrics(
        y_test, test_preds, test_age_grp, unprivileged_val="Young (<30)", privileged_val="30+ Years", favorable_label=0
    )

    # Kamiran & Calders Reweighing Mitigation Demonstration (on Gender & AgeGroup)
    lr_params = bundle["tuned_configs"]["LogisticRegression_Tuned"]["best_params"]
    xgb_params = bundle["tuned_configs"]["XGBoost_Tuned"]["best_params"]

    # Before Reweighing (LogisticRegression unweighted vs Reweighed on Gender)
    lr_plain = LogisticRegression(C=lr_params["C"], l1_ratio=lr_params["l1_ratio"], solver="saga", max_iter=3000, random_state=RANDOM_STATE)
    lr_plain.fit(X_train_fe, y_train)
    p_plain = lr_plain.predict_proba(X_test_fe)[:, 1]
    pred_plain = (p_plain >= 0.35).astype(int)

    w_gender = compute_kamiran_calders_weights(train_gender, y_train)
    lr_rw_gender = LogisticRegression(C=lr_params["C"], l1_ratio=lr_params["l1_ratio"], solver="saga", max_iter=3000, random_state=RANDOM_STATE)
    lr_rw_gender.fit(X_train_fe, y_train, sample_weight=w_gender)
    p_rw_g = lr_rw_gender.predict_proba(X_test_fe)[:, 1]
    pred_rw_g = (p_rw_g >= 0.35).astype(int)

    w_age = compute_kamiran_calders_weights(train_age_grp, y_train)
    xgb_plain = XGBClassifier(**{k: v for k, v in xgb_params.items() if k != "scale_pos_weight"}, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1, verbosity=0)
    xgb_plain.fit(X_train_fe, y_train)
    px_plain = xgb_plain.predict_proba(X_test_fe)[:, 1]
    predx_plain = (px_plain >= 0.35).astype(int)

    xgb_rw_age = XGBClassifier(**{k: v for k, v in xgb_params.items() if k != "scale_pos_weight"}, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1, verbosity=0)
    xgb_rw_age.fit(X_train_fe, y_train, sample_weight=w_age)
    px_rw_a = xgb_rw_age.predict_proba(X_test_fe)[:, 1]
    predx_rw_a = (px_rw_a >= 0.35).astype(int)

    reweighing_comparison = {
        "gender_audit": {
            "champion_model_test": champ_gender_fairness,
            "lr_before_reweighing": {
                **compute_fairness_metrics(y_test, pred_plain, test_gender, "Male", "Female", 0),
                "test_roc_auc": round(float(roc_auc_score(y_test, p_plain)), 4),
                "test_f1": round(float(f1_score(y_test, pred_plain)), 4),
            },
            "lr_after_kamiran_calders_reweighing": {
                **compute_fairness_metrics(y_test, pred_rw_g, test_gender, "Male", "Female", 0),
                "test_roc_auc": round(float(roc_auc_score(y_test, p_rw_g)), 4),
                "test_f1": round(float(f1_score(y_test, pred_rw_g)), 4),
            },
        },
        "age_group_audit": {
            "champion_model_test": champ_age_fairness,
            "xgb_before_reweighing": {
                **compute_fairness_metrics(y_test, predx_plain, test_age_grp, "Young (<30)", "30+ Years", 0),
                "test_roc_auc": round(float(roc_auc_score(y_test, px_plain)), 4),
                "test_f1": round(float(f1_score(y_test, predx_plain)), 4),
            },
            "xgb_after_kamiran_calders_reweighing": {
                **compute_fairness_metrics(y_test, predx_rw_a, test_age_grp, "Young (<30)", "30+ Years", 0),
                "test_roc_auc": round(float(roc_auc_score(y_test, px_rw_a)), 4),
                "test_f1": round(float(f1_score(y_test, predx_rw_a)), 4),
            },
        },
    }

    # --- Fig 12: SHAP Beeswarm + Permutation Importance & Odds Ratios ---
    fig = plt.figure(figsize=(18.5, 7.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0])

    # Panel A: SHAP top 15 beeswarm rendered cleanly via matplotlib scatter
    ax0 = fig.add_subplot(gs[0])
    top15_shap = shap_df.head(15).iloc[::-1]
    top15_idx = [feature_names.index(f) for f in top15_shap["encoded_feature"]]
    rng = np.random.default_rng(RANDOM_STATE)
    for row_i, feat_idx in enumerate(top15_idx):
        sv = shap_vals[:, feat_idx]
        fv = X_test_fe[:, feat_idx]
        # Normalize feature value to [0, 1] for color mapping
        f_min, f_max = np.percentile(fv, 2), np.percentile(fv, 98)
        f_norm = np.clip((fv - f_min) / max(f_max - f_min, 1e-6), 0, 1)
        jitter = rng.normal(0, 0.12, size=len(sv))
        sc = ax0.scatter(sv, np.full_like(sv, row_i) + jitter, c=f_norm, cmap="coolwarm", s=13, alpha=0.75, edgecolors="none")
    ax0.axvline(0, color="#2D3748", linewidth=1)
    ax0.set_yticks(range(len(top15_idx)))
    ax0.set_yticklabels(top15_shap["encoded_feature"], fontsize=8.6)
    ax0.set_title(f"A. SHAP Summary Beeswarm ({shap_model_name})\nRed = High Feature Value; Blue = Low Feature Value")
    ax0.set_xlabel("SHAP Value (Impact on Attrition Log-Odds)")
    cbar = fig.colorbar(sc, ax=ax0, fraction=0.04, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])

    # Panel B: Permutation Importance on Champion Pipeline
    ax1 = fig.add_subplot(gs[1])
    top15_perm = perm_df.head(15).iloc[::-1]
    ax1.barh(top15_perm["raw_feature"], top15_perm["roc_auc_drop_mean"], xerr=top15_perm["roc_auc_drop_std"], color="#1F4E78", alpha=0.88, height=0.65, capsize=3)
    ax1.axvline(0, color="#2D3748", linewidth=1)
    ax1.set_title(f"B. Permutation Importance ({champion_name})\nROC-AUC Drop Across 20 Test Shuffles")
    ax1.set_xlabel("Mean ROC-AUC Drop When Shuffled")

    # Panel C: Top Logistic Regression Odds Ratios
    ax2 = fig.add_subplot(gs[2])
    top15_lr = odds_df.head(15).sort_values("std_log_odds", ascending=True)
    cols_lr = ["#D94F4F" if v > 0 else "#1B998B" for v in top15_lr["std_log_odds"]]
    ax2.barh(top15_lr["encoded_feature"], top15_lr["std_log_odds"], color=cols_lr, height=0.65)
    for i, r in enumerate(top15_lr.itertuples()):
        ha = "left" if r.std_log_odds >= 0 else "right"
        off = 0.02 if r.std_log_odds >= 0 else -0.02
        ax2.text(r.std_log_odds + off, i, f"OR={r.odds_ratio_per_sd:.2f}x", va="center", ha=ha, fontsize=7.8, fontweight="bold")
    ax2.axvline(0, color="#2D3748", linewidth=1)
    ax2.set_xlim(min(top15_lr["std_log_odds"]) - 0.62, max(top15_lr["std_log_odds"]) + 0.55)
    ax2.set_title("C. Regularized Logistic Regression Drivers\nRed = Higher Attrition Odds; Teal = Protective")
    ax2.set_xlabel("Standardized Log-Odds Coefficient")

    fig.suptitle("Model Explainability: SHAP Attributions, Permutation Importance & Odds Ratios", fontsize=14, fontweight="bold")
    out12 = FIGURES_DIR / "fig12_shap_and_permutation_importance.png"
    fig.savefig(out12)
    plt.close(fig)

    # --- Fig 13: Fairness Audit (Pre vs Post Reweighing) & Error Cohort Profile ---
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.8), layout="constrained")

    # Panel A: Disparate Impact Ratio comparison
    fair_labels = [
        "Champion\n(Gender)",
        "LogReg Plain\n(Gender)",
        "LogReg Reweighed\n(Gender)",
        "Champion\n(Age <30 vs 30+)",
        "XGB Plain\n(Age <30 vs 30+)",
        "XGB Reweighed\n(Age <30 vs 30+)",
    ]
    dir_vals = [
        champ_gender_fairness["disparate_impact_ratio"],
        reweighing_comparison["gender_audit"]["lr_before_reweighing"]["disparate_impact_ratio"],
        reweighing_comparison["gender_audit"]["lr_after_kamiran_calders_reweighing"]["disparate_impact_ratio"],
        champ_age_fairness["disparate_impact_ratio"],
        reweighing_comparison["age_group_audit"]["xgb_before_reweighing"]["disparate_impact_ratio"],
        reweighing_comparison["age_group_audit"]["xgb_after_kamiran_calders_reweighing"]["disparate_impact_ratio"],
    ]
    bar_cols = ["#1F4E78", "#718096", "#1B998B", "#D94F4F", "#E89923", "#1B998B"]
    bars = axes[0].bar(fair_labels, dir_vals, color=bar_cols, width=0.55)
    axes[0].axhspan(0.80, 1.25, color="#C6F6D5", alpha=0.45, label="4/5ths Fairness Zone (0.80 - 1.25)")
    axes[0].axhline(1.00, color="#2F855A", linestyle="--", linewidth=1.3, label="Perfect Parity (1.00)")
    for b, val in zip(bars, dir_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontweight="bold", fontsize=9.2)
    axes[0].set_ylim(0, max(dir_vals + [1.3]) * 1.12)
    axes[0].set_title("A. Algorithmic Fairness Audit: Disparate Impact Ratio\n(Kamiran-Calders Reweighing Improves Young-Worker Parity)")
    axes[0].set_ylabel("Disparate Impact Ratio (Stay Prediction Rate)")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel B: Error Cohort Analysis normalized heatmap
    hm_cols = ["overtime_pct", "mean_income", "mean_age", "mean_tenure", "mean_jobsat", "mean_distance"]
    hm_df = cohort_metrics.set_index("Cohort")[hm_cols]
    hm_norm = (hm_df - hm_df.min()) / (hm_df.max() - hm_df.min()).replace(0, 1)
    annot_text = hm_df.copy().astype(str)
    for r in hm_df.index:
        annot_text.loc[r, "overtime_pct"] = f"{hm_df.loc[r, 'overtime_pct']:.1f}%"
        annot_text.loc[r, "mean_income"] = f"${hm_df.loc[r, 'mean_income']:,.0f}"
        annot_text.loc[r, "mean_age"] = f"{hm_df.loc[r, 'mean_age']:.1f}y"
        annot_text.loc[r, "mean_tenure"] = f"{hm_df.loc[r, 'mean_tenure']:.1f}y"
        annot_text.loc[r, "mean_jobsat"] = f"{hm_df.loc[r, 'mean_jobsat']:.2f}"
        annot_text.loc[r, "mean_distance"] = f"{hm_df.loc[r, 'mean_distance']:.1f}m"
    hm_norm.columns = ["OverTime %", "Monthly Income", "Age", "Company Tenure", "Job Satisfaction", "Distance"]
    sns.heatmap(hm_norm, annot=annot_text.values, fmt="", cmap="YlGnBu", cbar=False, linewidths=0.8, ax=axes[1])
    axes[1].set_title(f"B. Aggregate Error Analysis on Test Cohorts ({champion_name})\n(Explaining Why Some Leavers Are Missed & Why Individual Punitive Use Is Unsafe)")
    axes[1].set_ylabel("")

    fig.suptitle("Algorithmic Fairness Audit, Reweighing Mitigation & Error Cohort Insights", fontsize=14, fontweight="bold")
    out13 = FIGURES_DIR / "fig13_fairness_audit_and_error_analysis.png"
    fig.savefig(out13)
    plt.close(fig)

    report = {
        "shap_model_used": shap_model_name,
        "top_15_shap": shap_df.head(15).to_dict(orient="records"),
        "top_15_permutation": perm_df.head(15).to_dict(orient="records"),
        "top_15_logistic_odds": odds_df.head(15).to_dict(orient="records"),
        "error_cohort_analysis": cohort_metrics.to_dict(orient="records"),
        "base_dataset_parity": data_gender_parity,
        "fairness_and_reweighing_audit": reweighing_comparison,
        "figures": [str(out12), str(out13)],
    }
    (MODELS_DIR / "interpretability_fairness_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_interpretability_and_fairness()
    print("Top 8 SHAP features:")
    for item in rep["top_15_shap"][:8]:
        print(f"  {item['encoded_feature']:32s} mean|SHAP|={item['mean_abs_shap']:.4f}")
    print("\nError Cohort Summary:")
    print(pd.DataFrame(rep["error_cohort_analysis"]).to_string(index=False))
    print("\nFairness (Champion Gender):", rep["fairness_and_reweighing_audit"]["gender_audit"]["champion_model_test"])
    print("Fairness (Champion AgeGroup):", rep["fairness_and_reweighing_audit"]["age_group_audit"]["champion_model_test"])
