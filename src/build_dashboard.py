"""
Builds the Sequential, Neutral-Palette, Judge-Ready HR Analytics Portal
(dashboard/hr_attrition_dashboard.html, dashboard/index.html, Deliverables/hr_attrition_dashboard.html):
  - Refined neutral architectural palette (warm alabaster, crisp white cards, charcoal ink,
    restrained slate/sage/terracotta accents, subtle hairline borders, light & dark modes).
  - Sequential 7-Stage Narrative Stepper (01 -> 07) with Previous/Next Stage flow
    designed specifically for step-by-step Datathon judge walkthroughs.
  - Interactive 10-Step Guided Website Tour ("Start Guided Tour").
  - Multi-Simulation Mode (Stage 06) with 3 interactive simulation labs + side-by-side
    saved scenario comparison:
      A. What-If Cohort Scenario Simulator (save & compare multiple custom scenarios)
      B. Live 1,470-Employee Workforce Policy Simulator (exact sklearn inference across all rows)
      C. Decision Threshold & Cost-Benefit Operating-Point Comparison (n=294 locked test)
"""
from __future__ import annotations

import json
import shutil

import joblib
import numpy as np
import pandas as pd

import config
from config import DASHBOARD_DIR, DATA_DIR, DELIVERABLES_DIR, MODELS_DIR


def verify_portal_inference_parity(portal_params: dict) -> None:
    """Assert that exact JS feature math matches sklearn LogisticRegression_Tuned pipeline to < 1e-5."""
    bundle = joblib.load(MODELS_DIR / "best_attrition_pipeline.joblib")
    prep = bundle["preprocessor_fe"]
    lr = bundle["fitted_models"]["LogisticRegression_Tuned"]

    sample = pd.read_csv(DATA_DIR / "ml_ready_hr_attrition.csv").drop(columns=["Attrition"]).iloc[:10]
    for col in sample.select_dtypes(include=["object", "string"]).columns:
        sample[col] = sample[col].astype(object)
    expected_probs = lr.predict_proba(prep.transform(sample))[:, 1]

    gb = portal_params["group_baselines"]
    travel_map = {"Non-Travel": 0.0, "Travel_Rarely": 1.0, "Travel_Frequently": 2.0}

    for idx in range(len(sample)):
        row = sample.iloc[idx].to_dict()
        ot = 1.0 if row["OverTime"] == "Yes" else 0.0
        tv = travel_map[row["BusinessTravel"]]
        sats = [row["EnvironmentSatisfaction"], row["JobSatisfaction"], row["RelationshipSatisfaction"], row["WorkLifeBalance"]]
        ov_sat = sum(sats) / 4.0
        sat_min = min(sats)
        prior_exp = max(row["TotalWorkingYears"] - row["YearsAtCompany"], 0.0)
        peer_med = gb["role_level_income_medians"].get(
            f"{row['JobRole']}||{int(row['JobLevel'])}",
            gb["role_income_medians"].get(row["JobRole"], gb["global_income_median"]),
        )
        lvl_promo = gb["level_promo_means"].get(str(int(row["JobLevel"])), gb["global_promo_mean"])

        fe_map = dict(row)
        fe_map.update({
            "TenureToExperienceRatio": row["YearsAtCompany"] / (row["TotalWorkingYears"] + 1.0),
            "PromotionStagnationRatio": row["YearsSinceLastPromotion"] / (row["YearsAtCompany"] + 1.0),
            "RoleStagnationRatio": row["YearsInCurrentRole"] / (row["YearsAtCompany"] + 1.0),
            "ManagerStabilityRatio": row["YearsWithCurrManager"] / (row["YearsAtCompany"] + 1.0),
            "AvgTenurePerCompany": row["TotalWorkingYears"] / (row["NumCompaniesWorked"] + 1.0),
            "PriorExperienceYears": prior_exp,
            "PriorJobHoppingRate": row["NumCompaniesWorked"] / (prior_exp + 1.0),
            "LogYearsAtCompany": float(np.log1p(row["YearsAtCompany"])),
            "LogTotalWorkingYears": float(np.log1p(row["TotalWorkingYears"])),
            "FirstYearTenureFlag": 1.0 if row["YearsAtCompany"] <= 1 else 0.0,
            "HighJobHopperFlag": 1.0 if row["NumCompaniesWorked"] >= 5 else 0.0,
            "IncomePerExperienceYear": row["MonthlyIncome"] / (row["TotalWorkingYears"] + 1.0),
            "IncomePerAge": row["MonthlyIncome"] / max(row["Age"], 18.0),
            "LogMonthlyIncome": float(np.log1p(row["MonthlyIncome"])),
            "OverallSatisfactionMean": ov_sat,
            "SatisfactionMin": sat_min,
            "LowRatingCount": float(sum(1 for v in [row["EnvironmentSatisfaction"], row["JobSatisfaction"], row["WorkLifeBalance"], row["JobInvolvement"]] if v == 1)),
            "EngagementComposite": row["JobInvolvement"] * ov_sat,
            "OverTimeFlag": ot,
            "BusinessTravelOrdinal": tv,
            "OverTime_x_LowWLB": ot * (5.0 - row["WorkLifeBalance"]),
            "OverTime_x_Distance": ot * row["DistanceFromHome"],
            "BurnoutRiskIndex": ot * (tv + 1.0) * (5.0 - row["WorkLifeBalance"]),
            "NoStockFlag": 1.0 if row["StockOptionLevel"] == 0 else 0.0,
            "NoStockAndOverTime": 1.0 if (row["StockOptionLevel"] == 0 and ot == 1.0) else 0.0,
            "FreqTravel_x_OverTime": 1.0 if (row["BusinessTravel"] == "Travel_Frequently" and ot == 1.0) else 0.0,
            "Single_x_OverTime": 1.0 if (row["MaritalStatus"] == "Single" and ot == 1.0) else 0.0,
            "EarlyCareerFlag": 1.0 if (row["TotalWorkingYears"] <= 3 and row["Age"] <= 28) else 0.0,
            "PromotionGapYears": row["YearsAtCompany"] - row["YearsSinceLastPromotion"],
            "IncomeToPeerMedianRatio": row["MonthlyIncome"] / max(peer_med, 1.0),
            "IncomeDiffFromPeerMedian": row["MonthlyIncome"] - peer_med,
            "PromoLagVsLevelMean": row["YearsSinceLastPromotion"] - lvl_promo,
        })

        vec = []
        for c, m, s in zip(portal_params["num_cols"], portal_params["num_mean"], portal_params["num_scale"]):
            vec.append((fe_map[c] - m) / s)
        vec.append((tv - portal_params["ord_travel_mean"]) / portal_params["ord_travel_scale"])
        for ohe_col in portal_params["ohe_feature_names"]:
            base_col, cat_val = ohe_col.split("_", 1)
            vec.append(1.0 if str(row[base_col]) == cat_val else 0.0)

        z = portal_params["intercept"] + sum(c * v for c, v in zip(portal_params["coef"], vec))
        manual_prob = 1.0 / (1.0 + np.exp(-z))
        diff = abs(manual_prob - expected_probs[idx])
        assert diff < 1e-5, f"Portal JS parity mismatch on row {idx}: {diff}"


def compute_roc_pr_points(y_true: np.ndarray, probs: np.ndarray, n_pts: int = 35):
    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y_true, probs)
    idx_roc = np.unique(np.linspace(0, len(fpr) - 1, min(n_pts, len(fpr)), dtype=int))
    roc_pts = [[round(float(fpr[i]), 3), round(float(tpr[i]), 3)] for i in idx_roc]
    prec, rec, _ = precision_recall_curve(y_true, probs)
    idx_pr = np.unique(np.linspace(0, len(rec) - 1, min(n_pts, len(rec)), dtype=int))
    pr_pts = [[round(float(rec[i]), 3), round(float(prec[i]), 3)] for i in idx_pr]
    return roc_pts, pr_pts


def build_dashboard() -> str:
    audit = json.loads((DATA_DIR / "data_audit_summary.json").read_text(encoding="utf-8"))
    stat_tests = json.loads((DATA_DIR / "eda_statistical_tests.json").read_text(encoding="utf-8"))
    modeling_res = json.loads((MODELS_DIR / "modeling_results.json").read_text(encoding="utf-8"))
    interp_res = json.loads((MODELS_DIR / "interpretability_fairness_report.json").read_text(encoding="utf-8"))
    portal_params = json.loads((MODELS_DIR / "portal_inference_params.json").read_text(encoding="utf-8"))
    model_tbl = pd.read_csv(MODELS_DIR / "model_comparison_table.csv")
    ablation_df = pd.read_csv(MODELS_DIR / "ablation_study.csv")
    all_oos_df = pd.read_csv(MODELS_DIR / "all_records_oof_predictions.csv")
    test_preds_df = pd.read_csv(MODELS_DIR / "test_predictions.csv")

    verify_portal_inference_parity(portal_params)

    def tenure_band(y):
        if y <= 1:
            return "0-1 yr"
        if y <= 3:
            return "2-3 yrs"
        if y <= 6:
            return "4-6 yrs"
        if y <= 10:
            return "7-10 yrs"
        return "11+ yrs"

    compact_records = []
    for _, r in all_oos_df.iterrows():
        compact_records.append({
            "d": r["Department"],
            "jr": r["JobRole"],
            "ef": r["EducationField"],
            "ot": r["OverTime"],
            "tb": tenure_band(int(r["YearsAtCompany"])),
            "bt": r["BusinessTravel"],
            "ms": r["MaritalStatus"],
            "g": r["Gender"],
            "edu": int(r["Education"]),
            "age": int(r["Age"]),
            "inc": int(r["MonthlyIncome"]),
            "dr": int(r["DailyRate"]),
            "hr": int(r["HourlyRate"]),
            "mr": int(r["MonthlyRate"]),
            "psh": int(r["PercentSalaryHike"]),
            "pr": int(r["PerformanceRating"]),
            "lvl": int(r["JobLevel"]),
            "js": int(r["JobSatisfaction"]),
            "es": int(r["EnvironmentSatisfaction"]),
            "rs": int(r["RelationshipSatisfaction"]),
            "ji": int(r["JobInvolvement"]),
            "wlb": int(r["WorkLifeBalance"]),
            "stk": int(r["StockOptionLevel"]),
            "dist": int(r["DistanceFromHome"]),
            "ncw": int(r["NumCompaniesWorked"]),
            "twy": int(r["TotalWorkingYears"]),
            "tr": int(r["TrainingTimesLastYear"]),
            "ten": int(r["YearsAtCompany"]),
            "yir": int(r["YearsInCurrentRole"]),
            "ysp": int(r["YearsSinceLastPromotion"]),
            "ywm": int(r["YearsWithCurrManager"]),
            "y": int(r["Attrition"]),
            "p": round(float(r["PredictedRiskProb"]), 4),
            "tier": str(r["PredictedRiskTier"]),
        })

    champ_name = modeling_res["champion_model"]
    champ_col = f"prob_{champ_name}"
    champ_cv_auc = modeling_res["cv_results"][champ_name]["cv_roc_auc_mean"]
    champ_cv_pr = modeling_res["cv_results"][champ_name]["cv_pr_auc_mean"]
    champ_test_res = modeling_res["test_results"][champ_name]["at_oof_f1_opt"]
    champ_test_50 = modeling_res["test_results"][champ_name]["at_0_50"]
    champ_test_auc = champ_test_res["roc_auc"]
    champ_t_opt = modeling_res["cv_results"][champ_name]["oof_thresholds"]["f1_optimal"]
    imp_best_r2 = audit["predictive_imputation_benchmark"]["benchmark_results"][0]["per_field"]["MonthlyIncome"]["r2"]
    age_dir_plain = interp_res["fairness_and_reweighing_audit"]["age_group_audit"]["xgb_before_reweighing"]["disparate_impact_ratio"]
    age_dir_rw = interp_res["fairness_and_reweighing_audit"]["age_group_audit"]["xgb_after_kamiran_calders_reweighing"]["disparate_impact_ratio"]
    pr_lift = round(champ_test_res["pr_auc"] / 0.16, 1)

    test_stream = [
        {"y": int(r["ActualAttrition"]), "p": round(float(r[champ_col]), 4)}
        for _, r in test_preds_df.iterrows()
    ]

    y_test_arr = test_preds_df["ActualAttrition"].to_numpy(dtype=int)
    curves = {}
    for m in [
        champ_name,
        "WeightedSoftVoting_Ensemble",
        "CatBoost_Tuned",
        "XGBoost_Tuned",
        "AdaBoost_Baseline",
        "LogisticRegression_RawBaseline",
    ]:
        col = f"prob_{m}"
        if col in test_preds_df.columns:
            rp, pp = compute_roc_pr_points(y_test_arr, test_preds_df[col].to_numpy(dtype=float))
            curves[m] = {"roc": rp, "pr": pp}

    payload = {
        "records": compact_records,
        "models": model_tbl.to_dict(orient="records"),
        "ablation": ablation_df.to_dict(orient="records"),
        "champion": champ_name,
        "champion_thresholds": modeling_res["cv_results"][champ_name]["oof_thresholds"],
        "test_stream": test_stream,
        "curves": curves,
        "shap": interp_res["top_15_shap"][:10],
        "perm": interp_res["top_15_permutation"][:10],
        "odds": interp_res["top_15_logistic_odds"][:12],
        "error_cohorts": interp_res["error_cohort_analysis"],
        "fairness": interp_res["fairness_and_reweighing_audit"],
        "imputation": audit["predictive_imputation_benchmark"],
        "stat_cat": stat_tests["categorical_chi2_tests"][:10],
        "stat_num": stat_tests["numeric_mann_whitney_tests"][:10],
        "inference": portal_params,
    }
    payload_json = (
        json.dumps(payload, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';" />
<link rel="icon" href="data:," />
<title>Workforce Attrition Intelligence — Sequential Judge Portal</title>
<style>
  :root {{
    --bg: #f6f6f4;
    --surface: #ffffff;
    --surface-subtle: #fafaf8;
    --border: #e5e5e0;
    --border-strong: #d4d4cd;
    --ink: #18181b;
    --ink-soft: #3f3f46;
    --muted: #71717a;
    --accent: #27272a;
    --sage: #2f6f62;
    --sage-bg: #eef6f4;
    --stone-blue: #3b5978;
    --stone-blue-bg: #f0f4f8;
    --terracotta: #a94438;
    --terracotta-bg: #fbf2f1;
    --amber-muted: #9a6726;
    --amber-bg: #faf6ee;
    --shadow: 0 1px 3px rgba(24, 24, 27, 0.05), 0 1px 2px rgba(24, 24, 27, 0.03);
  }}
  [data-theme="dark"] {{
    --bg: #121316;
    --surface: #1a1c20;
    --surface-subtle: #22252b;
    --border: #2c3038;
    --border-strong: #3b404b;
    --ink: #f4f4f5;
    --ink-soft: #d4d4d8;
    --muted: #9ca3af;
    --accent: #e4e4e7;
    --sage: #5ea394;
    --sage-bg: rgba(94, 163, 148, 0.14);
    --stone-blue: #7aa0c4;
    --stone-blue-bg: rgba(122, 160, 196, 0.14);
    --terracotta: #d9776c;
    --terracotta-bg: rgba(217, 119, 108, 0.14);
    --amber-muted: #d4a359;
    --amber-bg: rgba(212, 163, 89, 0.14);
    --shadow: 0 2px 8px rgba(0, 0, 0, 0.28);
  }}
  * {{ box-sizing: border-box; }}
  code {{ font-family: ui-monospace, Consolas, monospace; font-size: 0.88em; background: var(--surface-subtle); padding: 1px 5px; border-radius: 4px; border: 1px solid var(--border); }}
  body {{
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}
  /* Top Header */
  .topbar {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }}
  .topbar-inner {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 14px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand {{ display: flex; flex-direction: column; }}
  .brand-kicker {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .brand-title {{
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.015em;
  }}
  .top-actions {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
  .btn {{
    padding: 7px 14px;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink);
    transition: background 0.15s, border-color 0.15s;
  }}
  .btn:hover {{ background: var(--surface-subtle); }}
  .btn-primary {{
    background: var(--accent);
    color: var(--surface);
    border-color: var(--accent);
  }}
  .btn-primary:hover {{ opacity: 0.9; }}
  .btn-sage {{
    background: var(--sage);
    color: #fff;
    border-color: var(--sage);
  }}
  .btn-sage:hover {{ opacity: 0.92; }}

  /* Sequential Stepper Bar */
  .stepper-wrap {{
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
  }}
  .stepper {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    gap: 6px;
    overflow-x: auto;
  }}
  .step-pill {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 13px;
    border-radius: 8px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 0.81rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s;
  }}
  .step-pill:hover {{ background: var(--surface); color: var(--ink); border-color: var(--border); }}
  .step-pill.active {{
    background: var(--surface);
    color: var(--ink);
    border-color: var(--border-strong);
    box-shadow: var(--shadow);
  }}
  .step-num {{
    width: 22px;
    height: 22px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
    background: var(--border);
    color: var(--ink-soft);
  }}
  .step-pill.active .step-num {{
    background: var(--accent);
    color: var(--surface);
  }}
  .step-pill.visited .step-num {{
    background: var(--sage-bg);
    color: var(--sage);
  }}

  /* Main Container */
  .container {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 26px 24px 56px;
  }}
  .stage {{ display: none; }}
  .stage.active {{ display: block; animation: fadeIn 0.2s ease; }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}

  .stage-header {{
    margin-bottom: 22px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .stage-eyebrow {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--sage);
    margin-bottom: 4px;
  }}
  .stage-title {{
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .stage-desc {{
    margin: 6px 0 0;
    font-size: 0.92rem;
    color: var(--muted);
    max-width: 780px;
  }}

  /* Cards & Grids */
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 20px; margin-bottom: 20px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-bottom: 20px; }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
  }}
  .card-title {{
    margin: 0 0 14px;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }}
  .tag {{
    font-size: 0.71rem;
    font-weight: 600;
    padding: 2px 9px;
    border-radius: 999px;
    background: var(--surface-subtle);
    color: var(--muted);
    border: 1px solid var(--border);
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: var(--shadow);
  }}
  .kpi-lbl {{ font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; color: var(--ink); margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--muted); }}

  /* Notice Callout */
  .callout {{
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-left: 3px solid var(--stone-blue);
    border-radius: 8px;
    padding: 13px 16px;
    font-size: 0.85rem;
    color: var(--ink-soft);
    margin-bottom: 20px;
  }}
  .callout.warn {{ border-left-color: var(--terracotta); background: var(--terracotta-bg); }}
  .callout.sage {{ border-left-color: var(--sage); background: var(--sage-bg); }}

  /* Filter & Form Inputs */
  .filter-bar {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 20px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px;
    align-items: end;
    box-shadow: var(--shadow);
  }}
  .fg label {{
    display: block;
    font-size: 0.71rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 4px;
  }}
  .fg select, .fg input[type="number"], .fg input[type="text"] {{
    width: 100%;
    padding: 7px 10px;
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    background: var(--surface-subtle);
    color: var(--ink);
    font-size: 0.84rem;
  }}
  input[type="range"] {{ width: 100%; accent-color: var(--stone-blue); }}

  /* Tables */
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; font-variant-numeric: tabular-nums; }}
  th {{ background: var(--surface-subtle); color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 700; }}
  tr.champ-row {{ background: var(--stone-blue-bg); font-weight: 700; }}

  /* Horizontal Bars */
  .bar-row {{ display: grid; grid-template-columns: 175px 1fr 95px; gap: 10px; align-items: center; margin-bottom: 9px; font-size: 0.82rem; }}
  .bar-lbl {{ font-weight: 600; color: var(--ink-soft); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-trk {{ background: var(--surface-subtle); height: 15px; border-radius: 4px; overflow: hidden; border: 1px solid var(--border); }}
  .bar-fill {{ height: 100%; border-radius: 3px; transition: width 0.25s ease; }}
  .bar-val {{ text-align: right; font-weight: 600; color: var(--ink-soft); font-variant-numeric: tabular-nums; }}

  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
  .pill-sage {{ background: var(--sage-bg); color: var(--sage); }}
  .pill-terra {{ background: var(--terracotta-bg); color: var(--terracotta); }}
  .pill-amber {{ background: var(--amber-bg); color: var(--amber-muted); }}

  /* Simulation Mode Sub-Tabs */
  .sim-tabs {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
  }}
  .sim-tab {{
    padding: 8px 16px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .sim-tab.active {{
    background: var(--accent);
    color: var(--surface);
    border-color: var(--accent);
  }}
  .sim-pane {{ display: none; }}
  .sim-pane.active {{ display: block; }}
  .preset-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .preset-btn {{
    padding: 5px 11px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--surface-subtle);
    color: var(--ink-soft);
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .preset-btn:hover {{ background: var(--stone-blue-bg); border-color: var(--stone-blue); color: var(--stone-blue); }}
  .sim-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .sim-card {{
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 13px 15px;
    position: relative;
  }}
  .sim-card.best {{ border-color: var(--sage); background: var(--sage-bg); }}
  .sim-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; }}
  .cm-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }}
  .cm-box {{ border-radius: 8px; padding: 12px; text-align: center; border: 1px solid var(--border); background: var(--surface-subtle); }}
  .cm-n {{ font-size: 1.45rem; font-weight: 700; color: var(--ink); }}
  .cm-l {{ font-size: 0.75rem; font-weight: 600; color: var(--muted); }}
  .heatmap-grid {{ display: grid; grid-template-columns: 110px repeat(4, 1fr); gap: 6px; font-size: 0.8rem; text-align: center; }}
  .hm-cell {{ padding: 10px 6px; border-radius: 6px; font-weight: 700; color: #fff; }}

  /* Sequential Footer Navigation */
  .stage-footer {{
    margin-top: 28px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }}

  /* Tooltip & Guided Tour */
  #svgTooltip {{
    position: fixed;
    pointer-events: none;
    background: #18181b;
    color: #fafafa;
    padding: 7px 11px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 500;
    box-shadow: 0 6px 18px rgba(0,0,0,0.22);
    z-index: 9999;
    display: none;
    max-width: 260px;
  }}
  #tourBackdrop {{
    position: fixed; inset: 0; background: rgba(24, 24, 27, 0.52); z-index: 9000; display: none;
  }}
  .tour-highlight {{
    position: relative;
    z-index: 9005 !important;
    box-shadow: 0 0 0 3px var(--sage), 0 12px 32px rgba(24, 24, 27, 0.28) !important;
    border-radius: 10px;
  }}
  #tourCard {{
    position: fixed;
    bottom: 24px;
    right: 24px;
    width: min(440px, calc(100vw - 32px));
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-top: 3px solid var(--sage);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 20px 44px rgba(0,0,0,0.25);
    z-index: 9010;
    display: none;
  }}
  .tour-kicker {{ font-size: 0.71rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--sage); }}
  #tourTitle {{ margin: 4px 0 6px; font-size: 1.04rem; font-weight: 700; }}
  #tourBody {{ font-size: 0.86rem; color: var(--ink-soft); margin-bottom: 14px; }}
  .tour-prog {{ height: 4px; background: var(--surface-subtle); border-radius: 999px; margin-bottom: 12px; overflow: hidden; }}
  .tour-prog-fill {{ height: 100%; background: var(--sage); transition: width 0.25s; }}
  @media (max-width: 760px) {{
    .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div id="svgTooltip"></div>
<div id="tourBackdrop"></div>
<div id="tourCard">
  <div class="tour-kicker" id="tourKicker">STEP 1 OF 10</div>
  <h4 id="tourTitle">Welcome</h4>
  <div class="tour-prog"><div class="tour-prog-fill" id="tourProgFill"></div></div>
  <div id="tourBody"></div>
  <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
    <button class="btn" onclick="endTour()">Close Tour</button>
    <div style="display:flex; gap:8px;">
      <button class="btn" id="tourPrevBtn" onclick="prevTourStep()">Back</button>
      <button class="btn btn-primary" id="tourNextBtn" onclick="nextTourStep()">Next &rarr;</button>
    </div>
  </div>
</div>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <span class="brand-kicker">Interdisciplinary Datathon 2026 &bull; Domain F: Human Resources</span>
      <span class="brand-title">Workforce Attrition &amp; Retention Intelligence Portal</span>
    </div>
    <div class="top-actions">
      <button class="btn btn-sage" onclick="startTour()">Start Guided Tour</button>
      <button class="btn" onclick="goStage(5)">Jump to Simulation Mode</button>
      <button class="btn" id="themeBtn" onclick="toggleTheme()">Dark Mode</button>
    </div>
  </div>
  <div class="stepper-wrap">
    <nav class="stepper" id="stepperNav">
      <button class="step-pill active" onclick="goStage(0)"><span class="step-num">01</span> Problem &amp; Provenance</button>
      <button class="step-pill" onclick="goStage(1)"><span class="step-num">02</span> Cleaning &amp; Imputation</button>
      <button class="step-pill" onclick="goStage(2)"><span class="step-num">03</span> Exploratory Insights</button>
      <button class="step-pill" onclick="goStage(3)"><span class="step-num">04</span> ML Models &amp; Evaluation</button>
      <button class="step-pill" onclick="goStage(4)"><span class="step-num">05</span> Explainability &amp; Fairness</button>
      <button class="step-pill" onclick="goStage(5)"><span class="step-num">06</span> Multi-Simulation Lab</button>
      <button class="step-pill" onclick="goStage(6)"><span class="step-num">07</span> Playbook &amp; Safeguards</button>
    </nav>
  </div>
</header>

<main class="container">
  <!-- STAGE 01: PROBLEM & PROVENANCE -->
  <section class="stage active" id="stage0">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 01 of 07 &bull; Framing &amp; Multi-Source Collection</div>
        <h2 class="stage-title">Problem Statement, Data Provenance &amp; Deduplication</h2>
        <p class="stage-desc">Understanding workforce attrition patterns across roles, workload, tenure, and compensation to guide supportive organization-level retention planning.</p>
      </div>
      <span class="tag">1,470 Canonical Records &bull; 35 Raw Variables</span>
    </div>

    <div class="callout warn" id="tourEthics">
      <strong>Synthetic Benchmark &amp; Ethical Boundary:</strong> Both workspace datasets come from IBM&rsquo;s fictional/synthetic HR Analytics benchmark (not real IBM employee records). All model insights support <strong>aggregate workforce retention planning only</strong> &mdash; individual employee profiling or punitive employment action is strictly prohibited.
    </div>

    <div class="kpi-row" id="tourExecKPIs">
      <div class="kpi"><div class="kpi-lbl">Canonical Records</div><div class="kpi-val">1,470</div><div class="kpi-sub">1,470 cross-file duplicates removed</div></div>
      <div class="kpi"><div class="kpi-lbl">Baseline Attrition</div><div class="kpi-val">16.12%</div><div class="kpi-sub">237 attrited vs 1,233 retained (5.2:1)</div></div>
      <div class="kpi"><div class="kpi-lbl">Champion CV AUC</div><div class="kpi-val">{champ_cv_auc:.4f}</div><div class="kpi-sub">{champ_name} (Test {champ_test_auc:.4f})</div></div>
      <div class="kpi"><div class="kpi-lbl">MICE Imputation R&sup2;</div><div class="kpi-val">{imp_best_r2:.3f}</div><div class="kpi-sub">MonthlyIncome predictive recovery</div></div>
    </div>

    <div class="card" id="tourPipelineSvg" style="margin-bottom:20px;">
      <div class="card-title">End-to-End Zero-Leakage Data Science Pipeline <span class="tag">Architecture Flow</span></div>
      <div id="svgPipelineFlow"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">Multi-Folder Source Reconciliation <span class="tag">SHA-256 Verified</span></div>
        <table>
          <thead><tr><th>Source File</th><th>Shape</th><th>Verification Result</th></tr></thead>
          <tbody>
            <tr><td><code>archive/WA_Fn-UseC_-HR-Employee-Attrition.csv</code></td><td>1,470 &times; 35</td><td>SHA-256 <code>a5c31e38...7659</code></td></tr>
            <tr><td><code>employee-attrition-aif360-master/data/emp_attrition.csv</code></td><td>1,470 &times; 35</td><td>Byte-for-byte identical</td></tr>
            <tr><td><strong>Deduplicated Canonical Union</strong></td><td><strong>1,470 &times; 35</strong></td><td><span class="pill pill-sage">1,470 duplicates removed</span></td></tr>
          </tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-title">Target Class Balance &amp; Caution Fields <span class="tag">Donut Overview</span></div>
        <div id="svgDonutStage1"></div>
      </div>
    </div>
    <div class="stage-footer">
      <span class="tag">Sequential Judge Walkthrough &bull; 1 / 7</span>
      <button class="btn btn-primary" onclick="goStage(1)">Next: 02 Cleaning &amp; Imputation &rarr;</button>
    </div>
  </section>

  <!-- STAGE 02: CLEANING & IMPUTATION -->
  <section class="stage" id="stage1">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 02 of 07 &bull; Data Hygiene &amp; Value Prediction</div>
        <h2 class="stage-title">Data Quality Audit, Duplicate Removal &amp; Predictive Imputation</h2>
        <p class="stage-desc">Inspecting anomalies, verifying domain invariants, dropping non-informative fields, and benchmarking predictive missing-value recovery strictly inside training folds.</p>
      </div>
      <span class="tag">0 Missing Cells &bull; 5 Domain Invariants Passed</span>
    </div>

    <div class="grid-2">
      <div class="card" id="tourImputeChart">
        <div class="card-title">Predictive Missing-Value Imputation Benchmark <span class="tag">12% Masked Train Split</span></div>
        <div id="svgImputeBars"></div>
        <p style="font-size:0.82rem; color:var(--muted); margin:10px 0 0;">
          <strong>IterativeImputer (BayesianRidge MICE)</strong> predicts missing numeric HR values from correlated attributes (<code>MonthlyIncome</code> R&sup2;={imp_best_r2:.3f}, RMSE $1,400) vs Median Imputation (R&sup2;=-0.116, RMSE $4,415), and is embedded directly inside our sklearn pipeline.
        </p>
      </div>
      <div class="card">
        <div class="card-title">Data Quality &amp; Caution-Field Governance <span class="tag">35 &rarr; 30 Clean Features</span></div>
        <table>
          <thead><tr><th>Check / Field</th><th>Observed Audit</th><th>Action Taken</th></tr></thead>
          <tbody>
            <tr><td>Missing Values (51,450 cells)</td><td>0 missing entries</td><td>BayesianRidge MICE embedded in pipeline</td></tr>
            <tr><td>Intra-File &amp; ID Duplicates</td><td>0 row dups, 0 feature collisions</td><td>Confirmed unique canonical employees</td></tr>
            <tr><td><code>EmployeeCount</code>, <code>Over18</code>, <code>StandardHours</code></td><td>Constant (<code>1</code>, <code>'Y'</code>, <code>80</code>)</td><td>Dropped (zero variance)</td></tr>
            <tr><td><code>EmployeeNumber</code></td><td>Arbitrary ID (1..2068)</td><td>Dropped from ML; audit trace only</td></tr>
            <tr><td><code>PerformanceRating</code></td><td>Only <code>3</code> &amp; <code>4</code> exist (1 &amp; 2 absent)</td><td>Documented caution attribute</td></tr>
            <tr><td>Chronological Invariants (5 checks)</td><td>0 violations (<code>YearsAtCompany &le; TotalYears</code>)</td><td>Verified logical consistency</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Out-of-Sample Predicted Workforce Risk Tiers Across Full Organization <span class="tag">n = 1,470 (Zero-Leakage OOF + Test)</span></div>
      <div class="grid-2" style="margin-bottom:0;">
        <div id="svgPieRiskStage2"></div>
        <div style="display:flex; flex-direction:column; justify-content:center; gap:10px;">
          <div class="callout sage" style="margin-bottom:0;">
            <strong>How Full-Workforce Predictions Were Computed Safely:</strong> Every training record (1,176) receives its probability from out-of-fold cross-validation (<code>StratifiedKFold</code>), while the locked holdout (294) receives predictions once from the trained Champion pipeline &mdash; ensuring zero in-sample overfitting.
          </div>
          <div id="svgDonutDeptStage2"></div>
        </div>
      </div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(0)">&larr; Previous: 01 Provenance</button>
      <button class="btn btn-primary" onclick="goStage(2)">Next: 03 Exploratory Insights &rarr;</button>
    </div>
  </section>

  <!-- STAGE 03: EXPLORATORY INSIGHTS -->
  <section class="stage" id="stage2">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 03 of 07 &bull; Visual &amp; Statistical EDA</div>
        <h2 class="stage-title">Exploratory Data Analysis &amp; Hypothesis Testing</h2>
        <p class="stage-desc">Filter any workforce slice interactively to examine role hotspots, overtime strain, tenure cliffs, income gaps, and statistical significance.</p>
      </div>
      <span class="tag">Chi-Square &amp; Mann-Whitney U Validated</span>
    </div>

    <div class="filter-bar" id="tourFilters">
      <div class="fg"><label>Department</label><select id="fDept" onchange="updateEDA()"></select></div>
      <div class="fg"><label>Job Role</label><select id="fRole" onchange="updateEDA()"></select></div>
      <div class="fg"><label>OverTime</label><select id="fOT" onchange="updateEDA()"><option value="ALL">All</option><option value="Yes">Yes</option><option value="No">No</option></select></div>
      <div class="fg"><label>Tenure Band</label><select id="fTen" onchange="updateEDA()"><option value="ALL">All</option><option value="0-1 yr">0-1 yr</option><option value="2-3 yrs">2-3 yrs</option><option value="4-6 yrs">4-6 yrs</option><option value="7-10 yrs">7-10 yrs</option><option value="11+ yrs">11+ yrs</option></select></div>
      <div class="fg"><label>Risk Tier</label><select id="fTier" onchange="updateEDA()"><option value="ALL">All Tiers</option><option value="High Risk">High Risk</option><option value="Elevated Risk">Elevated Risk</option><option value="Moderate Risk">Moderate Risk</option><option value="Low Risk">Low Risk</option></select></div>
      <div><button class="btn" style="width:100%;" onclick="resetFilters()">Reset Filters</button></div>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="kpi-lbl">Cohort Headcount</div><div class="kpi-val" id="kHead">-</div><div class="kpi-sub">Matching current filters</div></div>
      <div class="kpi"><div class="kpi-lbl">Cohort Attrition Rate</div><div class="kpi-val" id="kRate">-</div><div class="kpi-sub" id="kRateSub">-</div></div>
      <div class="kpi"><div class="kpi-lbl">OverTime Share</div><div class="kpi-val" id="kOT">-</div><div class="kpi-sub">2.93&times; risk multiplier</div></div>
      <div class="kpi"><div class="kpi-lbl">Mean Monthly Income</div><div class="kpi-val" id="kInc">-</div><div class="kpi-sub" id="kIncSub">-</div></div>
    </div>

    <div class="grid-2">
      <div class="card"><div class="card-title">Attrition Rate &amp; Volume by Job Role <span class="tag">Filtered</span></div><div id="barJobRoles"></div></div>
      <div class="card"><div class="card-title">Mean Monthly Income by Education &amp; Attrition <span class="tag">Grouped Bars</span></div><div id="svgGroupedEdu"></div></div>
    </div>

    <div class="grid-2">
      <div class="card" id="tourScatter"><div class="card-title">Age vs Monthly Income Scatter Explorer <span class="tag">Hover Points</span></div><div id="svgScatterAgeIncome"></div></div>
      <div class="card">
        <div class="card-title">OverTime &times; Work-Life Balance Heatmap <span class="tag">Attrition %</span></div>
        <div id="burnoutHeatmap" style="margin-bottom:18px;"></div>
        <div class="card-title" style="margin-top:8px;">Commute Distance by Job Role (Leave vs Stay)</div>
        <div id="barCommuteRole"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card"><div class="card-title">Top Categorical Tests (Chi-Square &amp; Cram&eacute;r&rsquo;s V)</div><table id="tblStatCat"></table></div>
      <div class="card"><div class="card-title">Top Numeric Tests (Mann-Whitney U &amp; Rank-Biserial r)</div><table id="tblStatNum"></table></div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(1)">&larr; Previous: 02 Cleaning</button>
      <button class="btn btn-primary" onclick="goStage(3)">Next: 04 ML Models &amp; Evaluation &rarr;</button>
    </div>
  </section>

  <!-- STAGE 04: ML MODELS & EVALUATION -->
  <section class="stage" id="stage3">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 04 of 07 &bull; Zero-Leakage Modeling &amp; Benchmarking</div>
        <h2 class="stage-title">Feature Engineering Ablation, 15-Model Benchmark &amp; Test Curves</h2>
        <p class="stage-desc">Comparing linear, bagging, gradient boosted (XGBoost, LightGBM, CatBoost), neural, SVM, and meta-ensemble models under strict stratified CV isolation.</p>
      </div>
      <span class="tag">Champion: {champ_name}</span>
    </div>

    <div class="callout sage">
      <strong>Why Regularized ElasticNet Logistic Regression Won ({champ_cv_auc:.4f} CV AUC / {champ_test_auc:.4f} Test AUC):</strong> With 81 domain &amp; peer-relative engineered features (<code>FirstYearTenureFlag</code>, <code>NoStockFlag</code>, <code>LowRatingCount</code>, <code>BurnoutRiskIndex</code>, <code>IncomeToPeerMedianRatio</code>) across 1,176 training rows, ElasticNet (C=0.254, l1_ratio=0.708) captures smooth additive risk without overfitting and achieves the lowest Brier score (<strong>{champ_test_res['brier_score']:.4f}</strong>).
    </div>

    <div class="grid-2" id="tourCurves">
      <div class="card"><div class="card-title">Locked Test ROC Curves (n = 294) <span class="tag">Interactive</span></div><div id="svgROC"></div></div>
      <div class="card"><div class="card-title">Locked Test Precision-Recall Curves ({pr_lift}&times; Lift) <span class="tag">Imbalanced Focus</span></div><div id="svgPR"></div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">15-Model Zero-Leakage Leaderboard <span class="tag">Sorted by CV AUC</span></div>
        <div style="overflow-x:auto;"><table id="tblModels"></table></div>
      </div>
      <div class="card">
        <div class="card-title">Feature Engineering &amp; Imbalance Ablation (5-Fold CV) <span class="tag">ROC-AUC &amp; PR-AUC</span></div>
        <div id="svgAblation"></div>
        <p style="font-size:0.81rem; color:var(--muted); margin-top:10px;">
          Domain feature engineering lifted Logistic Regression CV PR-AUC from <strong>0.6534 &rarr; 0.6900 (+0.0366)</strong>. Preserving natural priors + OOF threshold tuning outperformed SMOTE on calibration.
        </p>
      </div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(2)">&larr; Previous: 03 Exploratory Insights</button>
      <button class="btn btn-primary" onclick="goStage(4)">Next: 05 Explainability &amp; Fairness &rarr;</button>
    </div>
  </section>

  <!-- STAGE 05: EXPLAINABILITY & FAIRNESS -->
  <section class="stage" id="stage4">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 05 of 07 &bull; Interpretability, Error Cohorts &amp; AIF360 Fairness</div>
        <h2 class="stage-title">Model Explainability, Error Radar &amp; Bias Mitigation Audit</h2>
        <p class="stage-desc">Triangulating feature drivers via Permutation Importance, CatBoost SHAP, and Logistic Odds Ratios, alongside cohort error profiling and Kamiran-Calders Reweighing.</p>
      </div>
      <span class="tag">Gender &amp; Age 4/5ths Parity Audit</span>
    </div>

    <div class="grid-2">
      <div class="card"><div class="card-title">Standardized Logistic Odds Ratios <span class="tag">Global Direction</span></div><div id="barOdds"></div></div>
      <div class="card"><div class="card-title">CatBoost Mean |SHAP| Attributions <span class="tag">Non-Linear</span></div><div id="barSHAP"></div></div>
    </div>

    <div class="grid-2">
      <div class="card" id="tourRadar">
        <div class="card-title">6-Axis Error Cohort Radar (Test Set TP / FN / FP / TN) <span class="tag">Cohort Limits</span></div>
        <div id="svgRadar"></div>
      </div>
      <div class="card" id="tourFairness">
        <div class="card-title">Algorithmic Fairness 4/5ths Audit &amp; Reweighing <span class="tag">AIF360</span></div>
        <div id="svgFairness"></div>
        <table id="tblFairness" style="margin-top:10px;"></table>
        <p style="font-size:0.8rem; color:var(--muted); margin:10px 0 0;">
          Gender passes parity natively (DIR = 1.005). Age &lt;30 flags disparity ({age_dir_plain:.3f}) due to higher early-career turnover; Kamiran-Calders Reweighing restores Age parity to <strong>{age_dir_rw:.3f}</strong> inside [0.80, 1.25] while improving XGBoost Test AUC!
        </p>
      </div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(3)">&larr; Previous: 04 ML Models</button>
      <button class="btn btn-primary" onclick="goStage(5)">Next: 06 Multi-Simulation Lab &rarr;</button>
    </div>
  </section>

  <!-- STAGE 06: MULTI-SIMULATION LAB -->
  <section class="stage" id="stage5">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 06 of 07 &bull; Interactive Simulation Mode</div>
        <h2 class="stage-title">Multi-Scenario Workforce Simulation Lab</h2>
        <p class="stage-desc">Run, save, and compare multiple hypothetical cohort scenarios, organization-wide policy simulations across all 1,470 employees, and decision-threshold operating points.</p>
      </div>
      <span class="tag">Exact Sklearn Math &bull; Multi-Run Compare</span>
    </div>

    <div class="sim-tabs" id="tourSimTabs">
      <button class="sim-tab active" onclick="switchSimPane('simA', this)">A. Cohort Scenario Comparison (Save Multiple Runs)</button>
      <button class="sim-tab" onclick="switchSimPane('simB', this)">B. Org-Wide Policy Simulator (All 1,470 Employees)</button>
      <button class="sim-tab" onclick="switchSimPane('simC', this)">C. Decision Threshold &amp; ROI Operating Points</button>
    </div>

    <!-- SIM A: Cohort Scenario + Multi-Scenario Comparison -->
    <div class="sim-pane active" id="simA">
      <div class="preset-row">
        <span style="font-size:0.78rem; font-weight:700; color:var(--muted); align-self:center;">Load Preset:</span>
        <button class="preset-btn" onclick="applyCohortPreset('sales_high')">High-Risk Sales Rep</button>
        <button class="preset-btn" onclick="applyCohortPreset('lab_burnout')">Burnout Lab Tech</button>
        <button class="preset-btn" onclick="applyCohortPreset('early_hire')">First-Year Hire</button>
        <button class="preset-btn" onclick="applyCohortPreset('balanced_safe')">Balanced Retention Target</button>
      </div>

      <div class="grid-2" id="tourPredictor">
        <div class="card">
          <div class="card-title">Configure Hypothetical Cohort Scenario <span class="tag">Live Parameters</span></div>
          <div class="sim-grid">
            <div class="fg" style="grid-column:span 2;"><label>Scenario Label</label><input type="text" id="pName" value="Custom Scenario" maxlength="60" /></div>
            <div class="fg"><label>Job Role</label><select id="pRole" onchange="runLivePredictor()"></select></div>
            <div class="fg"><label>Department</label><select id="pDept" onchange="runLivePredictor()"><option>Sales</option><option>Research & Development</option><option>Human Resources</option></select></div>
            <div class="fg"><label>OverTime</label><select id="pOT" onchange="runLivePredictor()"><option value="Yes">Yes</option><option value="No">No</option></select></div>
            <div class="fg"><label>Business Travel</label><select id="pTravel" onchange="runLivePredictor()"><option>Travel_Frequently</option><option>Travel_Rarely</option><option>Non-Travel</option></select></div>
            <div class="fg"><label>Marital Status</label><select id="pMar" onchange="runLivePredictor()"><option>Single</option><option>Married</option><option>Divorced</option></select></div>
            <div class="fg"><label>Age (<span id="pAgeLbl">27</span>)</label><input type="range" id="pAge" min="18" max="60" value="27" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Monthly Income ($<span id="pIncLbl">2800</span>)</label><input type="range" id="pInc" min="1100" max="19000" step="100" value="2800" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Job Level (<span id="pLvlLbl">1</span>)</label><input type="range" id="pLvl" min="1" max="5" value="1" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Years at Co. (<span id="pTenLbl">1</span>)</label><input type="range" id="pTen" min="0" max="30" value="1" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Total Work Yrs (<span id="pTotLbl">3</span>)</label><input type="range" id="pTot" min="0" max="40" value="3" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Stock Opt (<span id="pStkLbl">0</span>)</label><input type="range" id="pStk" min="0" max="3" value="0" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Job Sat (<span id="pJSatLbl">2</span>/4)</label><input type="range" id="pJSat" min="1" max="4" value="2" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Env Sat (<span id="pESatLbl">2</span>/4)</label><input type="range" id="pESat" min="1" max="4" value="2" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Work-Life (<span id="pWLBLbl">2</span>/4)</label><input type="range" id="pWLBLblIn" min="1" max="4" value="2" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Distance (<span id="pDistLbl">14</span>m)</label><input type="range" id="pDist" min="1" max="29" value="14" oninput="runLivePredictor()" /></div>
            <div class="fg"><label>Companies (<span id="pNumCLbl">3</span>)</label><input type="range" id="pNumC" min="0" max="9" value="3" oninput="runLivePredictor()" /></div>
          </div>
          <div style="margin-top:14px; display:flex; gap:10px;">
            <button class="btn btn-primary" onclick="saveCohortSimulation()">+ Save Simulation to Compare</button>
            <button class="btn" onclick="resetCohortSims()">Reset Saved Demos</button>
          </div>
        </div>

        <div class="card">
          <div class="card-title">Live Scenario Risk Gauge &amp; Local Drivers <span class="tag">Exact Weights</span></div>
          <div id="svgRiskGauge" style="display:flex; justify-content:center; margin-bottom:10px;"></div>
          <div id="liveWaterfall"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Side-by-Side Saved Simulations Comparison <span class="tag" id="simCountTag">3 Saved</span></div>
        <div id="cohortSimChart" style="margin-bottom:16px;"></div>
        <div class="sim-cards" id="cohortSimCards"></div>
      </div>
    </div>

    <!-- SIM B: Batch 1,470-Employee Org Policy Simulator -->
    <div class="sim-pane" id="simB">
      <div class="grid-2">
        <div class="card">
          <div class="card-title">Workforce-Wide Retention Policy Levers <span class="tag">Simulated on All 1,470 Staff</span></div>
          <div class="preset-row">
            <button class="preset-btn" onclick="applyPolicyPreset('baseline')">Reset Baseline</button>
            <button class="preset-btn" onclick="applyPolicyPreset('overtime_relief')">OverTime Cap Only</button>
            <button class="preset-btn" onclick="applyPolicyPreset('equity_raise')">Pay + Stock Equity</button>
            <button class="preset-btn" onclick="applyPolicyPreset('comprehensive')">Comprehensive Pack</button>
          </div>
          <div class="fg" style="margin-bottom:12px;"><label>Policy Simulation Name</label><input type="text" id="polName" value="Custom Retention Policy Pack" maxlength="60" /></div>
          <div class="fg" style="margin-bottom:12px;"><label>Relieve Chronic OverTime (% of OverTime Staff): <strong id="polOTLbl">50%</strong></label><input type="range" id="polOT" min="0" max="100" step="10" value="50" oninput="runPolicySim()" /></div>
          <div class="fg" style="margin-bottom:12px;"><label>Raise Pay for Sub-$4,500 Staff (+%): <strong id="polIncLbl">10%</strong></label><input type="range" id="polInc" min="0" max="25" step="5" value="10" oninput="runPolicySim()" /></div>
          <div class="fg" style="margin-bottom:12px;"><label>Grant Stock Option Level 1 to Level-0 Staff (% Covered): <strong id="polStkLbl">50%</strong></label><input type="range" id="polStk" min="0" max="100" step="25" value="50" oninput="runPolicySim()" /></div>
          <div class="fg" style="margin-bottom:12px;"><label>Manager &amp; WLB Improvement (+1 Point for Low-Rated Staff): <strong id="polWlbLbl">100%</strong></label><input type="range" id="polWlb" min="0" max="100" step="25" value="100" oninput="runPolicySim()" /></div>
          <div class="fg" style="margin-bottom:14px;"><label>Rotate Frequent Business Travel to Rare (% Relieved): <strong id="polTrvLbl">50%</strong></label><input type="range" id="polTrv" min="0" max="100" step="25" value="50" oninput="runPolicySim()" /></div>
          <button class="btn btn-primary" onclick="savePolicySnapshot()">+ Save Policy Simulation</button>
        </div>

        <div class="card">
          <div class="card-title">Projected Organization-Wide Impact (n = 1,470) <span class="tag">Before vs After</span></div>
          <div class="kpi-row" style="grid-template-columns:1fr 1fr; margin-bottom:14px;">
            <div class="kpi"><div class="kpi-lbl">Baseline Mean Risk</div><div class="kpi-val" id="polBaseRisk">-</div><div class="kpi-sub" id="polBaseHigh">-</div></div>
            <div class="kpi"><div class="kpi-lbl">Post-Policy Mean Risk</div><div class="kpi-val" style="color:var(--sage);" id="polNewRisk">-</div><div class="kpi-sub" id="polDeltaRisk">-</div></div>
          </div>
          <div id="svgPolicyDeptCompare"></div>
          <div class="callout sage" id="polSummaryBox" style="margin-top:12px; margin-bottom:0;"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Saved Policy Simulation Snapshots <span class="tag">Multi-Policy Matrix</span></div>
        <table id="tblPolicySims"></table>
      </div>
    </div>

    <!-- SIM C: Decision Threshold & ROI Operating Points -->
    <div class="sim-pane" id="simC">
      <div class="grid-2">
        <div class="card" id="tourThreshold">
          <div class="card-title">Test Cohort Decision Threshold &amp; Cost Simulator <span class="tag">n = 294 Locked Test</span></div>
          <div style="margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; font-weight:700; margin-bottom:6px;">
              <span>Decision Threshold (t): <span id="tVal">{champ_t_opt:.3f}</span></span>
              <div style="display:flex; gap:6px;">
                <button class="preset-btn" onclick="setThresh(0.22)">High Recall (0.22)</button>
                <button class="preset-btn" onclick="setThresh({champ_t_opt:.3f})">OOF F1-Opt ({champ_t_opt:.3f})</button>
                <button class="preset-btn" onclick="setThresh(0.50)">Conservative (0.50)</button>
              </div>
            </div>
            <input type="range" id="tSlider" min="0.15" max="0.80" step="0.01" value="{champ_t_opt:.3f}" oninput="updateROI()" />
            <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-top:10px;">
              <div class="fg"><label>Replace Cost ($)</label><input type="number" id="cRep" value="15000" min="0" step="1000" oninput="updateROI()" /></div>
              <div class="fg"><label>Support Cost ($)</label><input type="number" id="cInt" value="1500" min="0" step="250" oninput="updateROI()" /></div>
              <div class="fg"><label>Success Rate (%)</label><input type="number" id="cSucc" value="35" min="0" max="100" step="5" oninput="updateROI()" /></div>
            </div>
          </div>
          <div class="kpi-row" style="grid-template-columns:repeat(3,1fr); margin-bottom:10px;">
            <div class="kpi"><div class="kpi-lbl">Accuracy</div><div class="kpi-val" style="font-size:1.25rem;" id="sAcc">-</div></div>
            <div class="kpi"><div class="kpi-lbl">F1 (Leave)</div><div class="kpi-val" style="font-size:1.25rem;" id="sF1">-</div></div>
            <div class="kpi"><div class="kpi-lbl">Prec / Rec</div><div class="kpi-val" style="font-size:1.05rem;" id="sPR">-</div></div>
          </div>
          <div class="cm-grid">
            <div class="cm-box"><div class="cm-n" id="cmTN">-</div><div class="cm-l">True Negative (Stay)</div></div>
            <div class="cm-box"><div class="cm-n" id="cmFP">-</div><div class="cm-l">False Positive (Outreach)</div></div>
            <div class="cm-box"><div class="cm-n" id="cmFN">-</div><div class="cm-l">False Negative (Missed)</div></div>
            <div class="cm-box"><div class="cm-n" id="cmTP">-</div><div class="cm-l">True Positive (Caught)</div></div>
          </div>
          <div style="margin-top:12px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
            <span id="sROI" style="font-size:0.83rem; color:var(--ink-soft);"></span>
            <button class="btn btn-primary" onclick="saveThresholdSim()">+ Save Operating Point</button>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Saved Threshold Operating-Point Comparison <span class="tag">Trade-Offs</span></div>
          <table id="tblThreshSims"></table>
        </div>
      </div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(4)">&larr; Previous: 05 Explainability &amp; Fairness</button>
      <button class="btn btn-primary" onclick="goStage(6)">Next: 07 Playbook &amp; Safeguards &rarr;</button>
    </div>
  </section>

  <!-- STAGE 07: PLAYBOOK & ETHICS -->
  <section class="stage" id="stage6">
    <div class="stage-header">
      <div>
        <div class="stage-eyebrow">Stage 07 of 07 &bull; Actionable Retention Strategy &amp; Governance</div>
        <h2 class="stage-title">Organization-Level Recommendations &amp; Ethical Safeguards</h2>
        <p class="stage-desc">Translating statistical, ML, and fairness findings into concrete HR interventions while preserving strict ethical and legal boundaries.</p>
      </div>
      <span class="tag">Final Recommendations</span>
    </div>

    <div class="grid-2" id="tourPlaybook">
      <div class="card">
        <div class="card-title">Four Quantified Organization-Level Retention Pillars <span class="tag">Data-Backed</span></div>
        <div class="callout sage"><strong>1. Overtime &amp; Travel Guardrails:</strong> OverTime multiplies attrition 2.93&times; (30.5% vs 10.4%); OverTime + Bad WLB hits 45.5%. Cap consecutive overtime streaks and rotate frequent-travel territories.</div>
        <div class="callout"><strong>2. Sales Rep &amp; Lab Tech Career Tracks:</strong> Sales Reps depart at 39.8% (33/83) and Lab Techs represent the largest volume loss (62/259, 23.9%; OR 1.97&times;). Rebalance quotas and clarify technical promotion pathways.</div>
        <div class="callout"><strong>3. First-Year Onboarding &amp; Manager Coaching:</strong> 0&ndash;1 yr hires leave at 34.9% vs 8.1% at 11+ yrs. Institute structured 30/90/180-day mentoring and frontline manager retention coaching.</div>
        <div class="callout"><strong>4. Equity &amp; Pay-Band Benchmarking:</strong> <code>StockOptionLevel=0</code> leaves at 24.4% vs 7.6%&ndash;9.4% for Levels 1&ndash;2, and leavers earn lower median income across every education tier ($3,202 vs $5,204). Broaden retention equity grants and pay parity reviews.</div>
      </div>

      <div class="card">
        <div class="card-title">Mandatory Ethical Safeguards &amp; Causal Limits <span class="tag">Governance</span></div>
        <div class="callout warn"><strong>Strictly Prohibited Individual Action:</strong> At optimal F1 threshold, nearly half of flagged employees stay (FP), and younger workers (&lt;30) show disparate impact (DIR={age_dir_plain:.3f}). Individual risk scores MUST NEVER trigger termination, pay freezes, or promotion denial.</div>
        <div class="callout"><strong>Correlation Is Not Causation:</strong> Static cross-sectional snapshots exhibit structural confounding (leavers inherently have shorter tenure and lower rank at departure). Missed senior leavers (FN) exit for external life/offer factors absent from HR tables.</div>
        <div class="callout"><strong>Synthetic Scope &amp; Production Roadmap:</strong> Built exclusively on IBM&rsquo;s synthetic benchmark (ODbL v1.0 / DbCL v1.0). Real-world adoption requires longitudinal survival modeling, local calibration, Kamiran-Calders fairness gating, and continuous drift audits.</div>
      </div>
    </div>

    <div class="stage-footer">
      <button class="btn" onclick="goStage(5)">&larr; Previous: 06 Multi-Simulation Lab</button>
      <button class="btn btn-sage" onclick="goStage(0)">Restart Sequential Walkthrough (01) &#8634;</button>
    </div>
  </section>
</main>

<script>
const D = {payload_json};
const TIP = document.getElementById('svgTooltip');
const STAGE_COUNT = 7;
let curStage = 0;

function escHtml(v) {{
  return String(v ?? '').replace(/[&<>"']/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[ch]));
}}

function showTip(e, html) {{
  TIP.innerHTML = html;
  TIP.style.display = 'block';
  TIP.style.left = Math.min(window.innerWidth - 270, e.clientX + 14) + 'px';
  TIP.style.top = Math.min(window.innerHeight - 90, e.clientY + 14) + 'px';
}}
function showDataTip(e, el) {{
  const lbl = escHtml(el.getAttribute('data-lbl') || '');
  const val = escHtml(el.getAttribute('data-val') || '');
  showTip(e, `${{lbl}}: <b>${{val}}</b>`);
}}
function hideTip() {{ TIP.style.display = 'none'; }}

function goStage(idx) {{
  curStage = Math.max(0, Math.min(STAGE_COUNT - 1, idx));
  document.querySelectorAll('.stage').forEach((s, i) => s.classList.toggle('active', i === curStage));
  document.querySelectorAll('.step-pill').forEach((b, i) => {{
    b.classList.toggle('active', i === curStage);
    if (i < curStage) b.classList.add('visited');
  }});
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

function toggleTheme() {{
  const root = document.documentElement;
  const nxt = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  root.setAttribute('data-theme', nxt);
  document.getElementById('themeBtn').textContent = nxt === 'dark' ? 'Light Mode' : 'Dark Mode';
}}

function switchSimPane(id, btn) {{
  const target = document.getElementById(id);
  if (!target) return;
  document.querySelectorAll('.sim-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.sim-tab').forEach(b => b.classList.remove('active'));
  target.classList.add('active');
  if (btn) btn.classList.add('active');
}}

function initControls() {{
  const depts = ['ALL', ...Array.from(new Set(D.records.map(r => r.d))).sort()];
  const roles = Array.from(new Set(D.records.map(r => r.jr))).sort();
  document.getElementById('fDept').innerHTML = depts.map(x => `<option value="${{escHtml(x)}}">${{x==='ALL'?'All Departments':escHtml(x)}}</option>`).join('');
  document.getElementById('fRole').innerHTML = ['ALL', ...roles].map(x => `<option value="${{escHtml(x)}}">${{x==='ALL'?'All Job Roles':escHtml(x)}}</option>`).join('');
  document.getElementById('pRole').innerHTML = roles.map(x => `<option value="${{escHtml(x)}}" ${{x==='Sales Representative'?'selected':''}}>${{escHtml(x)}}</option>`).join('');
}}

function resetFilters() {{
  ['fDept','fRole','fOT','fTen','fTier'].forEach(id => document.getElementById(id).value = 'ALL');
  updateEDA();
}}

function drawDonut(elId, slices, innerRatio=0.58, centerTitle='') {{
  const total = slices.reduce((s, x) => s + x.val, 0);
  if (!total) {{ document.getElementById(elId).innerHTML = '<p style="color:var(--muted)">No matching records.</p>'; return; }}
  const cx=105, cy=100, R=82, r=R*innerRatio;
  let angle = -Math.PI/2, paths = '';
  slices.forEach(s => {{
    if (s.val <= 0) return;
    const frac = s.val / total, a2 = angle + frac * Math.PI * 2, large = frac > 0.5 ? 1 : 0;
    const x1=cx+R*Math.cos(angle), y1=cy+R*Math.sin(angle), x2=cx+R*Math.cos(a2), y2=cy+R*Math.sin(a2);
    const ix1=cx+r*Math.cos(a2), iy1=cy+r*Math.sin(a2), ix2=cx+r*Math.cos(angle), iy2=cy+r*Math.sin(angle);
    let dPath = '';
    if (frac >= 0.999) {{
      dPath = `M ${{cx}} ${{cy-R}} A ${{R}} ${{R}} 0 1 1 ${{cx-0.01}} ${{cy-R}} Z`;
      if (innerRatio > 0) dPath += ` M ${{cx}} ${{cy-r}} A ${{r}} ${{r}} 0 1 0 ${{cx-0.01}} ${{cy-r}} Z`;
    }} else if (innerRatio > 0) {{
      dPath = `M ${{x1}} ${{y1}} A ${{R}} ${{R}} 0 ${{large}} 1 ${{x2}} ${{y2}} L ${{ix1}} ${{iy1}} A ${{r}} ${{r}} 0 ${{large}} 0 ${{ix2}} ${{iy2}} Z`;
    }} else {{
      dPath = `M ${{cx}} ${{cy}} L ${{x1}} ${{y1}} A ${{R}} ${{R}} 0 ${{large}} 1 ${{x2}} ${{y2}} Z`;
    }}
    paths += `<path d="${{dPath}}" fill="${{s.color}}" stroke="var(--surface)" stroke-width="2" style="cursor:pointer;"
      onmousemove="showTip(event, '${{s.label}}: <b>${{s.val}}</b> (${{(frac*100).toFixed(1)}}%)')" onmouseout="hideTip()"/>`;
    angle = a2;
  }});
  const legend = slices.map(s => `<div style="display:flex;align-items:center;justify-content:space-between;font-size:0.79rem;margin-bottom:5px;">
    <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${{s.color}};margin-right:6px;"></span>${{s.label}}</span>
    <strong>${{s.val}} (${{((s.val/total)*100).toFixed(1)}}%)</strong></div>`).join('');
  document.getElementById(elId).innerHTML = `
    <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;justify-content:center;">
      <svg width="210" height="200" viewBox="0 0 210 200">${{paths}}
        ${{innerRatio>0 ? `<text x="${{cx}}" y="${{cy-4}}" text-anchor="middle" font-size="18" font-weight="700" fill="var(--ink)">${{total}}</text>
        <text x="${{cx}}" y="${{cy+14}}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--muted)">${{centerTitle}}</text>` : ''}}
      </svg>
      <div style="flex:1; min-width:150px;">${{legend}}</div>
    </div>`;
}}

function renderBars(elId, items, maxV, colorFn) {{
  const el = document.getElementById(elId);
  if (!items.length) {{ el.innerHTML = '<p style="color:var(--muted)">No records.</p>'; return; }}
  const denom = Math.max(1e-9, Number(maxV) || 1);
  el.innerHTML = items.map(it => {{
    const pct = Math.max(0, Math.min(100, ((Number(it.val) || 0) / denom) * 100));
    return `<div class="bar-row" data-lbl="${{escHtml(it.label)}}" data-val="${{escHtml(it.text)}}" onmousemove="showDataTip(event, this)" onmouseout="hideTip()">
      <div class="bar-lbl" title="${{escHtml(it.label)}}">${{escHtml(it.label)}}</div>
      <div class="bar-trk"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{colorFn(it.val, it)}};"></div></div>
      <div class="bar-val">${{escHtml(it.text)}}</div>
    </div>`;
  }}).join('');
}}

function drawPipelineFlow() {{
  const steps = [
    ['Archive 1 + 2', '2,940 Raw Rows', '#3b5978'],
    ['SHA-256 Dedup', '1,470 Unique (-1,470)', '#2f6f62'],
    ['Hygiene Audit', '0 NaNs, Drop 3+ID', '#52525b'],
    ['80/20 Split', '1,176 Tr / 294 Test', '#3f3f46'],
    ['MICE + GroupFE', 'R²={imp_best_r2:.3f}, 81 Cols', '#9a6726'],
    ['15 ML + Stack', '{champ_cv_auc:.4f} CV AUC', '#a94438'],
  ];
  let svg = '';
  steps.forEach((s, i) => {{
    const x = 10 + i*175;
    svg += `<rect x="${{x}}" y="12" width="152" height="68" rx="8" fill="${{s[2]}}"/>
      <text x="${{x+76}}" y="40" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">${{s[0]}}</text>
      <text x="${{x+76}}" y="60" text-anchor="middle" font-size="10.2" font-weight="500" fill="#f4f4f5">${{s[1]}}</text>`;
    if (i < steps.length - 1) svg += `<path d="M ${{x+154}} 46 L ${{x+173}} 46" stroke="var(--muted)" stroke-width="2" marker-end="url(#arr)"/>`;
  }});
  document.getElementById('svgPipelineFlow').innerHTML = `<svg viewBox="0 0 1055 92" style="width:100%;height:auto;">
    <defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="var(--muted)"/></marker></defs>${{svg}}</svg>`;
}}

function renderStages1And2() {{
  drawPipelineFlow();
  drawDonut('svgDonutStage1', [
    {{label:'Retained (No)', val:1233, color:'#3b5978'}},
    {{label:'Attrited (Yes)', val:237, color:'#a94438'}},
  ], 0.58, 'Records');

  const tCounts = ['Low Risk','Moderate Risk','Elevated Risk','High Risk'].map((t,idx) => ({{
    label: t, val: D.records.filter(x=>x.tier===t).length,
    color: ['#2f6f62','#3b5978','#9a6726','#a94438'][idx]
  }}));
  drawDonut('svgPieRiskStage2', tCounts, 0.0, '');

  drawDonut('svgDonutDeptStage2', [
    {{label:'R&D Departures', val: D.records.filter(x=>x.d==='Research & Development'&&x.y===1).length, color:'#3b5978'}},
    {{label:'Sales Departures', val: D.records.filter(x=>x.d==='Sales'&&x.y===1).length, color:'#a94438'}},
    {{label:'HR Departures', val: D.records.filter(x=>x.d==='Human Resources'&&x.y===1).length, color:'#9a6726'}},
  ], 0.56, '237 Left');

  const imps = D.imputation.benchmark_results;
  const fields = ['MonthlyIncome', 'TotalWorkingYears', 'YearsAtCompany', 'Age'];
  const colors = ['#2f6f62', '#3b5978', '#a1a1aa'];
  const W=540, H=230, padL=45, padB=40, padT=18, padR=14, gW=(W-padL-padR)/fields.length;
  let bars = '', grid = '';
  fields.forEach((f, fi) => {{
    imps.forEach((imp, ii) => {{
      const r2 = imp.per_field[f].r2, bh = Math.max(0.02, r2)*(H-padT-padB), bx = padL+fi*gW+10+ii*28;
      bars += `<rect x="${{bx}}" y="${{H-padB-bh}}" width="24" height="${{bh}}" fill="${{colors[ii]}}" rx="3"
        onmousemove="showTip(event, '${{imp.imputer}}<br>${{f}} R² = <b>${{r2.toFixed(3)}}</b> | RMSE = ${{imp.per_field[f].rmse}}')" onmouseout="hideTip()"/>`;
    }});
    bars += `<text x="${{padL+fi*gW+48}}" y="${{H-padB+16}}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ink-soft)">${{f}}</text>`;
  }});
  [0,0.25,0.5,0.75,1].forEach(v => {{
    const yy = H-padB-v*(H-padT-padB);
    grid += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W-padR}}" y2="${{yy}}" stroke="var(--border)" stroke-dasharray="3,3"/>
      <text x="${{padL-6}}" y="${{yy+4}}" text-anchor="end" font-size="9.5" fill="var(--muted)">${{v.toFixed(2)}}</text>`;
  }});
  document.getElementById('svgImputeBars').innerHTML = `
    <div style="display:flex;gap:12px;font-size:0.75rem;font-weight:600;flex-wrap:wrap;margin-bottom:6px;color:var(--ink-soft);">
      <span><span style="display:inline-block;width:10px;height:10px;background:#2f6f62;margin-right:4px;"></span>MICE BayesianRidge (0.731)</span>
      <span><span style="display:inline-block;width:10px;height:10px;background:#3b5978;margin-right:4px;"></span>KNN k=5 (0.649)</span>
      <span><span style="display:inline-block;width:10px;height:10px;background:#a1a1aa;margin-right:4px;"></span>Median (-0.076)</span>
    </div>
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">${{grid}}${{bars}}</svg>`;
}}

function updateEDA() {{
  const d=document.getElementById('fDept').value, r=document.getElementById('fRole').value, ot=document.getElementById('fOT').value, tb=document.getElementById('fTen').value, tr=document.getElementById('fTier').value;
  const rows = D.records.filter(x => (d==='ALL'||x.d===d)&&(r==='ALL'||x.jr===r)&&(ot==='ALL'||x.ot===ot)&&(tb==='ALL'||x.tb===tb)&&(tr==='ALL'||x.tier===tr));
  const n = rows.length, left = rows.reduce((s,x)=>s+x.y,0), otN = rows.filter(x=>x.ot==='Yes').length;
  const incMean = n ? rows.reduce((s,x)=>s+x.inc,0)/n : 0;
  const stayR = rows.filter(x=>x.y===0), leftR = rows.filter(x=>x.y===1);
  const stayInc = stayR.length ? stayR.reduce((s,x)=>s+x.inc,0)/stayR.length : 0;
  const leftInc = leftR.length ? leftR.reduce((s,x)=>s+x.inc,0)/leftR.length : 0;

  document.getElementById('kHead').textContent = n.toLocaleString();
  document.getElementById('kRate').textContent = (n?(left/n*100).toFixed(1):'0.0')+'%';
  document.getElementById('kRateSub').textContent = `${{left}} left / ${{n-left}} retained`;
  document.getElementById('kOT').textContent = (n?(otN/n*100).toFixed(1):'0.0')+'%';
  document.getElementById('kInc').textContent = '$'+Math.round(incMean).toLocaleString();
  document.getElementById('kIncSub').textContent = `Stay $${{Math.round(stayInc).toLocaleString()}} vs Left $${{Math.round(leftInc).toLocaleString()}}`;

  const rolesMap = new Map();
  rows.forEach(x => {{ if (!rolesMap.has(x.jr)) rolesMap.set(x.jr, {{n:0,l:0}}); const o=rolesMap.get(x.jr); o.n++; o.l+=x.y; }});
  const roleItems = Array.from(rolesMap.entries()).map(([k,v]) => ({{label:k, val:v.n?(v.l/v.n*100):0, text:`${{v.n?(v.l/v.n*100).toFixed(1):'0.0'}}% (${{v.l}}/${{v.n}})`}})).sort((a,b)=>b.val-a.val);
  renderBars('barJobRoles', roleItems, 48, v => v>=22?'#a94438':(v>=15?'#9a6726':'#3b5978'));

  // Grouped Education Bars
  const eduLabels = ['Below Col.','College','Bachelor','Master','Doctor'], W=520, H=240, padL=52, padB=38, padT=18, padR=14, maxInc=12000, gW=(W-padL-padR)/5;
  let bars='', grid='';
  for (let e=1; e<=5; e++) {{
    const s = rows.filter(x=>x.edu===e&&x.y===0), l = rows.filter(x=>x.edu===e&&x.y===1);
    const mS = s.length?s.reduce((a,b)=>a+b.inc,0)/s.length:0, mL = l.length?l.reduce((a,b)=>a+b.inc,0)/l.length:0;
    const gx = padL+(e-1)*gW+10, bw=gW*0.34, hS=(mS/maxInc)*(H-padT-padB), hL=(mL/maxInc)*(H-padT-padB);
    bars += `<rect x="${{gx}}" y="${{H-padB-hS}}" width="${{bw}}" height="${{hS}}" fill="#3b5978" rx="3" onmousemove="showTip(event,'${{eduLabels[e-1]}} Stay: <b>$${{Math.round(mS).toLocaleString()}}</b>')" onmouseout="hideTip()"/>`;
    bars += `<rect x="${{gx+bw+4}}" y="${{H-padB-hL}}" width="${{bw}}" height="${{hL}}" fill="#a94438" rx="3" onmousemove="showTip(event,'${{eduLabels[e-1]}} Leave: <b>$${{Math.round(mL).toLocaleString()}}</b>')" onmouseout="hideTip()"/>`;
    bars += `<text x="${{gx+bw}}" y="${{H-padB+15}}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ink-soft)">${{eduLabels[e-1]}}</text>`;
  }}
  [0,3000,6000,9000,12000].forEach(v => {{
    const yy=H-padB-(v/maxInc)*(H-padT-padB);
    grid += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W-padR}}" y2="${{yy}}" stroke="var(--border)" stroke-dasharray="3,3"/><text x="${{padL-6}}" y="${{yy+4}}" text-anchor="end" font-size="9.5" fill="var(--muted)">$${{v/1000}}k</text>`;
  }});
  document.getElementById('svgGroupedEdu').innerHTML = `<div style="display:flex;gap:14px;font-size:0.76rem;font-weight:600;margin-bottom:4px;color:var(--ink-soft);"><span><span style="display:inline-block;width:10px;height:10px;background:#3b5978;margin-right:4px;"></span>Retained</span><span><span style="display:inline-block;width:10px;height:10px;background:#a94438;margin-right:4px;"></span>Attrited</span></div><svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">${{grid}}${{bars}}</svg>`;

  // Scatter
  const sW=520, sH=270, sPL=50, sPB=34, sPT=14, sPR=14; let pts='', sGrid='';
  rows.forEach((x, idx) => {{
    if (rows.length > 700 && x.y === 0 && idx % 2 === 1) return;
    const cx = sPL + ((x.age-18)/42)*(sW-sPL-sPR), cy = sH-sPB-(x.inc/20000)*(sH-sPT-sPB);
    pts += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{x.y?3.6:2.6}}" fill="${{x.y?'#a94438':'#3b5978'}}" fill-opacity="${{x.y?0.85:0.32}}"
      onmousemove="showTip(event,'<b>${{x.jr}}</b><br>Age: ${{x.age}} | Income: $${{x.inc.toLocaleString()}}<br>OverTime: ${{x.ot}} | ${{x.y?'Attrited':'Retained'}}')" onmouseout="hideTip()"/>`;
  }});
  [20,30,40,50,60].forEach(a => {{ const xx=sPL+((a-18)/42)*(sW-sPL-sPR); sGrid+=`<line x1="${{xx}}" y1="${{sPT}}" x2="${{xx}}" y2="${{sH-sPB}}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${{xx}}" y="${{sH-sPB+14}}" text-anchor="middle" font-size="9.5" fill="var(--muted)">${{a}}y</text>`; }});
  [0,5000,10000,15000,20000].forEach(inc => {{ const yy=sH-sPB-(inc/20000)*(sH-sPT-sPB); sGrid+=`<line x1="${{sPL}}" y1="${{yy}}" x2="${{sW-sPR}}" y2="${{yy}}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${{sPL-6}}" y="${{yy+4}}" text-anchor="end" font-size="9.5" fill="var(--muted)">$${{inc/1000}}k</text>`; }});
  document.getElementById('svgScatterAgeIncome').innerHTML = `<svg viewBox="0 0 ${{sW}} ${{sH}}" style="width:100%;height:auto;">${{sGrid}}${{pts}}</svg>`;
}}

function renderEDAStatic() {{
  const hm = [['OverTime: No',[25.9,10.8,8.5,12.8]],['OverTime: Yes',[45.5,30.8,28.7,33.3]]];
  const cols = ['1: Bad WLB','2: Good WLB','3: Better WLB','4: Best WLB'];
  let htm = '<div class="heatmap-grid"><div></div>'+cols.map(c=>`<div style="font-weight:700;color:var(--muted);">${{c}}</div>`).join('');
  hm.forEach(([l,vals]) => {{
    htm += `<div style="font-weight:600;display:flex;align-items:center;color:var(--ink-soft);">${{l}}</div>`;
    vals.forEach(v => {{
      const bg = v>=40?'#8c3329':(v>=28?'#a94438':(v>=18?'#9a6726':'#2f6f62'));
      htm += `<div class="hm-cell" style="background:${{bg}};">${{v.toFixed(1)}}%</div>`;
    }});
  }});
  document.getElementById('burnoutHeatmap').innerHTML = htm+'</div>';

  const roles = Array.from(new Set(D.records.map(r=>r.jr))).sort();
  const cItems = roles.map(jr => {{
    const l=D.records.filter(r=>r.jr===jr&&r.y===1), s=D.records.filter(r=>r.jr===jr&&r.y===0);
    const ml=l.length?l.reduce((a,b)=>a+b.dist,0)/l.length:0, ms=s.length?s.reduce((a,b)=>a+b.dist,0)/s.length:0;
    return {{label:jr, val:ml, text:`L:${{ml.toFixed(1)}}m | S:${{ms.toFixed(1)}}m`}};
  }}).sort((a,b)=>b.val-a.val);
  renderBars('barCommuteRole', cItems, 20, v=>v>=12?'#a94438':'#3b5978');

  document.getElementById('tblStatCat').innerHTML = '<thead><tr><th>Feature</th><th>Chi&sup2;</th><th>Cram&eacute;r V</th><th>p-Value</th></tr></thead><tbody>'+D.stat_cat.map(r=>`<tr><td><strong>${{r.feature}}</strong></td><td>${{r.chi2.toFixed(1)}}</td><td>${{r.cramers_v.toFixed(4)}}</td><td>${{r.p_value.toExponential(2)}}</td></tr>`).join('')+'</tbody>';
  document.getElementById('tblStatNum').innerHTML = '<thead><tr><th>Feature</th><th>Med Stay/Left</th><th>Rank-Bis r</th><th>p-Value</th></tr></thead><tbody>'+D.stat_num.map(r=>`<tr><td><strong>${{r.feature}}</strong></td><td>${{r.median_stay}} / ${{r.median_leave}}</td><td>${{r.rank_biserial_r.toFixed(4)}}</td><td>${{r.mann_whitney_p.toExponential(2)}}</td></tr>`).join('')+'</tbody>';
}}

function drawCurveSVG(elId, key, xLbl, diag=true) {{
  const W=500, H=260, padL=44, padB=34, padT=14, padR=14;
  const palette = {{
    [D.champion]: ['#a94438', 2.8], 'WeightedSoftVoting_Ensemble':['#2f6f62',2.1],
    'CatBoost_Tuned':['#9a6726',1.8], 'XGBoost_Tuned':['#3b5978',1.6],
    'AdaBoost_Baseline':['#71717a',1.4], 'LogisticRegression_RawBaseline':['#a1a1aa',1.4]
  }};
  let grid='', paths='', leg='';
  [0,0.25,0.5,0.75,1].forEach(v => {{
    const x=padL+v*(W-padL-padR), y=H-padB-v*(H-padT-padB);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="2,3"/><line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{H-padB}}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${{x}}" y="${{H-padB+14}}" text-anchor="middle" font-size="9.5" fill="var(--muted)">${{v.toFixed(2)}}</text><text x="${{padL-6}}" y="${{y+3}}" text-anchor="end" font-size="9.5" fill="var(--muted)">${{v.toFixed(2)}}</text>`;
  }});
  if (diag) grid += `<line x1="${{padL}}" y1="${{H-padB}}" x2="${{W-padR}}" y2="${{padT}}" stroke="var(--muted)" stroke-dasharray="4,4"/>`;
  else {{ const yb=H-padB-0.16*(H-padT-padB); grid += `<line x1="${{padL}}" y1="${{yb}}" x2="${{W-padR}}" y2="${{yb}}" stroke="var(--muted)" stroke-dasharray="4,4"/>`; }}
  Object.entries(D.curves).forEach(([name, obj]) => {{
    const [col, lw] = palette[name] || ['#71717a',1.5];
    const pts = obj[key].map(([xv,yv])=>`${{(padL+xv*(W-padL-padR)).toFixed(1)}},${{(H-padB-yv*(H-padT-padB)).toFixed(1)}}`).join(' ');
    paths += `<polyline fill="none" stroke="${{col}}" stroke-width="${{lw}}" points="${{pts}}" onmousemove="showTip(event,'<b>${{name}}</b>')" onmouseout="hideTip()"/>`;
    leg += `<span style="margin-right:10px;"><span style="display:inline-block;width:12px;height:3px;background:${{col}};vertical-align:middle;margin-right:4px;"></span>${{name.replace('_Ensemble','')}}</span>`;
  }});
  document.getElementById(elId).innerHTML = `<div style="font-size:0.73rem;font-weight:600;margin-bottom:4px;color:var(--ink-soft);">${{leg}}</div>
    <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">${{grid}}${{paths}}<text x="${{(W+padL)/2}}" y="${{H-4}}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--muted)">${{xLbl}}</text></svg>`;
}}

function renderStage4And5() {{
  drawCurveSVG('svgROC','roc','False Positive Rate',true);
  drawCurveSVG('svgPR','pr','Recall',false);
  document.getElementById('tblModels').innerHTML = '<thead><tr><th>Model</th><th>CV AUC</th><th>CV PR</th><th>Test AUC</th><th>Test PR</th><th>Test Acc</th><th>Test F1</th></tr></thead><tbody>' +
    D.models.map(m => `<tr class="${{m.model===D.champion?'champ-row':''}}"><td>${{m.model}}${{m.model===D.champion?' &#9733;':''}}</td><td>${{m.cv_roc_auc_mean.toFixed(4)}}</td><td>${{m.cv_pr_auc_mean.toFixed(4)}}</td><td>${{m.test_roc_auc.toFixed(4)}}</td><td>${{m.test_pr_auc.toFixed(4)}}</td><td>${{(m.test_acc_f1_opt*100).toFixed(1)}}%</td><td>${{m.test_f1_f1_opt.toFixed(4)}}</td></tr>`).join('')+'</tbody>';

  const ablItems = D.ablation.filter(x=>x.model_family==='LogisticRegression').map(x=>({{label:x.experiment, val:x.cv_roc_auc_mean, text:`AUC ${{x.cv_roc_auc_mean.toFixed(4)}} | PR ${{x.cv_pr_auc_mean.toFixed(4)}}`}}));
  renderBars('svgAblation', ablItems, 0.90, v=>v>=0.85?'#2f6f62':'#3b5978');

  renderBars('barOdds', D.odds.slice(0,10).map(o=>({{label:o.encoded_feature, val:o.abs_log_odds, text:`OR=${{o.odds_ratio_per_sd.toFixed(2)}}x`}})), Math.max(...D.odds.map(o=>o.abs_log_odds))*1.1, (_,it)=>it.text.includes('0.')?'#2f6f62':'#a94438');
  renderBars('barSHAP', D.shap.slice(0,10).map(s=>({{label:s.encoded_feature, val:s.mean_abs_shap, text:s.mean_abs_shap.toFixed(4)}})), Math.max(...D.shap.map(s=>s.mean_abs_shap))*1.1, ()=>'#3b5978');

  // Radar
  const cohorts=D.error_cohorts, dims=['overtime_pct','mean_income','mean_age','mean_tenure','mean_jobsat','mean_distance'], lbls=['OverTime%','Income','Age','Tenure','JobSat','Distance'];
  const mins=dims.map(d=>Math.min(...cohorts.map(c=>c[d]))), maxs=dims.map(d=>Math.max(...cohorts.map(c=>c[d])));
  const cx=160, cy=132, R=92; let web='', polys='', leg='';
  [0.25,0.5,0.75,1].forEach(s => {{ web+=`<polygon points="${{dims.map((_,i)=>{{const a=-Math.PI/2+i*(2*Math.PI/6);return `${{(cx+R*s*Math.cos(a)).toFixed(1)}},${{(cy+R*s*Math.sin(a)).toFixed(1)}}`;}}).join(' ')}}" fill="none" stroke="var(--border)"/>`; }});
  dims.forEach((_,i)=>{{const a=-Math.PI/2+i*(2*Math.PI/6); web+=`<line x1="${{cx}}" y1="${{cy}}" x2="${{cx+R*Math.cos(a)}}" y2="${{cy+R*Math.sin(a)}}" stroke="var(--border)"/><text x="${{cx+(R+18)*Math.cos(a)}}" y="${{cy+(R+16)*Math.sin(a)+4}}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--ink-soft)">${{lbls[i]}}</text>`;}});
  const rCols={{'TP (Caught Risk)':'#a94438','FN (Missed Leaver)':'#9a6726','FP (False Alarm)':'#71717a','TN (Retained)':'#2f6f62'}};
  cohorts.forEach(c=>{{
    const col=rCols[c.Cohort]||'#3b5978';
    const pts=dims.map((d,i)=>{{const nm=0.18+0.82*((c[d]-mins[i])/Math.max(maxs[i]-mins[i],1e-6)),a=-Math.PI/2+i*(2*Math.PI/6);return `${{(cx+R*nm*Math.cos(a)).toFixed(1)}},${{(cy+R*nm*Math.sin(a)).toFixed(1)}}`;}}).join(' ');
    polys+=`<polygon points="${{pts}}" fill="${{col}}" fill-opacity="0.14" stroke="${{col}}" stroke-width="2"/>`;
    leg+=`<span style="margin-right:10px;"><span style="display:inline-block;width:10px;height:10px;background:${{col}};margin-right:4px;"></span>${{c.Cohort}}</span>`;
  }});
  document.getElementById('svgRadar').innerHTML = `<div style="font-size:0.74rem;font-weight:600;margin-bottom:4px;color:var(--ink-soft);">${{leg}}</div><svg viewBox="0 0 320 265" style="width:100%;max-height:260px;">${{web}}${{polys}}</svg>`;

  const fItems = [
    ['Gender (Champ)', D.fairness.gender_audit.champion_model_test],
    ['Gender (Reweighed)', D.fairness.gender_audit.lr_after_kamiran_calders_reweighing],
    ['Age (Champ)', D.fairness.age_group_audit.champion_model_test],
    ['Age (XGB Plain)', D.fairness.age_group_audit.xgb_before_reweighing],
    ['Age (XGB Reweighed)', D.fairness.age_group_audit.xgb_after_kamiran_calders_reweighing],
  ];
  renderBars('svgFairness', fItems.map(([l,m])=>({{label:l, val:m.disparate_impact_ratio, text:`DIR=${{m.disparate_impact_ratio.toFixed(3)}}`}})), 1.25, v=>v>=0.80?'#2f6f62':'#a94438');
  document.getElementById('tblFairness').innerHTML = '<thead><tr><th>Audit Scenario</th><th>SPD</th><th>DIR (0.80-1.25)</th><th>Status</th></tr></thead><tbody>'+
    fItems.map(([l,m])=>`<tr><td>${{l}}</td><td>${{m.statistical_parity_diff.toFixed(3)}}</td><td><strong>${{m.disparate_impact_ratio.toFixed(3)}}</strong></td><td><span class="pill ${{m.disparate_impact_ratio>=0.80?'pill-sage':'pill-terra'}}">${{m.disparate_impact_ratio>=0.80?'4/5ths Pass':'Flagged'}}</span></td></tr>`).join('')+'</tbody>';
}}

/* Exact Sklearn Linear + GroupRelative Scoring Function */
function numClamp(v, lo, hi, fallback) {{
  const n = Number(v);
  return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
}}
function scoreRecord(rawRec) {{
  const inf = D.inference, gb = inf.group_baselines;
  const rec = {{
    ...rawRec,
    age: numClamp(rawRec.age, 18, 100, 18),
    inc: numClamp(rawRec.inc, 0, 1000000, 0),
    ten: numClamp(rawRec.ten, 0, 80, 0),
    twy: numClamp(rawRec.twy, 0, 80, 0),
    ysp: numClamp(rawRec.ysp, 0, 80, 0),
    yir: numClamp(rawRec.yir, 0, 80, 0),
    ywm: numClamp(rawRec.ywm, 0, 80, 0),
    ncw: numClamp(rawRec.ncw, 0, 50, 0),
    dist: numClamp(rawRec.dist, 0, 500, 0),
    lvl: numClamp(rawRec.lvl, 1, 5, 1),
    js: numClamp(rawRec.js, 1, 4, 3),
    es: numClamp(rawRec.es, 1, 4, 3),
    rs: numClamp(rawRec.rs, 1, 4, 3),
    ji: numClamp(rawRec.ji, 1, 4, 3),
    wlb: numClamp(rawRec.wlb, 1, 4, 3),
    stk: numClamp(rawRec.stk, 0, 3, 0),
    edu: numClamp(rawRec.edu, 1, 5, 3),
  }};
  const ot = rec.ot==='Yes' ? 1.0 : 0.0;
  const tv = rec.bt==='Non-Travel' ? 0.0 : (rec.bt==='Travel_Rarely' ? 1.0 : 2.0);
  const ovSat = (rec.es + rec.js + rec.rs + rec.wlb) / 4.0;
  const satMin = Math.min(rec.es, rec.js, rec.rs, rec.wlb);
  const priorExp = Math.max(rec.twy - rec.ten, 0.0);
  const peerMed = gb.role_level_income_medians[`${{rec.jr}}||${{rec.lvl}}`] ?? gb.role_income_medians[rec.jr] ?? gb.global_income_median;
  const lvlPromo = gb.level_promo_means[String(rec.lvl)] ?? gb.global_promo_mean;

  const fe = {{
    Age: rec.age, DailyRate: rec.dr, DistanceFromHome: rec.dist, Education: rec.edu,
    EnvironmentSatisfaction: rec.es, HourlyRate: rec.hr, JobInvolvement: rec.ji, JobLevel: rec.lvl,
    JobSatisfaction: rec.js, MonthlyIncome: rec.inc, MonthlyRate: rec.mr, NumCompaniesWorked: rec.ncw,
    PercentSalaryHike: rec.psh, PerformanceRating: rec.pr, RelationshipSatisfaction: rec.rs,
    StockOptionLevel: rec.stk, TotalWorkingYears: rec.twy, TrainingTimesLastYear: rec.tr,
    WorkLifeBalance: rec.wlb, YearsAtCompany: rec.ten, YearsInCurrentRole: rec.yir,
    YearsSinceLastPromotion: rec.ysp, YearsWithCurrManager: rec.ywm,
    TenureToExperienceRatio: rec.ten/(rec.twy+1), PromotionStagnationRatio: rec.ysp/(rec.ten+1),
    RoleStagnationRatio: rec.yir/(rec.ten+1), ManagerStabilityRatio: rec.ywm/(rec.ten+1),
    AvgTenurePerCompany: rec.twy/(rec.ncw+1), PriorExperienceYears: priorExp,
    PriorJobHoppingRate: rec.ncw/(priorExp+1), LogYearsAtCompany: Math.log1p(rec.ten),
    LogTotalWorkingYears: Math.log1p(rec.twy), FirstYearTenureFlag: rec.ten<=1?1:0,
    HighJobHopperFlag: rec.ncw>=5?1:0, IncomePerExperienceYear: rec.inc/(rec.twy+1),
    IncomePerAge: rec.inc/Math.max(rec.age,18), LogMonthlyIncome: Math.log1p(rec.inc),
    OverallSatisfactionMean: ovSat, SatisfactionMin: satMin,
    LowRatingCount: (rec.es===1?1:0)+(rec.js===1?1:0)+(rec.wlb===1?1:0)+(rec.ji===1?1:0),
    EngagementComposite: rec.ji*ovSat, OverTimeFlag: ot, BusinessTravelOrdinal: tv,
    OverTime_x_LowWLB: ot*(5-rec.wlb), OverTime_x_Distance: ot*rec.dist,
    BurnoutRiskIndex: ot*(tv+1)*(5-rec.wlb), NoStockFlag: rec.stk===0?1:0,
    NoStockAndOverTime: (rec.stk===0&&ot===1)?1:0,
    FreqTravel_x_OverTime: (rec.bt==='Travel_Frequently'&&ot===1)?1:0,
    Single_x_OverTime: (rec.ms==='Single'&&ot===1)?1:0,
    EarlyCareerFlag: (rec.twy<=3&&rec.age<=28)?1:0, PromotionGapYears: rec.ten-rec.ysp,
    IncomeToPeerMedianRatio: rec.inc/Math.max(peerMed,1), IncomeDiffFromPeerMedian: rec.inc-peerMed,
    PromoLagVsLevelMean: rec.ysp-lvlPromo,
  }};
  const rowCat = {{ Department:rec.d, EducationField:rec.ef, Gender:rec.g, JobRole:rec.jr, MaritalStatus:rec.ms, OverTime:rec.ot }};
  const contribs = [];
  let z = inf.intercept;
  inf.num_cols.forEach((c, i) => {{
    const contrib = ((fe[c] - inf.num_mean[i]) / inf.num_scale[i]) * inf.coef[i];
    z += contrib;
    contribs.push({{name: c, val: contrib}});
  }});
  const offOrd = inf.num_cols.length;
  const tvContrib = ((tv - inf.ord_travel_mean) / inf.ord_travel_scale) * inf.coef[offOrd];
  z += tvContrib;
  contribs.push({{name:'BusinessTravel', val:tvContrib}});
  inf.ohe_feature_names.forEach((oheCol, j) => {{
    const parts = oheCol.split('_'), base = parts[0], catVal = parts.slice(1).join('_');
    if (rowCat[base] === catVal) {{
      const c = inf.coef[offOrd + 1 + j];
      z += c;
      contribs.push({{name:oheCol, val:c}});
    }}
  }});
  const zClamped = Math.max(-50, Math.min(50, z));
  return {{ prob: 1.0 / (1.0 + Math.exp(-zClamped)), contribs }};
}}

/* SIM A: Cohort Scenario & Multi-Simulation Compare */
function readCurrentCohortInputs() {{
  const ten = numClamp(document.getElementById('pTen').value, 0, 60, 0);
  return {{
    name: (document.getElementById('pName').value.trim() || 'Custom Scenario').slice(0, 60),
    d: document.getElementById('pDept').value, jr: document.getElementById('pRole').value,
    ef: 'Life Sciences', ot: document.getElementById('pOT').value, bt: document.getElementById('pTravel').value,
    ms: document.getElementById('pMar').value, g: 'Male', edu: 3,
    age: +document.getElementById('pAge').value, inc: +document.getElementById('pInc').value,
    dr: 802, hr: 66, mr: 14300, psh: 15, pr: 3, lvl: +document.getElementById('pLvl').value,
    js: +document.getElementById('pJSat').value, es: +document.getElementById('pESat').value,
    rs: 3, ji: 3, wlb: +document.getElementById('pWLBLblIn').value,
    stk: +document.getElementById('pStk').value, dist: +document.getElementById('pDist').value,
    ncw: +document.getElementById('pNumC').value, twy: Math.max(ten, +document.getElementById('pTot').value),
    tr: 3, ten: ten, yir: Math.min(ten, 3), ysp: Math.min(ten, 1), ywm: Math.min(ten, 2),
  }};
}}

function applyCohortPreset(key) {{
  const presets = {{
    sales_high: {{name:'Sim: Sales Rep High-Risk', jr:'Sales Representative', d:'Sales', ot:'Yes', bt:'Travel_Frequently', ms:'Single', age:26, inc:2600, lvl:1, ten:1, tot:2, stk:0, js:2, es:2, wlb:1, dist:18, ncw:3}},
    lab_burnout: {{name:'Sim: Lab Tech OverTime Burnout', jr:'Laboratory Technician', d:'Research & Development', ot:'Yes', bt:'Travel_Rarely', ms:'Single', age:29, inc:3100, lvl:1, ten:2, tot:5, stk:0, js:1, es:2, wlb:1, dist:15, ncw:2}},
    early_hire: {{name:'Sim: 0-1yr Early Onboarding', jr:'Research Scientist', d:'Research & Development', ot:'No', bt:'Travel_Rarely', ms:'Married', age:25, inc:3500, lvl:1, ten:0, tot:1, stk:1, js:3, es:3, wlb:3, dist:8, ncw:1}},
    balanced_safe: {{name:'Sim: Post-Intervention Target', jr:'Sales Representative', d:'Sales', ot:'No', bt:'Travel_Rarely', ms:'Single', age:26, inc:3400, lvl:1, ten:1, tot:2, stk:1, js:3, es:3, wlb:3, dist:18, ncw:3}},
  }};
  const p = presets[key];
  document.getElementById('pName').value = p.name;
  document.getElementById('pRole').value = p.jr; document.getElementById('pDept').value = p.d;
  document.getElementById('pOT').value = p.ot; document.getElementById('pTravel').value = p.bt;
  document.getElementById('pMar').value = p.ms; document.getElementById('pAge').value = p.age;
  document.getElementById('pInc').value = p.inc; document.getElementById('pLvl').value = p.lvl;
  document.getElementById('pTen').value = p.ten; document.getElementById('pTot').value = p.tot;
  document.getElementById('pStk').value = p.stk; document.getElementById('pJSat').value = p.js;
  document.getElementById('pESat').value = p.es; document.getElementById('pWLBLblIn').value = p.wlb;
  document.getElementById('pDist').value = p.dist; document.getElementById('pNumC').value = p.ncw;
  runLivePredictor();
}}

function runLivePredictor() {{
  const rec = readCurrentCohortInputs();
  document.getElementById('pAgeLbl').textContent = rec.age; document.getElementById('pIncLbl').textContent = rec.inc;
  document.getElementById('pLvlLbl').textContent = rec.lvl; document.getElementById('pTenLbl').textContent = rec.ten;
  document.getElementById('pTotLbl').textContent = rec.twy; document.getElementById('pStkLbl').textContent = rec.stk;
  document.getElementById('pJSatLbl').textContent = rec.js; document.getElementById('pESatLbl').textContent = rec.es;
  document.getElementById('pWLBLbl').textContent = rec.wlb; document.getElementById('pDistLbl').textContent = rec.dist;
  document.getElementById('pNumCLbl').textContent = rec.ncw;

  const res = scoreRecord(rec), prob = res.prob, pct = prob * 100;
  const tOpt = D.inference.threshold_f1_opt;
  const col = prob>=0.60 ? '#a94438' : (prob>=tOpt ? '#9a6726' : (prob>=0.18 ? '#3b5978' : '#2f6f62'));
  const tier = prob>=0.60 ? 'HIGH RISK' : (prob>=tOpt ? 'ELEVATED RISK' : (prob>=0.18 ? 'MODERATE' : 'LOW RISK'));

  const r=76, cx=110, cy=96, circ=Math.PI*r, dash=circ*prob;
  document.getElementById('svgRiskGauge').innerHTML = `
    <svg width="230" height="135" viewBox="0 0 220 128">
      <path d="M ${{cx-r}} ${{cy}} A ${{r}} ${{r}} 0 0 1 ${{cx+r}} ${{cy}}" fill="none" stroke="var(--surface-subtle)" stroke-width="16" stroke-linecap="round"/>
      <path d="M ${{cx-r}} ${{cy}} A ${{r}} ${{r}} 0 0 1 ${{cx+r}} ${{cy}}" fill="none" stroke="${{col}}" stroke-width="16" stroke-linecap="round" stroke-dasharray="${{dash.toFixed(1)}} ${{circ.toFixed(1)}}"/>
      <text x="${{cx}}" y="${{cy-14}}" text-anchor="middle" font-size="24" font-weight="700" fill="${{col}}">${{pct.toFixed(1)}}%</text>
      <text x="${{cx}}" y="${{cy+6}}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ink)">${{tier}}</text>
      <text x="${{cx}}" y="${{cy+23}}" text-anchor="middle" font-size="9.5" fill="var(--muted)">OOF Threshold: ${{(tOpt*100).toFixed(1)}}%</text>
    </svg>`;
  res.contribs.sort((a,b)=>Math.abs(b.val)-Math.abs(a.val));
  const top8 = res.contribs.slice(0,8), maxAbs = Math.max(...top8.map(x=>Math.abs(x.val)), 0.1);
  renderBars('liveWaterfall', top8.map(x=>({{label:x.name, val:Math.abs(x.val), text:`${{x.val>=0?'+':''}}${{x.val.toFixed(3)}}`}})), maxAbs*1.1, (_,it)=>it.text.startsWith('+')?'#a94438':'#2f6f62');
}}

let savedCohortSims = [];
function buildDefaultCohortSims() {{
  const base = {{d:'Sales',jr:'Sales Representative',ef:'Life Sciences',ot:'Yes',bt:'Travel_Frequently',ms:'Single',g:'Male',edu:3,age:26,inc:2600,dr:802,hr:66,mr:14300,psh:15,pr:3,lvl:1,js:2,es:2,rs:3,ji:3,wlb:1,stk:0,dist:18,ncw:3,twy:2,tr:3,ten:1,yir:1,ysp:0,ywm:1}};
  const step1 = {{...base, ot:'No', wlb:3}};
  const step2 = {{...step1, stk:1, inc:3400, js:3, es:3}};
  return [
    {{label:'1. Sales Rep Baseline (OverTime + Bad WLB)', rec:base, prob:scoreRecord(base).prob}},
    {{label:'2. Relieve OverTime & Improve WLB', rec:step1, prob:scoreRecord(step1).prob}},
    {{label:'3. + Stock Option & Pay Adjustment', rec:step2, prob:scoreRecord(step2).prob}},
  ];
}}
function resetCohortSims() {{ savedCohortSims = buildDefaultCohortSims(); renderCohortSims(); }}
function loadCohortSim(idx) {{
  if (!Number.isInteger(idx) || idx < 0 || idx >= savedCohortSims.length) return;
  const s = savedCohortSims[idx];
  const r = s.rec;
  document.getElementById('pName').value = s.label || r.name || 'Loaded Scenario';
  document.getElementById('pRole').value = r.jr; document.getElementById('pDept').value = r.d;
  document.getElementById('pOT').value = r.ot; document.getElementById('pTravel').value = r.bt;
  document.getElementById('pMar').value = r.ms; document.getElementById('pAge').value = r.age;
  document.getElementById('pInc').value = r.inc; document.getElementById('pLvl').value = r.lvl;
  document.getElementById('pTen').value = r.ten; document.getElementById('pTot').value = r.twy;
  document.getElementById('pStk').value = r.stk; document.getElementById('pJSat').value = r.js;
  document.getElementById('pESat').value = r.es; document.getElementById('pWLBLblIn').value = r.wlb;
  document.getElementById('pDist').value = r.dist; document.getElementById('pNumC').value = r.ncw;
  runLivePredictor();
}}
function saveCohortSimulation() {{
  const rec = readCurrentCohortInputs();
  if (savedCohortSims.length >= 20) savedCohortSims.shift();
  savedCohortSims.push({{label: rec.name, rec, prob: scoreRecord(rec).prob}});
  renderCohortSims();
}}
function removeCohortSim(idx) {{
  if (!Number.isInteger(idx) || idx < 0 || idx >= savedCohortSims.length) return;
  savedCohortSims.splice(idx, 1);
  renderCohortSims();
}}
function renderCohortSims() {{
  document.getElementById('simCountTag').textContent = `${{savedCohortSims.length}} Saved Simulations`;
  if (!savedCohortSims.length) {{ document.getElementById('cohortSimChart').innerHTML=''; document.getElementById('cohortSimCards').innerHTML='<p style="color:var(--muted)">No saved simulations yet.</p>'; return; }}
  const baseProb = savedCohortSims[0].prob;
  const minProb = Math.min(...savedCohortSims.map(s=>s.prob));
  renderBars('cohortSimChart', savedCohortSims.map(s => ({{
    label: s.label, val: s.prob*100, text: `${{(s.prob*100).toFixed(1)}}%`
  }})), 100, v => v>=60?'#a94438':(v>=D.inference.threshold_f1_opt*100?'#9a6726':'#2f6f62'));

  document.getElementById('cohortSimCards').innerHTML = savedCohortSims.map((s, i) => {{
    const delta = (s.prob - baseProb) * 100;
    const isBest = s.prob === minProb && savedCohortSims.length > 1;
    return `<div class="sim-card ${{isBest?'best':''}}">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
        <strong style="font-size:0.86rem;">${{escHtml(s.label)}}</strong>
        <div style="display:flex;gap:4px;flex-shrink:0;">
          <button class="btn" style="padding:1px 7px;font-size:0.72rem;" onclick="loadCohortSim(${{i}})" title="Load parameters into sliders">Load</button>
          <button class="btn" style="padding:1px 7px;font-size:0.72rem;" onclick="removeCohortSim(${{i}})" title="Remove scenario">&times;</button>
        </div>
      </div>
      <div style="font-size:1.45rem;font-weight:700;margin:6px 0;color:${{s.prob>=0.6?'var(--terracotta)':(s.prob<D.inference.threshold_f1_opt?'var(--sage)':'var(--ink)')}};">
        ${{(s.prob*100).toFixed(1)}}%
        ${{i>0 ? `<span style="font-size:0.78rem;color:${{delta<=0?'var(--sage)':'var(--terracotta)'}};">(${{delta>=0?'+':''}}${{delta.toFixed(1)}} pts)</span>` : '<span class="tag">Baseline</span>'}}
      </div>
      <div style="font-size:0.76rem;color:var(--muted);">
        ${{escHtml(s.rec.jr)}} &bull; OT: ${{escHtml(s.rec.ot)}} &bull; Stock: ${{s.rec.stk}} &bull; $${{s.rec.inc.toLocaleString()}}/mo &bull; WLB ${{s.rec.wlb}}/4
      </div>
    </div>`;
  }}).join('');
}}

/* SIM B: Batch 1,470-Employee Policy Simulator */
let savedPolicies = [];
function applyPolicyPreset(key) {{
  const p = {{
    baseline: ['Baseline (No Change)', 0, 0, 0, 0, 0],
    overtime_relief: ['OverTime Cap Only', 70, 0, 0, 50, 25],
    equity_raise: ['Pay + Stock Equity Grant', 0, 15, 100, 0, 0],
    comprehensive: ['Comprehensive Retention Pack', 80, 15, 100, 100, 75],
  }}[key];
  document.getElementById('polName').value = p[0];
  document.getElementById('polOT').value = p[1]; document.getElementById('polInc').value = p[2];
  document.getElementById('polStk').value = p[3]; document.getElementById('polWlb').value = p[4];
  document.getElementById('polTrv').value = p[5];
  runPolicySim();
}}

function evaluatePolicyParams(otPct, incPct, stkPct, wlbPct, trvPct) {{
  const tOpt = D.inference.threshold_f1_opt;
  let baseSum=0, newSum=0, baseFlag=0, newFlag=0;
  const deptStats = {{'Sales':{{n:0,b:0,a:0}}, 'Research & Development':{{n:0,b:0,a:0}}, 'Human Resources':{{n:0,b:0,a:0}}}};
  let otCount=0, stkCount=0, trvCount=0;
  D.records.forEach((r, idx) => {{
    const baseP = scoreRecord(r).prob;
    const mod = {{...r}};
    if (mod.ot==='Yes') {{ otCount++; if ((otCount % 100) < otPct) mod.ot = 'No'; }}
    if (mod.inc < 4500 && incPct > 0) mod.inc = Math.round(mod.inc * (1 + incPct/100));
    if (mod.stk === 0) {{ stkCount++; if ((stkCount % 100) < stkPct) mod.stk = 1; }}
    if (mod.wlb === 1 && wlbPct > 0 && ((idx % 4)*25 < wlbPct)) mod.wlb = 2;
    if (mod.js === 1 && wlbPct > 0 && ((idx % 4)*25 < wlbPct)) mod.js = 2;
    if (mod.bt === 'Travel_Frequently') {{ trvCount++; if ((trvCount % 100) < trvPct) mod.bt = 'Travel_Rarely'; }}
    const newP = scoreRecord(mod).prob;
    baseSum += baseP; newSum += newP;
    if (baseP >= tOpt) baseFlag++; if (newP >= tOpt) newFlag++;
    deptStats[r.d].n++; deptStats[r.d].b += baseP; deptStats[r.d].a += newP;
  }});
  const n = D.records.length;
  return {{
    baseMean: baseSum/n, newMean: newSum/n, baseFlag, newFlag,
    estRetained: Math.max(0, (baseSum - newSum)),
    deptStats
  }};
}}

function runPolicySim() {{
  const otPct=+document.getElementById('polOT').value, incPct=+document.getElementById('polInc').value,
        stkPct=+document.getElementById('polStk').value, wlbPct=+document.getElementById('polWlb').value,
        trvPct=+document.getElementById('polTrv').value;
  document.getElementById('polOTLbl').textContent = otPct+'%'; document.getElementById('polIncLbl').textContent = incPct+'%';
  document.getElementById('polStkLbl').textContent = stkPct+'%'; document.getElementById('polWlbLbl').textContent = wlbPct+'%';
  document.getElementById('polTrvLbl').textContent = trvPct+'%';

  const res = evaluatePolicyParams(otPct, incPct, stkPct, wlbPct, trvPct);
  document.getElementById('polBaseRisk').textContent = (res.baseMean*100).toFixed(2)+'%';
  document.getElementById('polBaseHigh').textContent = `${{res.baseFlag}} elevated-risk staff`;
  document.getElementById('polNewRisk').textContent = (res.newMean*100).toFixed(2)+'%';
  const relRed = res.baseMean > 0 ? ((res.baseMean - res.newMean)/res.baseMean)*100 : 0;
  document.getElementById('polDeltaRisk').textContent = `-${{relRed.toFixed(1)}}% relative risk (${{res.newFlag}} flagged)`;
  const grossSaved = res.estRetained * 15000;
  document.getElementById('polSummaryBox').innerHTML = `Simulating across all <strong>1,470 employees</strong> reduces expected departures by ~<strong>${{res.estRetained.toFixed(1)}} employees</strong>, avoiding ~<strong>$${{Math.round(grossSaved).toLocaleString()}}</strong> in turnover replacement costs (at $15k/hire).`;

  const deptItems = Object.entries(res.deptStats).map(([d,v]) => ({{
    label: d, val: (v.a/v.n)*100, text: `${{((v.b/v.n)*100).toFixed(1)}}% → ${{((v.a/v.n)*100).toFixed(1)}}%`
  }}));
  renderBars('svgPolicyDeptCompare', deptItems, 25, ()=>'#2f6f62');
}}

function savePolicySnapshot() {{
  const name = (document.getElementById('polName').value.trim() || 'Policy Snapshot').slice(0, 60);
  const ot=+document.getElementById('polOT').value, inc=+document.getElementById('polInc').value,
        stk=+document.getElementById('polStk').value, wlb=+document.getElementById('polWlb').value, trv=+document.getElementById('polTrv').value;
  const res = evaluatePolicyParams(ot, inc, stk, wlb, trv);
  if (savedPolicies.length >= 20) savedPolicies.shift();
  savedPolicies.push({{name, ot, inc, stk, wlb, trv, newMean:res.newMean, retained:res.estRetained, savings:res.estRetained*15000}});
  renderPolicyTable();
}}

function renderPolicyTable() {{
  document.getElementById('tblPolicySims').innerHTML = '<thead><tr><th>Policy Pack</th><th>Levers (OT / Pay+ / Stock / WLB / Travel)</th><th>Post-Policy Risk</th><th>Est. Retained</th><th>Gross Savings</th></tr></thead><tbody>' +
    savedPolicies.map(p => `<tr><td><strong>${{escHtml(p.name)}}</strong></td><td>${{p.ot}}% / +${{p.inc}}% / ${{p.stk}}% / ${{p.wlb}}% / ${{p.trv}}%</td><td>${{(p.newMean*100).toFixed(2)}}%</td><td><strong>${{p.retained.toFixed(1)}}</strong></td><td>$${{Math.round(p.savings).toLocaleString()}}</td></tr>`).join('') + '</tbody>';
}}

/* SIM C: Threshold & Operating Point Comparison */
let savedThresholds = [
  {{name:'Conservative (Default 0.50)', t:0.50}},
  {{name:'Balanced OOF F1-Optimal', t:D.inference.threshold_f1_opt}},
  {{name:'High-Recall Outreach', t:0.22}},
];
function setThresh(v) {{ document.getElementById('tSlider').value = numClamp(v, 0.05, 0.95, D.inference.threshold_f1_opt); updateROI(); }}
function readROIConfig() {{
  const repRaw = parseFloat(document.getElementById('cRep').value);
  const intRaw = parseFloat(document.getElementById('cInt').value);
  const succRaw = parseFloat(document.getElementById('cSucc').value);
  return {{
    rep: numClamp(repRaw, 0, 1000000, 15000),
    intc: numClamp(intRaw, 0, 100000, 1500),
    succ: numClamp(succRaw, 0, 100, 35) / 100.0,
  }};
}}
function computeThreshRow(t, rep, intc, succ) {{
  let tp=0,fp=0,tn=0,fn=0;
  D.test_stream.forEach(x=>{{ const pr=x.p>=t?1:0; if(x.y&&pr)tp++; else if(!x.y&&pr)fp++; else if(!x.y&&!pr)tn++; else fn++; }});
  const tot=tp+fp+tn+fn, acc=tot?(tp+tn)/tot:0, prec=(tp+fp)?tp/(tp+fp):0, rec=(tp+fn)?tp/(tp+fn):0, f1=(prec+rec)?2*prec*rec/(prec+rec):0;
  const net = tp*succ*rep - (tp+fp)*intc;
  return {{tp,fp,tn,fn,acc,prec,rec,f1,net}};
}}
function updateROI() {{
  const t = numClamp(document.getElementById('tSlider').value, 0.05, 0.95, D.inference.threshold_f1_opt);
  document.getElementById('tVal').textContent = t.toFixed(3);
  const {{rep, intc, succ}} = readROIConfig();
  const r = computeThreshRow(t, rep, intc, succ);
  document.getElementById('sAcc').textContent=(r.acc*100).toFixed(1)+'%'; document.getElementById('sF1').textContent=r.f1.toFixed(3);
  document.getElementById('sPR').textContent=`${{(r.prec*100).toFixed(0)}}% / ${{(r.rec*100).toFixed(0)}}%`;
  document.getElementById('cmTN').textContent=r.tn; document.getElementById('cmFP').textContent=r.fp;
  document.getElementById('cmFN').textContent=r.fn; document.getElementById('cmTP').textContent=r.tp;
  document.getElementById('sROI').innerHTML = `Reaches <strong>${{r.tp}}/47</strong> leavers &rarr; Net Test Savings: <strong>$${{Math.round(r.net).toLocaleString()}}</strong> (~$${{Math.round(r.net*5).toLocaleString()}} org scale)`;
  renderThreshTable();
}}
function saveThresholdSim() {{
  const t = numClamp(document.getElementById('tSlider').value, 0.05, 0.95, D.inference.threshold_f1_opt);
  if (savedThresholds.length >= 20) savedThresholds.shift();
  savedThresholds.push({{name:`Custom Operating Point (t=${{t.toFixed(2)}})`, t}});
  renderThreshTable();
}}
function renderThreshTable() {{
  const {{rep, intc, succ}} = readROIConfig();
  document.getElementById('tblThreshSims').innerHTML = '<thead><tr><th>Operating Point</th><th>t</th><th>Acc</th><th>Prec / Rec</th><th>F1</th><th>Net Test Savings</th></tr></thead><tbody>' +
    savedThresholds.map(op => {{
      const r = computeThreshRow(op.t, rep, intc, succ);
      return `<tr><td><strong>${{escHtml(op.name)}}</strong></td><td>${{op.t.toFixed(2)}}</td><td>${{(r.acc*100).toFixed(1)}}%</td><td>${{(r.prec*100).toFixed(0)}}% / ${{(r.rec*100).toFixed(0)}}%</td><td>${{r.f1.toFixed(3)}}</td><td><strong>$${{Math.round(r.net).toLocaleString()}}</strong></td></tr>`;
    }}).join('') + '</tbody>';
}}

/* Guided Sequential Tour */
const TOUR_STEPS = [
  {{ stage:0, el:'tourEthics', title:'01 · Synthetic Benchmark & Ethical Boundary', body:'Welcome! This portal guides judges sequentially through our 7-stage Datathon 2026 pipeline. First, note the synthetic IBM benchmark origin and our aggregate-only ethical rule.' }},
  {{ stage:0, el:'tourPipelineSvg', title:'01 · Multi-Folder Reconciliation Flow', body:'We loaded both workspace archives, verified SHA-256 identity, removed <strong>1,470 cross-archive duplicate rows</strong>, and locked a stratified 80/20 split before any feature fitting.' }},
  {{ stage:1, el:'tourImputeChart', title:'02 · Predictive Missing-Value Imputation', body:'Even with 0 NaNs in the raw data, we proved <strong>BayesianRidge MICE</strong> recovers MonthlyIncome at R&sup2;=0.888 (vs -0.116 for Median) inside our sklearn pipeline.' }},
  {{ stage:2, el:'tourFilters', title:'03 · Interactive Workforce Slice Explorer', body:'Filter the 1,470 canonical employees dynamically by Department, Job Role, OverTime, Tenure Band, or Out-of-Sample Model Risk Tier.' }},
  {{ stage:2, el:'tourScatter', title:'03 · Age vs Monthly Income Scatter & Heatmap', body:'Hover any employee dot to inspect the &lt;35 yrs &amp; &lt;$5k attrition cluster, alongside our OverTime &times; Work-Life Balance burnout matrix (up to 45.5% attrition).' }},
  {{ stage:3, el:'tourCurves', title:'04 · 15-Model Zero-Leakage Evaluation', body:'On the 294 held-out test records, ElasticNet Logistic Regression achieved <strong>{champ_cv_auc:.4f} CV AUC</strong> and <strong>{champ_test_auc:.4f} Test AUC</strong> ({pr_lift}&times; Precision-Recall lift).' }},
  {{ stage:4, el:'tourRadar', title:'05 · 6-Axis Error Cohort Radar & Fairness Audit', body:'Compare caught leavers vs missed senior leavers (FN) and satisfied false alarms (FP), and see how Kamiran-Calders Reweighing fixes Age &lt;30 disparity ({age_dir_plain:.3f} &rarr; {age_dir_rw:.3f}).' }},
  {{ stage:5, el:'tourSimTabs', title:'06 · Multi-Simulation Mode (3 Interactive Labs)', body:'Use Simulation Mode to (A) save &amp; compare multiple What-If cohort runs, (B) simulate org-wide policies across all 1,470 employees live, and (C) compare decision thresholds.' }},
  {{ stage:5, el:'tourPredictor', title:'06 · Side-by-Side Scenario Comparison', body:'Adjust role, overtime, income, or stock options and click <strong>+ Save Simulation to Compare</strong> to benchmark multiple scenarios side-by-side.' }},
  {{ stage:6, el:'tourPlaybook', title:'07 · Retention Playbook & Safeguards', body:'Conclude with our 4 data-backed organization-level interventions and mandatory prohibition against individual punitive profiling.' }},
];
let tourIdx = 0, prevHl = null;
function startTour() {{ tourIdx=0; document.getElementById('tourBackdrop').style.display='block'; document.getElementById('tourCard').style.display='block'; renderTourStep(); }}
function endTour() {{ document.getElementById('tourBackdrop').style.display='none'; document.getElementById('tourCard').style.display='none'; if(prevHl){{prevHl.classList.remove('tour-highlight');prevHl=null;}} }}
function nextTourStep() {{ if(tourIdx<TOUR_STEPS.length-1){{tourIdx++;renderTourStep();}} else endTour(); }}
function prevTourStep() {{ if(tourIdx>0){{tourIdx--;renderTourStep();}} }}
function renderTourStep() {{
  const s=TOUR_STEPS[tourIdx]; goStage(s.stage);
  if(s.stage===5) switchSimPane('simA', document.querySelector('.sim-tab'));
  if(prevHl) prevHl.classList.remove('tour-highlight');
  const el=document.getElementById(s.el);
  if(el){{ el.classList.add('tour-highlight'); el.scrollIntoView({{behavior:'smooth', block:'center'}}); prevHl=el; }}
  document.getElementById('tourKicker').textContent=`GUIDED TOUR · STEP ${{tourIdx+1}} OF ${{TOUR_STEPS.length}}`;
  document.getElementById('tourTitle').innerHTML=s.title;
  document.getElementById('tourBody').innerHTML=s.body;
  document.getElementById('tourProgFill').style.width=`${{((tourIdx+1)/TOUR_STEPS.length)*100}}%`;
  document.getElementById('tourPrevBtn').disabled=tourIdx===0;
  document.getElementById('tourNextBtn').innerHTML=tourIdx===TOUR_STEPS.length-1?'Finish Tour &#10003;':'Next &rarr;';
}}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') endTour(); }});

initControls();
renderStages1And2();
updateEDA();
renderEDAStatic();
renderStage4And5();
runLivePredictor();
resetCohortSims();
const defPol1 = evaluatePolicyParams(0,0,0,0,0), defPol2 = evaluatePolicyParams(70,0,0,50,25), defPol3 = evaluatePolicyParams(80,15,100,100,75);
savedPolicies = [
  {{name:'1. Status Quo Baseline', ot:0, inc:0, stk:0, wlb:0, trv:0, newMean:defPol1.newMean, retained:0, savings:0}},
  {{name:'2. OverTime Cap + Coaching', ot:70, inc:0, stk:0, wlb:50, trv:25, newMean:defPol2.newMean, retained:defPol2.estRetained, savings:defPol2.estRetained*15000}},
  {{name:'3. Comprehensive Retention Pack', ot:80, inc:15, stk:100, wlb:100, trv:75, newMean:defPol3.newMean, retained:defPol3.estRetained, savings:defPol3.estRetained*15000}},
];
renderPolicyTable();
runPolicySim();
updateROI();
</script>
</body>
</html>
"""
    out_dash = DASHBOARD_DIR / "hr_attrition_dashboard.html"
    out_idx = DASHBOARD_DIR / "index.html"
    out_deliv = DELIVERABLES_DIR / "hr_attrition_dashboard.html"
    out_dash.write_text(html, encoding="utf-8")
    shutil.copy2(out_dash, out_idx)
    shutil.copy2(out_dash, out_deliv)
    return str(out_dash)


if __name__ == "__main__":
    p = build_dashboard()
    print("Sequential Neutral Portal generated successfully:", p)
