"""
Data Collection, Multi-Source Reconciliation, Quality Audit, Cleaning,
and Zero-Leakage Domain Feature Engineering Pipeline.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    AIF360_CSV,
    ARCHIVE_CSV,
    BASE_NUMERIC_COLUMNS,
    BUSINESS_TRAVEL_ORDER,
    CONSTANT_COLUMNS,
    DATA_DIR,
    DATASET_METADATA,
    DROP_COLUMNS,
    IDENTIFIER_COLUMNS,
    NOMINAL_COLUMNS,
    ORDINAL_CODEBOOK,
    ORDINAL_STRING_COLUMNS,
    TARGET_COLUMN,
    TARGET_MAPPING,
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 checksum of a file for provenance verification."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_reconcile_datasets() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load datasets from BOTH workspace folders (archive/ and employee-attrition-aif360-master/),
    verify cryptographic hashes and schema consistency, reconcile/deduplicate to prevent
    duplicate row leakage across train/test splits, and return the canonical DataFrame.
    """
    if not ARCHIVE_CSV.exists():
        raise FileNotFoundError(f"Missing primary dataset: {ARCHIVE_CSV}")
    if not AIF360_CSV.exists():
        raise FileNotFoundError(f"Missing secondary dataset: {AIF360_CSV}")

    df_archive = pd.read_csv(ARCHIVE_CSV)
    df_aif360 = pd.read_csv(AIF360_CSV)

    # Normalize string columns to standard Python object dtype for downstream compatibility
    for df in (df_archive, df_aif360):
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(object)

    sha_archive = compute_sha256(ARCHIVE_CSV)
    sha_aif360 = compute_sha256(AIF360_CSV)
    exact_match = bool(df_archive.equals(df_aif360))
    columns_match = list(df_archive.columns) == list(df_aif360.columns)

    # Defensive union & deduplication in case external runs supply partial updates
    combined = pd.concat([df_archive, df_aif360], ignore_index=True)
    before_dedup = len(combined)
    canonical_df = combined.drop_duplicates().reset_index(drop=True)
    after_dedup = len(canonical_df)

    reconciliation_report = {
        "archive_source": str(ARCHIVE_CSV),
        "archive_shape": list(df_archive.shape),
        "archive_sha256": sha_archive,
        "aif360_source": str(AIF360_CSV),
        "aif360_shape": list(df_aif360.shape),
        "aif360_sha256": sha_aif360,
        "exact_sha256_match": sha_archive == sha_aif360,
        "exact_dataframe_match": exact_match,
        "columns_identical": columns_match,
        "combined_rows_before_dedup": int(before_dedup),
        "canonical_rows_after_dedup": int(after_dedup),
        "duplicate_rows_prevented": int(before_dedup - after_dedup),
    }
    return canonical_df, reconciliation_report


def audit_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform comprehensive data quality, domain consistency, constant-feature,
    outlier, and class-balance diagnostics.
    """
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_per_col.values()))
    exact_duplicates = int(df.duplicated().sum())
    non_id_cols = [c for c in df.columns if c != "EmployeeNumber"]
    feature_space_duplicates = int(df[non_id_cols].duplicated().sum())
    dup_emp_ids = int(df["EmployeeNumber"].duplicated().sum()) if "EmployeeNumber" in df.columns else 0

    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    constant_details = {
        col: str(df[col].iloc[0]) for col in constant_cols
    }

    # Check domain invariants & logical consistency
    domain_checks = {
        "TotalWorkingYears_lt_YearsAtCompany": int((df["TotalWorkingYears"] < df["YearsAtCompany"]).sum()),
        "YearsAtCompany_lt_YearsInCurrentRole": int((df["YearsAtCompany"] < df["YearsInCurrentRole"]).sum()),
        "YearsAtCompany_lt_YearsSinceLastPromotion": int((df["YearsAtCompany"] < df["YearsSinceLastPromotion"]).sum()),
        "YearsAtCompany_lt_YearsWithCurrManager": int((df["YearsAtCompany"] < df["YearsWithCurrManager"]).sum()),
        "Age_minus_TotalWorkingYears_lt_14": int(((df["Age"] - df["TotalWorkingYears"]) < 14).sum()),
        "PerformanceRating_unique_values": sorted(df["PerformanceRating"].unique().tolist()),
        "EmployeeNumber_min_max": [int(df["EmployeeNumber"].min()), int(df["EmployeeNumber"].max())],
        "NumCompaniesWorked_zero_count": int((df["NumCompaniesWorked"] == 0).sum()),
    }

    # Outlier & skewness summary for numeric columns (IQR method)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_profile: Dict[str, Dict[str, Any]] = {}
    for col in numeric_cols:
        s = df[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0
        numeric_profile[col] = {
            "dtype": str(s.dtype),
            "nunique": int(s.nunique()),
            "min": float(s.min()),
            "q25": q1,
            "median": float(s.median()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "q75": q3,
            "max": float(s.max()),
            "skewness": round(float(s.skew()), 4) if s.nunique() > 1 else 0.0,
            "iqr_outlier_count": iqr_outliers,
        }

    target_counts = {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().items()}
    target_props = {str(k): round(float(v), 4) for k, v in df[TARGET_COLUMN].value_counts(normalize=True).items()}

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "total_cells": int(df.shape[0] * df.shape[1]),
        "total_missing_values": total_missing,
        "missing_per_column": missing_per_col,
        "exact_duplicate_rows": exact_duplicates,
        "feature_space_duplicates_excl_id": feature_space_duplicates,
        "duplicate_employee_numbers": dup_emp_ids,
        "constant_columns": constant_details,
        "domain_consistency_checks": domain_checks,
        "target_counts": target_counts,
        "target_proportions": target_props,
        "imbalance_ratio_neg_to_pos": round(target_counts["No"] / max(target_counts["Yes"], 1), 4),
        "numeric_profile": numeric_profile,
    }


def clean_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw DataFrame:
      - Strip extraneous whitespace in string columns
      - Validate ordinal scales and categorical values
      - Create binary numeric target 'AttritionBinary' alongside clean label
      - Drop constant zero-variance columns and EmployeeNumber for the ML-ready DataFrame
    Returns:
      cleaned_eda_df: Cleaned DataFrame retaining readable labels (minus constants) for EDA/dashboard
      ml_ready_df: Cleaned DataFrame ready for zero-leakage train/test splitting (X + y)
      cleaning_log: Dictionary documenting every cleaning action
    """
    df = raw_df.copy()

    # Strip whitespace on categorical strings
    str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    stripped_cols = []
    for col in str_cols:
        original = df[col].astype(str)
        cleaned = original.str.strip()
        if not original.equals(cleaned):
            stripped_cols.append(col)
        df[col] = cleaned.astype(object)

    # Validate expected ordinal ranges
    range_violations = {}
    for col, mapping in ORDINAL_CODEBOOK.items():
        valid_keys = set(mapping.keys())
        observed = set(df[col].unique().tolist())
        unexpected = sorted(list(observed - valid_keys))
        if unexpected:
            range_violations[col] = unexpected

    # Retain human-readable copy without constant columns (EmployeeNumber retained in EDA copy for auditability only)
    cleaned_eda_df = df.drop(columns=[c for c in CONSTANT_COLUMNS if c in df.columns]).copy()
    cleaned_eda_df["AttritionFlag"] = cleaned_eda_df[TARGET_COLUMN].map(TARGET_MAPPING).astype(int)

    # ML-ready copy drops both constants AND EmployeeNumber identifier
    ml_ready_df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    ml_ready_df[TARGET_COLUMN] = ml_ready_df[TARGET_COLUMN].map(TARGET_MAPPING).astype(int)

    cleaning_log = {
        "whitespace_stripped_columns": stripped_cols,
        "ordinal_range_violations": range_violations,
        "dropped_constant_columns": CONSTANT_COLUMNS,
        "dropped_identifier_columns": IDENTIFIER_COLUMNS,
        "ml_ready_shape": list(ml_ready_df.shape),
        "ml_feature_columns": [c for c in ml_ready_df.columns if c != TARGET_COLUMN],
        "caution_columns_notes": {
            "EmployeeCount": "Constant=1 across all 1,470 rows -> zero variance, dropped.",
            "Over18": "Constant='Y' across all 1,470 rows -> zero variance, dropped.",
            "StandardHours": "Constant=80 across all 1,470 rows -> zero variance, dropped.",
            "EmployeeNumber": "Arbitrary ID (1..2068 with gaps) -> non-generalizable identifier, dropped from ML.",
            "PerformanceRating": "Only values 3 (Excellent) and 4 (Outstanding) appear; ratings 1 & 2 absent.",
            "DailyRate_HourlyRate_MonthlyRate": "Synthetic billing/rate attributes weakly correlated with MonthlyIncome; checked carefully during feature importance.",
            "Gender_Age_MaritalStatus": "Protected demographic attributes; audited for algorithmic fairness and never used for punitive profiling.",
        },
    }
    return cleaned_eda_df, ml_ready_df, cleaning_log


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless row-wise domain feature engineering transformer for HR attrition.
    Because every feature is computed row-by-row from deterministic domain formulas
    without cross-row aggregation, this step introduces zero train/test leakage.
    """

    def __init__(self, include_engineered: bool = True):
        self.include_engineered = include_engineered
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None):
        X_df = self._transform_df(X)
        self.feature_names_out_ = list(X_df.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._transform_df(X)

    def _transform_df(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Normalize string dtypes cleanly
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(object)

        if not self.include_engineered:
            return df

        travel_map = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
        overtime_flag = (df["OverTime"] == "Yes").astype(float)
        travel_num = df["BusinessTravel"].map(travel_map).fillna(1.0).astype(float)

        sat_cols = [
            "EnvironmentSatisfaction",
            "JobSatisfaction",
            "RelationshipSatisfaction",
            "WorkLifeBalance",
        ]
        overall_sat = df[sat_cols].mean(axis=1)
        sat_min = df[sat_cols].min(axis=1)

        # Career & tenure dynamics
        df["TenureToExperienceRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1.0)
        df["PromotionStagnationRatio"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1.0)
        df["RoleStagnationRatio"] = df["YearsInCurrentRole"] / (df["YearsAtCompany"] + 1.0)
        df["ManagerStabilityRatio"] = df["YearsWithCurrManager"] / (df["YearsAtCompany"] + 1.0)
        df["AvgTenurePerCompany"] = df["TotalWorkingYears"] / (df["NumCompaniesWorked"] + 1.0)
        df["PriorExperienceYears"] = np.maximum(df["TotalWorkingYears"] - df["YearsAtCompany"], 0.0)
        df["PriorJobHoppingRate"] = df["NumCompaniesWorked"] / (df["PriorExperienceYears"] + 1.0)
        df["LogYearsAtCompany"] = np.log1p(df["YearsAtCompany"])
        df["LogTotalWorkingYears"] = np.log1p(df["TotalWorkingYears"])
        df["FirstYearTenureFlag"] = (df["YearsAtCompany"] <= 1).astype(float)
        df["HighJobHopperFlag"] = (df["NumCompaniesWorked"] >= 5).astype(float)

        # Compensation efficiency
        df["IncomePerExperienceYear"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1.0)
        df["IncomePerAge"] = df["MonthlyIncome"] / np.maximum(df["Age"], 18.0)
        df["LogMonthlyIncome"] = np.log1p(df["MonthlyIncome"])

        # Satisfaction, engagement & workload burnout risk
        df["OverallSatisfactionMean"] = overall_sat
        df["SatisfactionMin"] = sat_min
        df["LowRatingCount"] = (
            (df["EnvironmentSatisfaction"] == 1).astype(float)
            + (df["JobSatisfaction"] == 1).astype(float)
            + (df["WorkLifeBalance"] == 1).astype(float)
            + (df["JobInvolvement"] == 1).astype(float)
        )
        df["EngagementComposite"] = df["JobInvolvement"] * overall_sat
        df["OverTimeFlag"] = overtime_flag
        df["BusinessTravelOrdinal"] = travel_num
        df["OverTime_x_LowWLB"] = overtime_flag * (5.0 - df["WorkLifeBalance"])
        df["OverTime_x_Distance"] = overtime_flag * df["DistanceFromHome"]
        df["BurnoutRiskIndex"] = overtime_flag * (travel_num + 1.0) * (5.0 - df["WorkLifeBalance"])
        df["NoStockFlag"] = (df["StockOptionLevel"] == 0).astype(float)
        df["NoStockAndOverTime"] = ((df["StockOptionLevel"] == 0) & (overtime_flag == 1.0)).astype(float)
        df["FreqTravel_x_OverTime"] = ((df["BusinessTravel"] == "Travel_Frequently") & (overtime_flag == 1.0)).astype(float)
        df["Single_x_OverTime"] = ((df["MaritalStatus"] == "Single") & (overtime_flag == 1.0)).astype(float)
        df["EarlyCareerFlag"] = ((df["TotalWorkingYears"] <= 3) & (df["Age"] <= 28)).astype(float)
        df["PromotionGapYears"] = df["YearsAtCompany"] - df["YearsSinceLastPromotion"]

        return df


class GroupRelativeFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Zero-leakage group-relative transformer.
    Computes peer-cohort baselines (e.g., median MonthlyIncome per (JobRole, JobLevel)
    and mean YearsSinceLastPromotion per JobLevel) STRICTLY from the training fold in .fit(),
    and applies those frozen baselines during .transform().
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.role_level_income_medians_: Dict[Tuple[str, int], float] = {}
        self.role_income_medians_: Dict[str, float] = {}
        self.global_income_median_: float = 0.0
        self.level_promo_means_: Dict[int, float] = {}
        self.global_promo_mean_: float = 0.0

    def fit(self, X: pd.DataFrame, y: Any = None):
        if not self.enabled:
            return self
        self.global_income_median_ = float(X["MonthlyIncome"].median())
        self.role_income_medians_ = (
            X.groupby("JobRole")["MonthlyIncome"].median().to_dict()
        )
        self.role_level_income_medians_ = (
            X.groupby(["JobRole", "JobLevel"])["MonthlyIncome"].median().to_dict()
        )
        self.global_promo_mean_ = float(X["YearsSinceLastPromotion"].mean())
        self.level_promo_means_ = (
            X.groupby("JobLevel")["YearsSinceLastPromotion"].mean().to_dict()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if not self.enabled:
            return df

        peer_medians = []
        for role, lvl in zip(df["JobRole"], df["JobLevel"]):
            val = self.role_level_income_medians_.get(
                (role, int(lvl)),
                self.role_income_medians_.get(role, self.global_income_median_),
            )
            peer_medians.append(float(val))
        peer_medians_arr = np.asarray(peer_medians, dtype=float)

        df["IncomeToPeerMedianRatio"] = df["MonthlyIncome"].to_numpy(dtype=float) / np.maximum(peer_medians_arr, 1.0)
        df["IncomeDiffFromPeerMedian"] = df["MonthlyIncome"].to_numpy(dtype=float) - peer_medians_arr

        level_promo = df["JobLevel"].map(self.level_promo_means_).fillna(self.global_promo_mean_).to_numpy(dtype=float)
        df["PromoLagVsLevelMean"] = df["YearsSinceLastPromotion"].to_numpy(dtype=float) - level_promo
        return df


def benchmark_predictive_imputers(ml_ready_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate missing-value prediction & replacement accuracy strictly on the training split:
    Masks 10% of values across correlated numeric HR fields and benchmarks SimpleImputer(median),
    KNNImputer(k=5, distance), and IterativeImputer(BayesianRidge MICE) on RMSE, MAE, and R^2.
    """
    from config import RANDOM_STATE, TEST_SIZE

    X = ml_ready_df.drop(columns=[TARGET_COLUMN])
    y = ml_ready_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_tr, _ = train_test_split(X, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    num_cols = [
        "Age", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
        "JobLevel", "JobSatisfaction", "MonthlyIncome", "NumCompaniesWorked",
        "PercentSalaryHike", "TotalWorkingYears", "WorkLifeBalance",
        "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
        "YearsWithCurrManager",
    ]
    target_eval_cols = ["MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "Age"]

    rng = np.random.default_rng(RANDOM_STATE)
    X_num = X_tr[num_cols].to_numpy(dtype=float)
    X_masked = X_num.copy()
    mask_map = {}
    for col_name in target_eval_cols:
        c_idx = num_cols.index(col_name)
        mask = rng.random(len(X_num)) < 0.12
        mask_map[col_name] = mask
        X_masked[mask, c_idx] = np.nan

    scaler = StandardScaler()
    X_scaled_ref = scaler.fit_transform(X_num)
    X_masked_scaled = X_scaled_ref.copy()
    for col_name, mask in mask_map.items():
        c_idx = num_cols.index(col_name)
        X_masked_scaled[mask, c_idx] = np.nan

    imputers = {
        "SimpleImputer_Median": SimpleImputer(strategy="median"),
        "KNNImputer_k5_Distance": KNNImputer(n_neighbors=5, weights="distance"),
        "IterativeImputer_BayesianRidge_MICE": IterativeImputer(
            estimator=BayesianRidge(), max_iter=20, random_state=RANDOM_STATE
        ),
    }

    results = []
    for imp_name, imp in imputers.items():
        imputed_scaled = imp.fit_transform(X_masked_scaled)
        imputed_orig = scaler.inverse_transform(imputed_scaled)
        col_metrics = {}
        r2_list = []
        for col_name, mask in mask_map.items():
            c_idx = num_cols.index(col_name)
            y_true_m = X_num[mask, c_idx]
            y_pred_m = imputed_orig[mask, c_idx]
            rmse = float(np.sqrt(mean_squared_error(y_true_m, y_pred_m)))
            mae = float(mean_absolute_error(y_true_m, y_pred_m))
            r2 = float(r2_score(y_true_m, y_pred_m))
            r2_list.append(r2)
            col_metrics[col_name] = {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}
        results.append({
            "imputer": imp_name,
            "mean_r2_across_fields": round(float(np.mean(r2_list)), 4),
            "per_field": col_metrics,
        })

    results.sort(key=lambda x: x["mean_r2_across_fields"], reverse=True)
    return {
        "mask_fraction": 0.12,
        "training_rows_evaluated": int(len(X_tr)),
        "benchmark_results": results,
        "best_imputer": results[0]["imputer"],
    }


def run_data_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute Steps 1 & 2: load, reconcile, audit, clean, benchmark predictive imputers, and save artifacts."""
    raw_df, reconciliation_report = load_and_reconcile_datasets()
    quality_audit = audit_data_quality(raw_df)
    cleaned_eda_df, ml_ready_df, cleaning_log = clean_dataset(raw_df)
    imputation_benchmark = benchmark_predictive_imputers(ml_ready_df)

    # Save cleaned datasets
    cleaned_eda_path = DATA_DIR / "cleaned_hr_attrition.csv"
    ml_ready_path = DATA_DIR / "ml_ready_hr_attrition.csv"
    cleaned_eda_df.to_csv(cleaned_eda_path, index=False)
    ml_ready_df.to_csv(ml_ready_path, index=False)

    full_audit = {
        "metadata": DATASET_METADATA,
        "reconciliation": reconciliation_report,
        "quality_audit": quality_audit,
        "cleaning_log": cleaning_log,
        "predictive_imputation_benchmark": imputation_benchmark,
        "saved_files": {
            "cleaned_eda_csv": str(cleaned_eda_path),
            "ml_ready_csv": str(ml_ready_path),
        },
    }
    audit_path = DATA_DIR / "data_audit_summary.json"
    audit_path.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")

    return cleaned_eda_df, ml_ready_df, full_audit


if __name__ == "__main__":
    eda_df, ml_df, summary = run_data_pipeline()
    print("Reconciliation exact match:", summary["reconciliation"]["exact_dataframe_match"])
    print("Duplicate rows prevented:", summary["reconciliation"]["duplicate_rows_prevented"])
    print("EDA cleaned shape:", eda_df.shape, "| ML-ready shape:", ml_df.shape)
    print("Missing values:", summary["quality_audit"]["total_missing_values"])
    print("Target counts:", summary["quality_audit"]["target_counts"])
