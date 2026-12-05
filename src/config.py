"""
Configuration, constants, schema definitions, and domain mappings
for the Interdisciplinary Datathon 2026 — Domain F: Human Resources
(Employee Attrition & Workforce Retention Insights).
"""
import os
from pathlib import Path

# Directory paths
BASE_DIR = Path(r"c:\Users\suraj\Desktop\Datathon")
MPL_CACHE_DIR = BASE_DIR / ".mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
ARCHIVE_CSV = BASE_DIR / "archive" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
AIF360_CSV = BASE_DIR / "employee-attrition-aif360-master" / "data" / "emp_attrition.csv"

DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"
DASHBOARD_DIR = BASE_DIR / "dashboard"
DELIVERABLES_DIR = BASE_DIR / "Deliverables"

for _d in [DATA_DIR, FIGURES_DIR, MODELS_DIR, DASHBOARD_DIR, DELIVERABLES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_CV_SPLITS = 5

# Columns to drop prior to modeling (zero-variance constants + pure identifier)
CONSTANT_COLUMNS = ["EmployeeCount", "Over18", "StandardHours"]
IDENTIFIER_COLUMNS = ["EmployeeNumber"]
DROP_COLUMNS = CONSTANT_COLUMNS + IDENTIFIER_COLUMNS

# Protected / sensitive attributes (used ONLY for aggregate fairness audit,
# flagged as ethically sensitive for individual decision-making)
PROTECTED_ATTRIBUTES = ["Gender", "Age", "MaritalStatus"]

# Target definition
TARGET_COLUMN = "Attrition"
TARGET_MAPPING = {"No": 0, "Yes": 1}

# Codebook ordinal mappings (from Kaggle & IBM documentation)
ORDINAL_CODEBOOK = {
    "Education": {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"},
    "EnvironmentSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobInvolvement": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "PerformanceRating": {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"},
    "RelationshipSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
}

BUSINESS_TRAVEL_ORDER = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

NOMINAL_COLUMNS = [
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

ORDINAL_STRING_COLUMNS = ["BusinessTravel"]

# Numeric columns kept after dropping constants & ID
BASE_NUMERIC_COLUMNS = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# Dataset metadata for governance & citation
DATASET_METADATA = {
    "title": "IBM HR Analytics Employee Attrition & Performance",
    "nature": "Fictional / Synthetic benchmark dataset created by IBM data scientists (NOT real IBM employee records)",
    "sources": [
        "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset",
        "https://github.com/IBM/employee-attrition-aif360",
    ],
    "licenses": [
        "Open Database License (ODbL v1.0)",
        "Database Contents License (DbCL v1.0)",
        "Apache License 2.0 (AIF360 code pattern)",
    ],
    "time_period": "Static cross-sectional synthetic benchmark snapshot (no calendar timestamp column)",
    "record_count": 1470,
    "raw_feature_count": 35,
}
