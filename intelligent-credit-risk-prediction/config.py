from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_FILE = RAW_DATA_DIR / "credit_risk.csv"
PROCESSED_TRAIN_FILE = PROCESSED_DATA_DIR / "train_features.parquet"
PROCESSED_TEST_FILE = PROCESSED_DATA_DIR / "test_features.parquet"

METRICS_REPORT_FILE = REPORTS_DIR / "evaluation_metrics.json"
BEST_MODEL_META_FILE = MODELS_DIR / "best_model_metadata.json"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.joblib"
FEATURE_ENGINEER_FILE = MODELS_DIR / "feature_engineer.joblib"

MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
    "XGBoost": MODELS_DIR / "xgboost_model.joblib",
}

FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "previous_defaults",
]

TARGET_COLUMN = "loan_status"
RANDOM_STATE = 42
TEST_SIZE = 0.2
RISK_THRESHOLD = 0.50

SYNTHETIC_SAMPLE_SIZE = 8000

for directory in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)