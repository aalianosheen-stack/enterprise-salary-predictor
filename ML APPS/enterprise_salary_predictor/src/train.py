"""Enterprise Salary Predictor - Production Training Pipeline."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw_salary_data.csv"
MODELS_DIR = BASE_DIR / "models"


def run_training() -> None:
    """Executes feature engineering, model training, and artifact export."""
    print("🚀 Starting Enterprise Salary Pipeline Training...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Feature Schema Alignment
    if "experience" in df.columns and "years_experience" not in df.columns:
        df["years_experience"] = df["experience"]

    if "experience_squared" not in df.columns:
        df["experience_squared"] = df["years_experience"] ** 2

    feature_cols = ["age", "edu_level", "experience", "experience_squared"]

    # Verify required columns exist
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        # Fallback to simple experience model if multi-features do not exist
        feature_cols = ["years_experience"]

    X = df[feature_cols]
    y = df["salary"] if "salary" in df.columns else df["salary_usd"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"📊 Model Trained Successfully | R2: {r2:.4f} | MAE: ${mae:.2f}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / "my_linear_regression_model.pkl")
    print(
        f"✅ Overwritten model artifact with correct schema at {MODELS_DIR}/my_linear_regression_model.pkl"
    )


if __name__ == "__main__":
    run_training()