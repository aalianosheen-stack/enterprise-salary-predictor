from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# Define project base path dynamically
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw_pharmacy_data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def run_training_pipeline() -> None:
    """Executes end-to-end data preprocessing, model benchmarking, and artifact serialization."""
    print("🚀 Starting Automated ML Pipeline Execution...")

    # Ensure target output directories exist
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data Ingestion
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"❌ Raw dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"📥 Loaded dataset with shape: {df.shape}")

    # 2. Dynamic Target Column Detection
    target_col = next((col for col in df.columns if "sale" in col.lower()), None)
    if target_col is None:
        raise KeyError("❌ Target sales column not found in dataset.")

    feature_cols = [c for c in ["store_id", "promo", "is_holiday", "daily_customers", "day_of_week", "category"] if c in df.columns]
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Enforce data types for string categories
    for col in ["category", "day_of_week"]:
        if col in X.columns:
            X[col] = X[col].astype(str)

    # 3. Pipeline Construction
    numeric_features = [c for c in ["store_id", "promo", "is_holiday", "daily_customers"] if c in X.columns]
    categorical_features = [c for c in ["category", "day_of_week"] if c in X.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    # 4. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Fit transformer strictly on training data
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Save processed numpy matrices
    np.save(PROCESSED_DIR / "X_train.npy", X_train_proc)
    np.save(PROCESSED_DIR / "X_test.npy", X_test_proc)
    np.save(PROCESSED_DIR / "y_train.npy", y_train.to_numpy())
    np.save(PROCESSED_DIR / "y_test.npy", y_test.to_numpy())

    # 5. Model Benchmarking
    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    best_score = -float("inf")
    best_model = None
    best_name = ""

    print("\n📊 Benchmarking Candidate Models:")
    print("-" * 55)

    for name, model in candidate_models.items():
        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print(f"🔹 {name:<20} | R²: {r2:.4f} | MAE: ${mae:.2f} | RMSE: ${rmse:.2f}")

        if r2 > best_score:
            best_score = r2
            best_model = model
            best_name = name

    # 6. Artifact Serialization
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")

    print("-" * 55)
    print(f"🏆 Winning Model: {best_name} (R² = {best_score:.4f})")
    print(f"✅ Saved preprocessor and best model to: {MODELS_DIR}/")


if __name__ == "__main__":
    run_training_pipeline()