"""
src/train.py
------------
Production training script for the Salary Prediction Engine.
Loads processed datasets, fits the Gradient Boosting model, and exports the serialized model artifact.
"""

from pathlib import Path
from typing import Tuple
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, root_mean_squared_error


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Loads processed training and testing split datasets."""
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").values.ravel()
    y_test = pd.read_csv(data_dir / "y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


def train_and_evaluate() -> None:
    """Executes model training, evaluation logging, and artifact export."""
    data_dir = Path("data/processed")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading processed datasets...")
    X_train, X_test, y_train, y_test = load_data(data_dir)

    print("[INFO] Training Gradient Boosting Regressor model...")
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predictions and Evaluation
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print("\n--- MODEL PERFORMANCE ---")
    print(f"R2 Score : {r2:.4f}")
    print(f"MAE      : ${mae:.2f}")
    print(f"RMSE     : ${rmse:.2f}")

    # Export Model Artifact
    model_path = models_dir / "best_model.pkl"
    joblib.dump(model, model_path)
    print(f"\n[SUCCESS] Model successfully saved to: {model_path.resolve()}")


if __name__ == "__main__":
    train_and_evaluate()
  