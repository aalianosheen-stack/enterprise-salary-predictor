"""Enterprise Salary Predictor - Inference Engine Module."""

from pathlib import Path
from typing import Dict
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "my_linear_regression_model.pkl"


class SalaryPredictor:
    """Inference engine for loading linear regression model and serving salary predictions."""

    def __init__(self) -> None:
        self.model_path = MODEL_PATH
        self._load_model()

    def _load_model(self) -> None:
        """Loads serialized model artifact from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. Run src/train.py first."
            )
        self.model = joblib.load(self.model_path)

    def predict(self, years_experience: float) -> Dict[str, float]:
        """Predicts annual compensation given years of experience."""
        input_df = pd.DataFrame(
            [[years_experience]], columns=["years_experience"]
        )
        pred_salary = float(self.model.predict(input_df)[0])

        return {
            "predicted_salary_usd": round(pred_salary, 2),
            "estimated_low_usd": round(pred_salary * 0.95, 2),
            "estimated_high_usd": round(pred_salary * 1.05, 2),
        }