"""
src/predict.py
--------------
Inference pipeline for serving single predictions using the trained artifact.
"""

import joblib
import pandas as pd
from pathlib import Path
from typing import Dict, Union


class SalaryPredictor:
    def __init__(self, model_path: Union[str, Path] = "models/best_model.pkl") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.model_path.resolve()}")
        self.model = joblib.load(self.model_path)

    def predict(self, input_features: Dict[str, Union[int, float]]) -> float:
        """
        Accepts raw feature input dict, applies required transformation,
        and returns predicted salary.
        """
        exp = input_features["experience"]
        exp_sq = exp ** 2

        df_input = pd.DataFrame([{
            "age": input_features["age"],
            "edu_level": input_features["edu_level"],
            "experience": exp,
            "experience_squared": exp_sq
        }])

        prediction = self.model.predict(df_input)[0]
        return float(prediction)


if __name__ == "__main__":
    # Smoke test prediction pipeline
    predictor = SalaryPredictor()
    sample_data = {"age": 30, "edu_level": 3, "experience": 6}
    predicted_salary = predictor.predict(sample_data)
    print(f"[TEST PREDICTION] Estimated Salary: ${predicted_salary:,.2f}")