from pathlib import Path
import joblib
import pandas as pd

# Define paths relative to project root
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH = MODELS_DIR / "best_model.pkl"


def predict_sales(input_data: pd.DataFrame) -> float:
    """Loads preprocessor and model artifacts to predict store sales in USD."""
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(f"❌ Preprocessor artifact not found at {PREPROCESSOR_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"❌ Trained model artifact not found at {MODEL_PATH}")

    # Load serialized pipeline components
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    # Force explicit string type for categorical features
    for col in ["category", "day_of_week"]:
        if col in input_data.columns:
            input_data[col] = input_data[col].astype(str)

    # Force explicit float/int for numerical features
    num_cols = ["store_id", "promo", "is_holiday", "daily_customers"]
    for col in num_cols:
        if col in input_data.columns:
            input_data[col] = pd.to_numeric(input_data[col], errors="coerce")

    # Transform features using fitted preprocessor
    X_processed = preprocessor.transform(input_data)

    # Generate prediction
    prediction = model.predict(X_processed)
    return float(prediction[0])


if __name__ == "__main__":
    # Test sample input matching dataset schema
    sample_store = pd.DataFrame(
        [
            {
                "store_id": 101,
                "promo": 1,
                "is_holiday": 0,
                "daily_customers": 850,
                "day_of_week": "Wednesday",
                "category": "Pharmacy",
            }
        ]
    )

    try:
        predicted_sales = predict_sales(sample_store)
        print("\n" + "=" * 50)
        print("🧪 INFERENCE PIPELINE TEST SUCCESSFUL")
        print("=" * 50)
        print(f"📊 Single Store Predicted Sales: ${predicted_sales:,.2f}")
        print("=" * 50 + "\n")
    except Exception as e:
        print(f"\n❌ Inference Error: {e}\n")