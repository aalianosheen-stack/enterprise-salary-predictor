from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="PharmaSales AI | Demand Forecasting Engine",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Path Resolution ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH = MODELS_DIR / "best_model.pkl"


# --- Resource Caching ---
@st.cache_resource
def load_artifacts():
    """Loads preprocessor and trained ML model into memory."""
    if not PREPROCESSOR_PATH.exists() or not MODEL_PATH.exists():
        st.error("❌ Model artifacts missing! Run src/train.py first.")
        st.stop()
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)
    return preprocessor, model


preprocessor, model = load_artifacts()

# --- Custom CSS Styling ---
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 25px;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .prediction-card {
        background-color: #EFF6FF;
        border-radius: 12px;
        padding: 25px;
        border: 1px solid #BFDBFE;
        text-align: center;
    }
    </style>
""",
    unsafe_allow_html=True
)

# --- Top Navigation / Hero Section ---
st.markdown('<p class="main-header">💊 PharmaSales AI Engine</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Enterprise Revenue Forecasting & Demand Planning Platform</p>',
    unsafe_allow_html=True,
)

st.divider()

# --- Main Layout Grid ---
col_inputs, col_outputs = st.columns([1.2, 1], gap="large")

with col_inputs:
    st.subheader("⚙️ Store Parameters & Conditions")

    with st.container():
        c1, c2 = st.columns(2)
        with c1:
            store_id = st.number_input("Store ID", min_value=1, max_value=999, value=101)
            daily_customers = st.slider("Expected Customer Footfall", min_value=50, max_value=3000, value=850, step=10)
            category = st.selectbox("Product Category", ["Pharmacy", "Beauty", "General", "Wellness"])

        with c2:
            day_of_week = st.selectbox(
                "Day of Week",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            )
            promo = st.radio("Active Promotional Campaign?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
            is_holiday = st.radio("Is Public Holiday?", [0, 1], format_func=lambda x: "No" if x == 1 else "Yes")

    predict_btn = st.button("🚀 Calculate Revenue Forecast", use_container_width=True, type="primary")

with col_outputs:
    st.subheader("📊 Forecast Summary")

    if predict_btn:
        with st.spinner("Processing features through inference pipeline..."):
            # Construct input DataFrame matching schema
            input_df = pd.DataFrame(
                [
                    {
                        "store_id": store_id,
                        "promo": promo,
                        "is_holiday": is_holiday,
                        "daily_customers": daily_customers,
                        "day_of_week": str(day_of_week),
                        "category": str(category),
                    }
                ]
            )

            # Feature Transformation & Prediction
            X_proc = preprocessor.transform(input_df)
            predicted_sales = float(model.predict(X_proc)[0])

        st.markdown(
            f"""
            <div class="prediction-card">
                <h4 style="color: #1E3A8A; margin-bottom: 5px;">Forecasted Daily Sales</h4>
                <h1 style="color: #2563EB; font-size: 2.8rem; margin: 0;">${predicted_sales:,.2f}</h1>
                <p style="color: #64748B; font-size: 0.85rem; margin-top: 10px;">Model Confidence: Gradient Boosting (R² = 0.9977)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 💡 Strategic Operational Recommendations")
        if promo == 1 and daily_customers > 1000:
            st.success("🔥 High-demand event detected: Ensure inventory stocking and additional checkout support.")
        elif promo == 0 and daily_customers < 500:
            st.warning("⚠️ Low revenue volume projected: Consider running local targeted promotions.")
        else:
            st.info("✅ Baseline operations expected: Maintain standard inventory turnover.")
    else:
        st.info("👈 Adjust parameters on the left and click **Calculate Revenue Forecast** to generate predictions.")

# --- Footer Section ---
st.divider()
st.caption("PharmaSales AI Platform • Built with Scikit-Learn & Streamlit • Enterprise Portfolio Project")