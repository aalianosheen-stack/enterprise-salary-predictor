"""
app.py
------
Streamlit Web Application for Project 1: Enterprise Salary Prediction Engine.
Built adhering to senior UI/UX engineering standards.
"""

import streamlit as st
import time
from src.predict import SalaryPredictor

# Page Configuration
st.set_page_config(
    page_title="Enterprise Salary Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 25px;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


# Initialize Predictor
@st.cache_resource
def load_engine():
    return SalaryPredictor()

try:
    predictor = load_engine()
except Exception as e:
    st.error(f"Error loading model artifact: {e}")
    st.stop()


# 1. Hero Section
st.markdown('<div class="main-header">💼 Enterprise Salary Prediction Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered compensation benchmarking using gradient boosted regression</div>', unsafe_allow_html=True)
st.divider()

# 2. Main Layout (Two Columns)
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📋 Candidate Profile Inputs")
    
    age = st.slider("Age", min_value=18, max_value=65, value=30, step=1)
    
    edu_level = st.selectbox(
        "Education Level",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "High School (Level 1)",
            2: "Bachelor's Degree (Level 2)",
            3: "Master's Degree (Level 3)",
            4: "Ph.D. / Doctorate (Level 4)"
        }[x]
    )
    
    experience = st.slider("Years of Experience", min_value=0, max_value=40, value=5, step=1)
    
    predict_btn = st.button("🚀 Calculate Estimated Salary", type="primary", use_container_width=True)

with col2:
    st.subheader("📊 Compensation Output & Analytics")
    
    if predict_btn:
        with st.spinner("Analyzing profile against market model..."):
            time.sleep(0.4)  # UI response buffering
            
            input_dict = {
                "age": age,
                "edu_level": edu_level,
                "experience": experience
            }
            
            predicted_salary = predictor.predict(input_dict)
            
            # Prediction Card
            st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 1rem; color: #64748B; margin: 0;">Estimated Annual Salary</p>
                    <h1 style="font-size: 2.8rem; color: #0D9488; margin: 10px 0;">${predicted_salary:,.2f}</h1>
                    <span style="background-color: #E6FFFA; color: #0D9488; padding: 4px 12px; border-radius: 12px; font-weight: 600; font-size: 0.85rem;">
                        High Confidence (R² = 0.995)
                    </span>
                </div>
            """, unsafe_allow_html=True)
            
            st.write("")
            
            # Recommendation & Insights
            st.markdown("### 💡 Career Insights")
            if experience < 3:
                st.info("Early-career profile: Experience gains yield the highest relative salary acceleration at this stage.")
            elif experience < 10:
                st.success("Mid-career profile: Balanced contribution from education background and specialized experience.")
            else:
                st.success("Senior-career profile: Non-linear compensation scaling active due to accumulated domain expertise.")

    else:
        st.info("Adjust candidate inputs on the left and click **Calculate Estimated Salary** to run inference.")

st.divider()

# 3. About Section
with st.expander("ℹ️ About This Engine"):
    st.markdown("""
    **Model Architecture:** Gradient Boosting Regressor  
    **Evaluation Metrics:** $R^2 = 0.9953$ | $\text{MAE} = \$5,885.17$ | $\text{RMSE} = \$7,384.47$  
    **Pipeline Integrity:** Feature engineered quadratic interaction terms (`experience²`) served via modular Python backend scripts (`src/predict.py`).
    """)