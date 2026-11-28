# 💼 Enterprise Salary Prediction Engine

An end-to-end, production-grade Machine Learning system designed to predict candidate compensation based on professional profile metrics. Built with modular Python scripts, gradient boosted regression, and an interactive Streamlit executive dashboard.

---

## 🎯 Problem Statement
Manual compensation estimation often leads to internal pay inequities, slow hiring pipelines, and inaccurate budget forecasting. This engine automates compensation benchmarking by serving deterministic predictions trained on structured employee features ($R^2 = 0.9953$).

---

## 🛠️ Tech Stack & Tools
* **Language:** Python 3.12
* **Exploratory Data Analysis & Modeling:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
* **Model Artifact Management:** Joblib
* **Application Framework:** Streamlit
* **Development Environment:** VS Code, Virtual Environments (`.venv`)

---

## 📁 Repository Structure
```text
enterprise-salary-predictor/
├── data/
│   ├── raw_salary_data.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── models/
│   └── best_model.pkl
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
