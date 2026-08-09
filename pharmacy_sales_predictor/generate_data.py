from pathlib import Path
import numpy as np
import pandas as pd

# Fix seed for reproducible domain data
np.random.seed(42)
n_samples = 1500

# Pharmacy features
store_id = np.random.randint(101, 110, size=n_samples)
category = np.random.choice(
    ["Prescription", "OTC_Medicine", "Surgical_Supplies", "Personal_Care"],
    size=n_samples,
    p=[0.4, 0.3, 0.15, 0.15],
)
day_of_week = np.random.choice(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    size=n_samples,
)
promo = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])
is_holiday = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
daily_customers = np.random.randint(40, 350, size=n_samples)

# Synthetic target logic for realistic pharmacy sales ($)
base_sales = daily_customers * 12.5
category_mult = {
    "Prescription": 1.5,
    "OTC_Medicine": 1.1,
    "Surgical_Supplies": 1.8,
    "Personal_Care": 0.9,
}
mult_values = np.array([category_mult[c] for c in category])

sales = (
    base_sales * mult_values
    + (promo * 250)
    - (is_holiday * 150)
    + np.random.normal(0, 50, size=n_samples)
)

df = pd.DataFrame(
    {
        "store_id": store_id,
        "category": category,
        "day_of_week": day_of_week,
        "promo": promo,
        "is_holiday": is_holiday,
        "daily_customers": daily_customers,
        "sales_usd": np.round(sales, 2),
    }
)

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
df.to_csv(data_dir / "raw_pharmacy_data.csv", index=False)
print("✅ Synthetic dataset created at data/raw_pharmacy_data.csv")