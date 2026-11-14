"""Generates synthetic demo datasets (NOT real patient/housing data)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# --- Diabetes-style classification dataset ---------------------------------
n = 768
age = rng.integers(21, 80, n)
gender = rng.choice(["Male", "Female"], n)
bmi = np.clip(rng.normal(31, 6.5, n), 16, 60).round(1)
bp = np.clip(rng.normal(72, 12, n), 40, 120).round(0)
glucose = np.clip(rng.normal(120, 30, n), 50, 250).round(0)
logit = -9 + 0.045 * glucose + 0.05 * bmi + 0.02 * age
prob = 1 / (1 + np.exp(-logit))
diabetes = np.where(rng.random(n) < prob, "Yes", "No")
df = pd.DataFrame({"Age": age, "Gender": gender, "BMI": bmi, "BloodPressure": bp,
                   "Glucose": glucose, "DiabetesStatus": diabetes})
for col, frac in [("BMI", 0.03), ("BloodPressure", 0.05)]:
    df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan
df.to_csv("datasets/sample_dataset.csv", index=False)

# --- House-price regression dataset ----------------------------------------
m = 1200
area = rng.integers(600, 4000, m)
rooms = rng.integers(1, 7, m)
age_h = rng.integers(0, 50, m)
dist = rng.uniform(1, 30, m).round(1)
price = (30000 + 95 * area + 8000 * rooms - 700 * age_h - 2500 * dist
         + 0.02 * (area - 2000) ** 2 / 10 + rng.normal(0, 15000, m)).round(0)
pd.DataFrame({"Area": area, "Rooms": rooms, "HouseAge": age_h,
              "DistanceToCity": dist, "Price": price}).to_csv("datasets/sample_regression.csv", index=False)
print("Datasets written to datasets/")
