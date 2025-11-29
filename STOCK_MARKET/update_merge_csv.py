import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load merged data
df = pd.read_csv(r"C:\Users\sujal\OneDrive\Desktop\ALL DATA\PYTHON\ML Projects\ML_PROJECTS_ALL\cleaned_data.csv")

# If no date column exists, create a dummy order column
df["Order"] = df.groupby("Stock").cumcount()

# Sort by Stock + Order
df = df.sort_values(["Stock", "Order"]).reset_index(drop=True)

# -----------------------------
# 1. Target A: Next day close
# -----------------------------
df["Target_Close"] = df.groupby("Stock")["Close"].shift(-1)

# -----------------------------
# 2. Target B: Direction (up/down)
# -----------------------------
df["Target_Dir"] = (df["Target_Close"] > df["Close"]).astype(int)

# -----------------------------
# 3. Target C: BUY / HOLD / SELL
# -----------------------------
df["Next_Return"] = (df["Target_Close"] - df["Close"]) / df["Close"] * 100

conditions = [
    df["Next_Return"] > 1,
    df["Next_Return"] < -1
]
choices = ["BUY", "SELL"]

df["Target_BHS"] = np.select(conditions, choices, default="HOLD")

# -----------------------------
# 4. Target D: Next X days return
# -----------------------------
X = 5
df["Close_X"] = df.groupby("Stock")["Close"].shift(-X)
df["Target_Return_X"] = (df["Close_X"] - df["Close"]) / df["Close"] * 100

# Drop rows where future values are missing
df.dropna(subset=["Target_Close","Target_Return_X"], inplace=True)

# -----------------------------
# Outlier Clipping (avoid infinite values)
# -----------------------------
numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns

for col in numeric_cols:
    df[col] = df[col].clip(
        lower=df[col].quantile(0.01),
        upper=df[col].quantile(0.99)
    )

# -----------------------------
# Scaling (ignore target columns)
# -----------------------------
target_cols = ["Target_Close","Target_Dir","Target_BHS","Target_Return_X","Next_Return"]
feature_cols = [c for c in df.columns 
                if c not in target_cols + ["Stock", "Order", "Close_X"]]

scaler = StandardScaler()
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Save processed dataset
df.to_csv("final_training_dataset.csv", index=False)

print("✅ Dataset cleaned, targets created, and scaling applied successfully!")
