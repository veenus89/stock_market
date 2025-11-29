import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------
df = pd.read_csv(r"C:\Users\sujal\OneDrive\Desktop\ALL DATA\PYTHON\ML Projects\ML_PROJECTS_ALL\cleaned_data.csv")

# Ensure Date column exists
if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date")

# ---------------------------------------------------
# 2. FIX EXTREME FLOATS SAFELY
# ---------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].clip(lower=-1e6, upper=1e6)

# ---------------------------------------------------
# 3. CLEANING
# ---------------------------------------------------
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(how="all", inplace=True)

# ---------------------------------------------------
# 4. TECHNICAL INDICATORS (Safe windows)
# ---------------------------------------------------
# SMA
df["SMA_10"] = df["Close"].rolling(10).mean()
df["SMA_20"] = df["Close"].rolling(20).mean()

# EMA
df["EMA_10"] = df["Close"].ewm(10).mean()
df["EMA_20"] = df["Close"].ewm(20).mean()

# RSI
delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
df["RSI_14"] = 100 - (100 / (1 + (avg_gain / avg_loss)))

# MACD
df["EMA_12"] = df["Close"].ewm(12).mean()
df["EMA_26"] = df["Close"].ewm(26).mean()
df["MACD"] = df["EMA_12"] - df["EMA_26"]
df["Signal"] = df["MACD"].ewm(9).mean()

# ROC
df["ROC"] = df["Close"].pct_change(5)

# Daily return
df["Return_1d"] = df["Close"].pct_change()

# Lag features
df["Close_lag1"] = df["Close"].shift(1)
df["Close_lag3"] = df["Close"].shift(3)
df["Close_lag7"] = df["Close"].shift(7)

# ---------------------------------------------------
# 5. TARGET VARIABLES
# ---------------------------------------------------
df["Target_Close_Next"] = df["Close"].shift(-1)
df["Target_Direction"] = (df["Target_Close_Next"] > df["Close"]).astype(int)

df["Future_Return"] = df["Close"].pct_change(3).shift(-3)
df["Signal_BHS"] = np.where(df["Future_Return"] > 0.02, 2,
                     np.where(df["Future_Return"] < -0.02, 0, 1))

df["Target_Return_3d"] = df["Future_Return"]

# ---------------------------------------------------
# 6. DROP ONLY NECESSARY NANS
# ---------------------------------------------------
essential = [
    "Target_Close_Next",
    "Target_Direction",
    "Signal_BHS",
    "Target_Return_3d"
]

df = df.dropna(subset=essential)    # smart NaN drop

# ---------------------------------------------------
# 7. SCALE FEATURES (except targets)
# ---------------------------------------------------
target_cols = essential
feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in target_cols]

scaler = StandardScaler()

df_scaled = df.copy()
df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])

# ---------------------------------------------------
# 8. SAVE FINAL CLEAN FILE
# ---------------------------------------------------
df_scaled.to_csv("processed_for_training.csv", index=False)

print("Preprocessing Complete. Saved as processed_for_training.csv")
