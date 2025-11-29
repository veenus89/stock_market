import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

# -------------------------------
# LOAD MODEL AND ENCODER
# -------------------------------
model = joblib.load("stock_model.pkl")
try:
    le = joblib.load("stock_encoder.pkl")
except:
    le = None

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv(r"C:\Users\sujal\OneDrive\Desktop\ALL DATA\PYTHON\ML Projects\ML_PROJECTS_ALL\processed_for_training.csv")

# -------------------------------
# ENCODE STOCK COLUMN SAME AS TRAINING
# -------------------------------
if le and "Stock" in df.columns:
    df["Stock"] = le.transform(df["Stock"])

# -------------------------------
# USER INPUT
# -------------------------------
stock_name = input("Enter Stock Name: ").strip()

if le:
    if stock_name in le.classes_:
        stock_encoded = le.transform([stock_name])[0]
        df = df[df["Stock"] == stock_encoded]
    else:
        print(f"Stock '{stock_name}' not found in the dataset.")
        exit()
else:
    if "Stock" in df.columns:
        df = df[df["Stock"] == stock_name]

if df.empty:
    print("No data found for this stock.")
    exit()

# -------------------------------
# FEATURES
# -------------------------------
TARGET_COL = "Target_Direction"
remove_cols = [
    TARGET_COL,
    "Target_Close_Next",
    "Future_Return",
    "Signal_BHS",
    "Target_Return_3d"
]
X = df.drop(columns=[col for col in remove_cols if col in df.columns])
y = df[TARGET_COL]

# -------------------------------
# HISTORICAL PREDICTIONS
# -------------------------------
preds = model.predict(X)
results = pd.DataFrame({
    "Actual": y.values,
    "Predicted": preds
})
results["Signal"] = results["Predicted"].map({1: "BUY", 0: "SELL"})

# Accuracy
acc = accuracy_score(y, preds)
print(f"\nModel Accuracy on {stock_name}: {acc:.4f}")

# BUY/SELL percentages
total = len(results)
buy_count = (results["Signal"] == "BUY").sum()
sell_count = (results["Signal"] == "SELL").sum()

print(f"BUY predictions: {buy_count} ({buy_count/total*100:.1f}%)")
print(f"SELL predictions: {sell_count} ({sell_count/total*100:.1f}%)")

# -------------------------------
# NEXT DAY PREDICTION
# -------------------------------
latest_features = X.tail(1)
next_pred = model.predict(latest_features)[0]
next_signal = "BUY" if next_pred == 1 else "SELL"
next_prob = model.predict_proba(latest_features)[0][1]  # probability of BUY

print(f"\nNext Day Prediction for {stock_name}: {next_signal} (Confidence: {next_prob:.2f})")
