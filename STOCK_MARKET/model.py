import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv(r"C:\Users\sujal\OneDrive\Desktop\ALL DATA\PYTHON\ML Projects\ML_PROJECTS_ALL\processed_for_training.csv")
print("Columns found:", df.columns.tolist())

# -------------------------------
# ENCODE 'Stock' COLUMN (if present)
# -------------------------------
if "Stock" in df.columns:
    print("Encoding 'Stock' column...")
    le = LabelEncoder()
    df["Stock"] = le.fit_transform(df["Stock"])

# -------------------------------
# TARGET COLUMN
# -------------------------------
TARGET_COL = "Target_Direction"
y = df[TARGET_COL]

# -------------------------------
# FEATURES: remove target + unusable columns
# -------------------------------
remove_cols = [
    TARGET_COL,
    "Target_Close_Next",
    "Future_Return",
    "Signal_BHS",
    "Target_Return_3d"
]
X = df.drop(columns=[col for col in remove_cols if col in df.columns])

# -------------------------------
# TRAIN TEST SPLIT (Time Series)
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# -------------------------------
# MODEL
# -------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

print("\nTraining the model...")
model.fit(X_train, y_train)

# -------------------------------
# EVALUATION
# -------------------------------
print("\nEvaluating on test set...")
preds = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))
print("\nClassification Report:\n", classification_report(y_test, preds))

# -------------------------------
# LAST 20 HISTORICAL PREDICTIONS
# -------------------------------
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": preds
})
results["Signal"] = results["Predicted"].map({1: "BUY", 0: "SELL"})

print("\nLast 20 Historical Predictions:")
print(results.tail(20))

# -------------------------------
# NEXT DAY PREDICTION
# -------------------------------
latest_features = X.tail(1)  # most recent data row
next_pred = model.predict(latest_features)[0]
next_signal = "BUY" if next_pred == 1 else "SELL"
next_prob = model.predict_proba(latest_features)[0][1]  # probability of BUY

print(f"\nNext Day Prediction: {next_signal} (Confidence: {next_prob:.2f})")
