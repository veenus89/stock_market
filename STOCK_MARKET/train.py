import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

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
    joblib.dump(le, "stock_encoder.pkl")  # Save encoder for later use

# -------------------------------
# TARGET COLUMN
# -------------------------------
TARGET_COL = "Target_Direction"
y = df[TARGET_COL]

# -------------------------------
# FEATURES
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
# MODEL TRAINING
# -------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)
print("\nTraining the model...")
model.fit(X_train, y_train)

# -------------------------------
# SAVE MODEL
# -------------------------------
joblib.dump(model, "stock_model.pkl")
print("Model saved as 'stock_model.pkl'")
