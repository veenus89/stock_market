import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt


# -------------------------------
# Load Model and Encoder
# -------------------------------
try:
    model = joblib.load(r"C:\\Users\arpit\Downloads\ML_PROJECTS_ALL-20251118T051659Z-1-001\ML_PROJECTS_ALL\STOCK_MARKET\stock_model.pkl")
except Exception as e:
    print("LOAD ERROR:", e)
    messagebox.showerror("Error", f"Failed to load model: {e}")
    exit()


try:
    
    le = joblib.load(r"C:\\Users\arpit\Downloads\ML_PROJECTS_ALL-20251118T051659Z-1-001\ML_PROJECTS_ALL\STOCK_MARKET\stock_encoder.pkl")
except:
    le = None


# -------------------------------
# Load Data
# -------------------------------
df = pd.read_csv(
    r"C:\Users\arpit\Downloads\ML_PROJECTS_ALL-20251118T051659Z-1-001\ML_PROJECTS_ALL\processed_for_training.csv"
)

if le and "Stock" in df.columns:
    df["Stock"] = le.transform(df["Stock"])

TARGET_COL = "Target_Direction"
remove_cols = [
    TARGET_COL,
    "Target_Close_Next",
    "Future_Return",
    "Signal_BHS",
    "Target_Return_3d"
]


# -------------------------------
# Prediction Function
# -------------------------------
def predict_stock():
    stock_name = stock_entry.get().strip()

    if le:
        if stock_name in le.classes_:
            stock_encoded = le.transform([stock_name])[0]
            stock_df = df[df["Stock"] == stock_encoded]
        else:
            messagebox.showerror("Error", f"Stock '{stock_name}' not found.")
            return
    else:
        stock_df = df[df["Stock"] == stock_name]

    if stock_df.empty:
        messagebox.showerror("Error", f"No data found for stock '{stock_name}'.")
        return

    X = stock_df.drop(columns=[col for col in remove_cols if col in stock_df.columns])
    y = stock_df[TARGET_COL]

    preds = model.predict(X)

    results = pd.DataFrame({
        "Actual": y.values,
        "Predicted": preds
    })
    results["Signal"] = results["Predicted"].map({1: "BUY", 0: "SELL"})

    acc = accuracy_score(y, preds)

    buy_count = (results["Signal"] == "BUY").sum()
    sell_count = (results["Signal"] == "SELL").sum()
    total = len(results)

    latest_features = X.tail(1)
    next_pred = model.predict(latest_features)[0]
    next_signal = "BUY" if next_pred == 1 else "SELL"

    try:
        next_prob = model.predict_proba(latest_features)[0][1]
    except:
        next_prob = 0.50

    result_text.set(
        f"Model Accuracy: {acc:.4f}\n\n"
        f"Last 60 Days Predictions:\n"
        f"BUY: {buy_count} ({buy_count/total*100:.1f}%)\n"
        f"SELL: {sell_count} ({sell_count/total*100:.1f}%)\n\n"
        f"Next Day Prediction: {next_signal} (Confidence: {next_prob:.2f})"
    )

    plot_stock(stock_df)


# -------------------------------
# Plot Function
# -------------------------------
def plot_stock(stock_df):
    last_60 = stock_df.tail(60)

    if "Close" not in last_60.columns:
        messagebox.showerror("Error", "Column 'Close' not found in dataset.")
        return

    for widget in plot_frame.winfo_children():
        widget.destroy()

    fig, ax = plt.subplots(figsize=(5, 3), dpi=100)
    ax.plot(last_60["Close"].values, marker="o")
    ax.set_title("Last 60 Days Close Price")
    ax.set_xlabel("Days")
    ax.set_ylabel("Close Price")
    ax.grid(True)

    canvas = FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


# =====================================================================
#                      LOGIN PAGE → MAIN APP
# =====================================================================

root = tk.Tk()
root.title("Stock Prediction Dashboard")
root.state("zoomed")       # FULL SCREEN


# --------------------- LOGIN PAGE ---------------------
def load_login_page():
    global login_frame
    login_frame = tk.Frame(root, bg="#e8e8e8")
    login_frame.pack(fill="both", expand=True)

    tk.Label(login_frame, text="Login",
             font=("Arial", 32, "bold"), bg="#e8e8e8").pack(pady=40)

    tk.Label(login_frame, text="Username:",
             font=("Arial", 20), bg="#e8e8e8").pack()
    username_entry = tk.Entry(login_frame, font=("Arial", 20))
    username_entry.pack(pady=10)

    tk.Label(login_frame, text="Password:",
             font=("Arial", 20), bg="#e8e8e8").pack()
    password_entry = tk.Entry(login_frame, font=("Arial", 20), show="*")
    password_entry.pack(pady=10)

    def validate_login():
        user = username_entry.get()
        pwd = password_entry.get()

        if user == "admin" and pwd == "123":
            login_frame.destroy()
            load_main_app()
        else:
            messagebox.showerror("Login Failed", "Invalid username or password")

    tk.Button(login_frame, text="Login", font=("Arial", 20, "bold"),
              command=validate_login, bg="blue", fg="white",
              padx=40, pady=5).pack(pady=30)


# ---------------------- MAIN APP ----------------------
def load_main_app():
    global main_container, stock_entry, result_text, plot_frame

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    main_container = tk.Frame(root)
    main_container.grid(row=0, column=0, sticky="nsew")

    main_container.columnconfigure(0, weight=1)
    main_container.columnconfigure(1, weight=4)
    main_container.rowconfigure(0, weight=1)

    # LEFT PANEL
    left_frame = tk.Frame(main_container, bg="#f0f0f0", bd=2, relief=tk.RIDGE)
    left_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

    tk.Label(left_frame, text="Stock Prediction App",
             font=("Arial", 26, "bold"), bg="#f0f0f0", fg="navy").pack(pady=20)

    input_row = tk.Frame(left_frame, bg="#f0f0f0")
    input_row.pack(fill="x", pady=10, padx=20)

    tk.Label(input_row, text="Enter Stock Name:",
             font=("Arial", 18), bg="#f0f0f0").pack(side="left")

    stock_entry = tk.Entry(input_row, font=("Arial", 18), width=35)
    stock_entry.pack(side="left", padx=30)

    tk.Button(left_frame, text="Predict", font=("Arial", 20, "bold"),
              bg="green", fg="white", command=predict_stock,
              padx=120, pady=5).pack(pady=10)

    tk.Label(left_frame, text="Prediction Result",
             font=("Arial", 20, "bold"), bg="#f0f0f0", fg="darkred").pack(pady=10)

    result_text = tk.StringVar()
    tk.Label(left_frame, textvariable=result_text, font=("Arial", 16),
             bg="white", relief=tk.SUNKEN, anchor="nw",
             justify="left").pack(fill="both", expand=True, padx=20, pady=10)

    # RIGHT PANEL
    right_frame = tk.Frame(main_container, bd=2, relief=tk.RIDGE)
    right_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

    tk.Label(right_frame, text="Stock Graph",
             font=("Arial", 20, "bold"), fg="darkgreen").pack(pady=10)

    plot_frame = tk.Frame(right_frame, bg="white")
    plot_frame.pack(fill="both", expand=True, padx=10, pady=10)


# Start Login Page
load_login_page()

root.mainloop()
