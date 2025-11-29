
    plot_stock(stock_df)

# -------------------------------
# Plotting Function
# -------------------------------
def plot_stock(stock_df):
    last_60 = stock_df.tail(60)
    if "Close" not in last_60.columns:
        messagebox.showerror("Error", "Column 'Close' not found for plotting.")
        return
    
    for widget in plot_frame.winfo_children():