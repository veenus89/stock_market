import os
import pandas as pd

folder_path = r"C:\Users\sujal\OneDrive\Desktop\ALL DATA\PYTHON\ML Projects\ML_PROJECTS_ALL\processed_data"

dataframes = []

for filename in os.listdir(folder_path):
    if filename.endswith(".csv"):
        file_path = os.path.join(folder_path, filename)
        print("Merging:", filename)
        df = pd.read_csv(file_path)
        dataframes.append(df)

merged_df = pd.concat(dataframes, ignore_index=True)
merged_df.to_csv("merged_processed.csv", index=False)

print("✅ Merged CSV saved as merged_processed.csv")
