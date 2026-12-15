import pandas as pd

MANIFEST = "ML/dataset/processed/clean_manifest.csv"

df = pd.read_csv(MANIFEST)

print("\nSOURCE DISTRIBUTION")
print("===================")

print(df["source"].value_counts())

print("\nCLASS-WISE SOURCE DISTRIBUTION")
print("==============================")

table = pd.crosstab(df["label"], df["source"])

print(table.to_string())

print("\nSOURCE PERCENTAGE PER CLASS")
print("===========================")

percentages = pd.crosstab(df["label"], df["source"], normalize="index") * 100

print(percentages.round(2).to_string())

print("\nInspection completed.")
