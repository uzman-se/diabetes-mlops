# Data version 2: remove the duplicate rows from the raw data
import pandas as pd

FILE = "data/raw/diabetes.csv"

df = pd.read_csv(FILE)
rows_before = len(df)

df = df.drop_duplicates()
rows_after = len(df)

# overwrite the same file, DVC keeps the old version
df.to_csv(FILE, index=False)

print("Rows before:", rows_before)
print("Rows after:", rows_after)
print("Duplicates removed:", rows_before - rows_after)
print(df["Diabetes_binary"].value_counts())
