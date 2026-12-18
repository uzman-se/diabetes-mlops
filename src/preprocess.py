# Stage 1 - preprocessing
# checks the data and splits it into train and test files
import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

# read settings from params.yaml
with open("params.yaml") as f:
    params = yaml.safe_load(f)["preprocess"]

df = pd.read_csv("data/raw/diabetes.csv")
print("Loaded data:", df.shape)

# simple checks
if df.isnull().sum().sum() > 0:
    raise Exception("Data has missing values!")
if "Diabetes_binary" not in df.columns:
    raise Exception("Target column not found!")

# all columns are numbers, make them int
df = df.astype(int)

# stratify so both sets have the same % of diabetes cases
train_df, test_df = train_test_split(
    df,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=df["Diabetes_binary"],
)

os.makedirs("data/processed", exist_ok=True)
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("Train rows:", len(train_df))
print("Test rows:", len(test_df))
print("Diabetes % in train:", round(train_df["Diabetes_binary"].mean() * 100, 2))
print("Diabetes % in test:", round(test_df["Diabetes_binary"].mean() * 100, 2))
