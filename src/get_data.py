# Download the CDC Diabetes Health Indicators dataset from UCI (id = 891)
import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

OUT_FILE = "data/raw/diabetes.csv"


def download_data():
    print("Downloading dataset from UCI...")
    dataset = fetch_ucirepo(id=891)

    # features and target come separately, so join them
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    print("Saved to", OUT_FILE)
    print("Shape:", df.shape)
    print("Target counts:")
    print(df["Diabetes_binary"].value_counts())


if __name__ == "__main__":
    download_data()
