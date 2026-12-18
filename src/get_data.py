"""Download the CDC Diabetes Health Indicators dataset (UCI id 891)."""
import argparse
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main(out_path: str) -> None:
    ds = fetch_ucirepo(id=891)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Saved {len(df):,} rows x {df.shape[1]} columns -> {out}")
    print(df["Diabetes_binary"].value_counts().rename("count").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw/diabetes.csv")
    main(parser.parse_args().out)
