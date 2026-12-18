# Tests for the pipeline outputs (run after dvc repro)
import json
import pandas as pd

FEATURES_COUNT = 21


def test_train_test_files():
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")

    # 21 features + 1 target
    assert train.shape[1] == FEATURES_COUNT + 1
    assert test.shape[1] == FEATURES_COUNT + 1

    # no missing values
    assert train.isnull().sum().sum() == 0
    assert test.isnull().sum().sum() == 0

    # target only has 0 and 1
    assert set(train["Diabetes_binary"].unique()) == {0, 1}


def test_split_size():
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    test_ratio = len(test) / (len(train) + len(test))
    assert abs(test_ratio - 0.2) < 0.01


def test_model_is_good_enough():
    # simple quality gate - fail the build if the model gets worse
    with open("reports/metrics.json") as f:
        metrics = json.load(f)
    assert metrics["roc_auc"] >= 0.75
    assert metrics["recall"] >= 0.70
