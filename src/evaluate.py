# Stage 3 - evaluation
# tests the model on the test set, saves metrics and confusion matrix
import os
import json
import pickle
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no popup window
import matplotlib.pyplot as plt

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay

# load model and the run info from train.py
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("models/run_info.json") as f:
    run_info = json.load(f)

test_df = pd.read_csv("data/processed/test.csv")
X_test = test_df.drop("Diabetes_binary", axis=1)
y_test = test_df["Diabetes_binary"]

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# recall is the most important one here, we dont want to miss diabetic people
metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
}

os.makedirs("reports", exist_ok=True)
with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# confusion matrix plot
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["No diabetes", "Diabetes"], cmap="Blues")
plt.title("Confusion Matrix - " + run_info["model"])
plt.savefig("reports/confusion_matrix.png", bbox_inches="tight")

# log metrics into the same mlflow run as training
mlflow.set_experiment("diabetes-risk")
with mlflow.start_run(run_id=run_info["run_id"]):
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("reports/confusion_matrix.png")

print("Results for", run_info["model"])
for name, value in metrics.items():
    print(f"  {name}: {value}")
