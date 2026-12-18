# Stage 2 - training
# trains the model given in params.yaml and logs it to MLflow
# you can also pass a different model from the command line, e.g.
#   python src/train.py --model logreg --alpha 10
import os
import json
import pickle
import argparse
import yaml
import pandas as pd

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"  # stops an extra log message
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ---- read params ----
with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=params["model"])
parser.add_argument("--alpha", type=float)
parser.add_argument("--n_estimators", type=int)
parser.add_argument("--max_depth", type=int)
parser.add_argument("--learning_rate", type=float)
parser.add_argument("--max_iter", type=int)
args = parser.parse_args()

model_name = args.model
model_params = params[model_name]

# if a value was given on the command line, use it instead of params.yaml
for key in model_params:
    value = getattr(args, key, None)
    if value is not None:
        model_params[key] = value

seed = params["random_state"]

# ---- load data ----
train_df = pd.read_csv("data/processed/train.csv")
X_train = train_df.drop("Diabetes_binary", axis=1)
y_train = train_df["Diabetes_binary"]

# ---- make model ----
# class_weight="balanced" because only ~14% of people have diabetes
if model_name == "logreg":
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(alpha=model_params["alpha"], class_weight="balanced", max_iter=1000)),
    ])
elif model_name == "random_forest":
    model = RandomForestClassifier(
        n_estimators=model_params["n_estimators"],
        max_depth=model_params["max_depth"],
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
elif model_name == "hist_gb":
    model = HistGradientBoostingClassifier(
        learning_rate=model_params["learning_rate"],
        max_iter=model_params["max_iter"],
        max_depth=model_params["max_depth"],
        class_weight="balanced",
        random_state=seed,
    )
else:
    raise Exception("Unknown model: " + model_name)

# ---- train + log to mlflow ----
mlflow.set_experiment("diabetes-risk")

with mlflow.start_run(run_name=model_name) as run:
    print("Training", model_name, "with", model_params)
    model.fit(X_train, y_train)

    mlflow.log_param("model", model_name)
    mlflow.log_params(model_params)
    mlflow.log_param("train_rows", len(train_df))

    # mlflow asks us to trust these sklearn tree types before saving (we made the model so its safe)
    trusted = [
        "sklearn.tree._tree.Tree",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    ]
    mlflow.sklearn.log_model(model, name="model", skops_trusted_types=trusted)

    run_id = run.info.run_id

# ---- save model for the API and evaluate step ----
os.makedirs("models", exist_ok=True)
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

# save run id so evaluate.py can add metrics to the same run
with open("models/run_info.json", "w") as f:
    json.dump({"run_id": run_id, "model": model_name}, f, indent=2)

print("Model saved. MLflow run id:", run_id)
