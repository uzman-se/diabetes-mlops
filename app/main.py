# FastAPI app for diabetes risk prediction
# run locally:  uvicorn app.main:app --reload
# then open http://127.0.0.1:8000/docs
import os
import csv
import pickle
from datetime import datetime

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
LOG_FILE = os.getenv("LOG_FILE", "logs/predictions.csv")

# same column order as the training data
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# load the model once when the app starts
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
print("Model loaded from", MODEL_PATH)

app = FastAPI(title="Diabetes Risk Prediction API", version="1.0")


# input data - ranges come from the CDC dataset description
class Patient(BaseModel):
    HighBP: int = Field(1, ge=0, le=1, description="High blood pressure (0 = no, 1 = yes)")
    HighChol: int = Field(1, ge=0, le=1, description="High cholesterol")
    CholCheck: int = Field(1, ge=0, le=1, description="Cholesterol check in last 5 years")
    BMI: int = Field(32, ge=12, le=98, description="Body mass index")
    Smoker: int = Field(0, ge=0, le=1, description="Smoked at least 100 cigarettes in life")
    Stroke: int = Field(0, ge=0, le=1)
    HeartDiseaseorAttack: int = Field(0, ge=0, le=1)
    PhysActivity: int = Field(0, ge=0, le=1, description="Exercise in last 30 days")
    Fruits: int = Field(1, ge=0, le=1, description="Eats fruit daily")
    Veggies: int = Field(1, ge=0, le=1, description="Eats vegetables daily")
    HvyAlcoholConsump: int = Field(0, ge=0, le=1)
    AnyHealthcare: int = Field(1, ge=0, le=1)
    NoDocbcCost: int = Field(0, ge=0, le=1, description="Could not see doctor because of cost")
    GenHlth: int = Field(4, ge=1, le=5, description="General health: 1 = excellent ... 5 = poor")
    MentHlth: int = Field(0, ge=0, le=30, description="Bad mental health days (last 30)")
    PhysHlth: int = Field(10, ge=0, le=30, description="Bad physical health days (last 30)")
    DiffWalk: int = Field(1, ge=0, le=1, description="Difficulty walking")
    Sex: int = Field(1, ge=0, le=1, description="0 = female, 1 = male")
    Age: int = Field(10, ge=1, le=13, description="Age group: 1 = 18-24 ... 13 = 80+")
    Education: int = Field(4, ge=1, le=6)
    Income: int = Field(3, ge=1, le=8)


def log_prediction(data, prediction, probability):
    # save every prediction to a csv file, used later for monitoring
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp"] + FEATURES + ["prediction", "probability"])
        row = [datetime.now().isoformat(timespec="seconds")]
        row += [data[col] for col in FEATURES]
        row += [prediction, probability]
        writer.writerow(row)


@app.get("/")
def home():
    return {"message": "Diabetes Risk Prediction API. Go to /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict")
def predict(patient: Patient):
    data = patient.model_dump()
    df = pd.DataFrame([data])[FEATURES]

    prediction = int(model.predict(df)[0])
    probability = round(float(model.predict_proba(df)[0][1]), 4)

    log_prediction(data, prediction, probability)

    if prediction == 1:
        label = "High risk of diabetes"
    else:
        label = "Low risk of diabetes"

    return {"prediction": prediction, "label": label, "probability": probability}
