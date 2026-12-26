import json
import os
from pathlib import Path

import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

# Load the champion once, when the API starts
model = mlflow.sklearn.load_model("model")
info = json.loads(Path("model/metadata.json").read_text())


# The request must have exactly 13 numbers
class Wine(BaseModel):
    features: list[float] = Field(min_length=13, max_length=13)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {**info, "git_sha": os.getenv("GIT_SHA", "local")}


@app.post("/predict")
def predict(wine: Wine):
    prediction = model.predict([wine.features])[0]
    return {"prediction": int(prediction)}
