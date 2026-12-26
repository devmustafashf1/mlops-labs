import sys

import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

with open("params.yaml") as f:
    minimum = yaml.safe_load(f)["min_accuracy"]

# A number typed after the command replaces the minimum
if len(sys.argv) > 1:
    minimum = float(sys.argv[1])

df = pd.read_csv("data/wine.csv")
X = df.drop(columns="target").values
y = df["target"].values

# Same split as train.py
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = mlflow.sklearn.load_model("model")
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Champion accuracy:", accuracy)

if accuracy < minimum:
    print("QUALITY GATE FAILED")
    sys.exit(1)    # this stops the pipeline

print("QUALITY GATE PASSED")
