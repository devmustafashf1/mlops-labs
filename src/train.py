import mlflow
import mlflow.sklearn
import pandas as pd                      # CHANGED: reads CSV
import yaml                              # CHANGED: reads settings
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine")

# CHANGED: settings come from params.yaml
with open("params.yaml") as f:
    params = yaml.safe_load(f)
trees = params["trees"]
depth = params["depth"]

# CHANGED: data comes from the CSV
df = pd.read_csv("data/wine.csv")
X = df.drop(columns="target").values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=trees, max_depth=depth, random_state=42
    )
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    print("Accuracy:", accuracy)

    mlflow.log_param("trees", trees)     # CHANGED
    mlflow.log_param("depth", depth)     # CHANGED
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="wine-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )