import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine")

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/wine.csv")
X = df.drop(columns="target").values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=params["trees"], max_depth=params["depth"], random_state=42
    )

    # Practice score: 5 rounds inside the training data
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=5).mean()

    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print("CV accuracy:", cv_accuracy)
    print("Test accuracy:", accuracy)

    mlflow.log_param("trees", params["trees"])
    mlflow.log_param("depth", params["depth"])
    mlflow.log_metric("cv_accuracy", cv_accuracy)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="wine-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )