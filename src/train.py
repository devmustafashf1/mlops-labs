import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Where MLflow keeps its records
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine")

# 1. Load data
X, y = load_wine(return_X_y=True)

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():
    # 3. Train
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Test
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print("Accuracy:", accuracy)

    # 5. Record setting, score and model
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="wine-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )