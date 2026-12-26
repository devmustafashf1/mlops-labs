import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load the newest saved version
model = mlflow.sklearn.load_model("models:/wine-model@champion")

X, y = load_wine(return_X_y=True)
print("Predicted type:", model.predict(X[0:1])[0])
print("Real type:", y[0])