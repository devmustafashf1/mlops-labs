import json
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = mlflow.MlflowClient()

# 1. Find the run with the best practice score
best = mlflow.search_runs(
    experiment_names=["wine"],
    filter_string="metrics.cv_accuracy > 0",
    order_by=["metrics.cv_accuracy DESC", "start_time DESC"],
).iloc[0]

# 2. Crown its model version
version = client.search_model_versions(f"run_id='{best.run_id}'")[0].version
client.set_registered_model_alias("wine-model", "champion", version)

# 3. Copy the champion into the model/ folder
model = mlflow.sklearn.load_model("models:/wine-model@champion")
shutil.rmtree("model", ignore_errors=True)
mlflow.sklearn.save_model(
    model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"]
)

# 4. Write down which model this is
info = {"version": version, "cv_accuracy": best["metrics.cv_accuracy"]}
Path("model/metadata.json").write_text(json.dumps(info))
print("Champion: version", version)
