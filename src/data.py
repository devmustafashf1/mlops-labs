from pathlib import Path
from sklearn.datasets import load_wine

# 1. Get data
df = load_wine(as_frame=True).frame

# 2. Check data
assert len(df) > 0, "Data is empty"
assert df.isnull().sum().sum() == 0, "Data has missing values"
assert set(df["target"]) <= {0, 1, 2}, "Unknown wine type"

# 3. Save data
Path("data").mkdir(exist_ok=True)
df.to_csv("data/wine.csv", index=False)
print("Data OK:", len(df), "rows")
