import pandas as pd

df = pd.read_csv("data/wine.csv")

def test_has_rows():
    assert len(df) == 178

def test_no_missing_values():
    assert df.isnull().sum().sum() == 0

def test_wine_types():
    assert set(df["target"]) == {0, 1, 2}
