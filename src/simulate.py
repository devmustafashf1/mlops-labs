import sys

import pandas as pd

# 0 = normal new data, 1 = changed data
shift = float(sys.argv[1])

df = pd.read_csv("data/wine.csv")
new = df.drop(columns="target").sample(100, replace=True, random_state=1)

# Move the first 6 measurements
for column in new.columns[:6]:
    new[column] += shift * df[column].std()

new.to_csv("data/new_batch.csv", index=False)
print("New batch created, shift =", shift)
