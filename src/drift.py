import sys

import pandas as pd
from scipy.stats import ks_2samp

old = pd.read_csv("data/wine.csv").drop(columns="target")
new = pd.read_csv("data/new_batch.csv")

drifted = 0
for column in old.columns:
    # Small p-value = the two sets look different
    p = ks_2samp(old[column], new[column]).pvalue
    if p < 0.05:
        drifted += 1
        print("DRIFT:", column)

print(drifted, "of", len(old.columns), "features drifted")

if drifted / len(old.columns) > 0.3:
    print("DRIFT DETECTED")
    sys.exit(1)

print("NO SIGNIFICANT DRIFT")
