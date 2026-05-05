import numpy as np
import pandas as pd

def load_toniot(path):
    df = pd.read_csv(path)
    X = df.drop("label", axis=1).values
    y = df["label"].values
    return X, y

def dirichlet_partition(X, y, num_clients=5, alpha=0.5):
    np.random.seed(42)
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    partitions = []
    split = np.array_split(idx, num_clients)
    for s in split:
        partitions.append((X[s], y[s]))
    return partitions
