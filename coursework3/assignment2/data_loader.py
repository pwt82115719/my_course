import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "agaricus-lepiota.data")
RANDOM_SEED = 42

def load_mushroom():
    df = pd.read_csv(DATA_PATH, header=None, dtype=str)
    df = df.replace("?", np.nan)
    df = df.dropna()
    for col in df.columns:
        df[col] = df[col].astype("category").cat.codes
    X = df.iloc[:,1:].astype(float).values
    y = df.iloc[:,0].astype(float).values.astype(int)
    return X, y

def load_dataset():
    X, y = load_mushroom()
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    return Xtr, Xval, ytr, yval


