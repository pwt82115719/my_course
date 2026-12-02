import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "..", "coursework2", "classification", "mushroom", "agaricus-lepiota.data")

def load_mushroom():
    df = pd.read_csv(DATA_PATH, header=None, dtype=str)
    df = df.replace("?", np.nan)
    df = df.dropna()
    for col in df.columns:
        df[col] = df[col].astype("category").cat.codes
    X = df.iloc[:,1:].astype(float).values
    y = df.iloc[:,0].astype(float).values.astype(int)
    return X, y

DATASETS = {"Mushroom": load_mushroom}

def load_all():
    loaded = {}
    errors = {}
    for name, loader in DATASETS.items():
        try:
            loaded[name] = loader()
        except Exception as e:
            errors[name] = str(e)
    return loaded, errors