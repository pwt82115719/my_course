import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "agaricus-lepiota.data")

def load_mushroom():
    # 读成pandas表格
    df = pd.read_csv(DATA_PATH, header=None, dtype=str)
    # 把"?"替换为np.nan
    df = df.replace("?", np.nan)
    # 删掉含nan的行
    df = df.dropna()
    # 类别编码 字符类改写为一个数字
    for col in df.columns:
        df[col] = df[col].astype("category").cat.codes
    # 取出特征和标签 转为numpy数组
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