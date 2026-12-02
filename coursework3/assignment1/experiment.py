import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

RANDOM_SEED = 42
N_SPLITS = 5
HIDDEN_DIM = 64
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.05

# 构建两层神经网络的类
class TwoLayerNet(nn.Module):
    # ind:输入特征的维度 outd:输出几个类别 hidd:隐藏层有几个神经元
    def __init__(self, ind, hidd, outd):
        # 执行父类 nn.Module构造函数
        super().__init__()
        # 建一个net完成一整套流程
        # 输入 第一层Linear 变为hidd维 第一个激活函数 干掉负数 第二层Linear 变为outd维 输出
        self.net = nn.Sequential(nn.Linear(ind, hidd), nn.ReLU(), nn.Linear(hidd, outd))
    # x:(batch_size, ind)
    def forword(self, x):
        # 返回上面那一套net运算后的结果
        return self.net(x)

# 交叉验证每一折的训练函数
# Xtr: 训练集的特征(多行x多列的数组) ytr:标签
def train_one_fold(Xtr, ytr, ind, outd, zero_init=False):
    # 建一个两层网络的实例
    model = TwoLayerNet(ind, HIDDEN_DIM, outd)
    # 开关打开后
    if zero_init:
        # 返回模型里所有可学习参数 初始化为0
        for p in model.parameters():
            nn.init.zeros_(p)
    # 调随机梯度下降函数
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    # 算交叉熵损失
    loss_fn = nn.CrossEntropyLoss()
    # 转张量
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    # 打包特征和标签 分成多个批次 每一轮开始时打乱顺序
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=True)
    # 训练模式
    model.train()
    # 一轮轮训练
    for epoch in range(EPOCHS):
        # 这一轮的平均损失
        total_loss = 0.0
        # 每一批(batch)的特征和标签
        for xb, yb in loader:
            # model.forward 跑一遍nn.Sequential
            # logits: 未归一化的原始分数
            logits = model(xb)
            # 算这一batch的损失
            loss = loss_fn(logits, yb)
            # 清空上一步的梯度
            opt.zero_grad()
            # 反向传播
            loss.backward()
            # 用梯度更新参数
            opt.step()
            # 算这一轮的总损失
            total_loss += loss.item() * xb.size(0)
        # 没十轮打印一次
        if(epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch{epoch + 1:3d}/{EPOCHS} loss={total_loss/len(Xt):.4f}")
    return model

# 预测函数
def predict(model, X):
    # 评估模式
    model.eval()
    # 关掉梯度计算
    with torch.no_grad():
        # 跑一遍nn.Sequential
        logits = model(torch.tensor(X, dtype=torch.float32))
        # 取每一行里分数最大的 作为预测结果
        return logits.argmax(dim=1).numpy()

