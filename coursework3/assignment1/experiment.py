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
        self.net = nn.Sequential(nn.Linear(ind, hidd), nn.GELU(), nn.Linear(hidd, outd))
    # x:(batch_size, ind)
    def forward(self, x):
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

# K折交叉验证 跑pytorch网络
def cv_torch(X, y, zero_init=False):
    # 分层为5折
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    # 输出维度
    n_classes = len(np.unique(y))
    # 存每一折准确率
    scores = []
    # 折的编号计数器
    fold_id = 1
    # 循环N_SPLITS次
    for tr_idx, te_idx in cv.split(X, y):
        # 创建空的标准化器对象
        scaler = StandardScaler()
        # 取训练行 测试行
        Xtr = scaler.fit_transform(X[tr_idx])
        Xte = scaler.transform(X[te_idx])
        # 调训练函数
        model = train_one_fold(Xtr, y[tr_idx], X.shape[1], n_classes, zero_init)
        # 调预测类别函数
        pred = predict(model, Xte)
        acc = float(np.mean(pred == y[te_idx]))
        scores.append(acc)
        print(f"fold{fold_id}/5 accuracy={acc:.4f}")
        fold_id += 1
    return np.array(scores)

# 构建模型
def build_sklearn_models():
    # 输入 StandardScaler标准化 逻辑回归/MLP分类 输出预测
    return {"LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)),
            "MLPClassifier": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(HIDDEN_DIM,), activation="relu", max_iter=300, random_state=RANDOM_SEED))}

# k折交叉网络 跑sklearn模型
def cv_sklearn(X, y):
    # 分层为5折
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    # 存两个模型各自的成绩
    results = {}
    for name, model in build_sklearn_models().items():
        # 存每个模型的5折的各自准确率
        scores = []
        # 遍历5折 训练 预测 加入准确率数组
        for tr_idx, te_idx in cv.split(X, y):
            model.fit(X[tr_idx], y[tr_idx])
            scores.append(float(np.mean(model.predict(X[te_idx]) == y[te_idx])))
        results[name] = np.array(scores)
    return results

# 格式化 均值±标准差
def fmt(scores):
    return f"{np.mean(scores):.4f}±{np.std(scores):.4f}"
