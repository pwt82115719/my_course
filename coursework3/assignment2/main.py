import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from data_loader import load_dataset, RANDOM_SEED
from trainer import Trainer
from plot import plot_learning_curves

HIDDEN_DIM = 64
EPOCHS = 100
BATCH_SIZE = 128
LEARNING_RATE = 0.05
PATIENCE = 10

class TwoLayerNet(nn.Module):
    def __init__(self, ind, hidd, outd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(ind, hidd), nn.ReLU(), nn.Linear(hidd, outd))

    def forward(self, x):
        return self.net(x)

def main():
    # numpy和torch随机数生成器
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    # 加载函数获得 训练特征 验证特征 训练标签 训练特征
    Xtr, Xval, ytr, yval = load_dataset()
    print(f"训练集: {Xtr.shape[0]}条  验证集: {Xval.shape[0]}条")
    # 标准化器
    scaler = StandardScaler()
    # 算训练集的均值标准差
    Xtr = scaler.fit_transform(Xtr)
    # 验证集不能用自己fit
    Xval = scaler.transform(Xval)
    # 把训练集的特征和标签按行打包成数据集 切成每批128条 每轮epoch前打乱
    train_loader = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                               torch.tensor(ytr, dtype=torch.long)),
                               batch_size = BATCH_SIZE, shuffle=True)
    # 验证集的特征和标签打包成数据集 不用打乱
    val_loader = DataLoader(TensorDataset(torch.tensor(Xval, dtype=torch.float32),
                                          torch.tensor(yval, dtype=torch.long)),
                                          batch_size=BATCH_SIZE)
    # 创建网络实例 输入维度=训练集列数 输出类别数=训练集里标签不同值的个数
    model = TwoLayerNet(Xtr.shape[1], HIDDEN_DIM, len(np.unique(ytr)))
    # 创建SGD优化器
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    # 交叉熵损失
    loss_fn = nn.CrossEntropyLoss()
    # 装通用训练器
    trainer = Trainer(model, opt, loss_fn, train_loader, val_loader)
    # 返回四条曲线数据
    history = trainer.train(EPOCHS, PATIENCE)
    # 根据数据画图 返回保存路径
    saved = plot_learning_curves(history)
    print(f"学习曲线已保存到 {saved}")


if __name__ == "__main__":
    main()