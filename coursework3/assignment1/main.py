import numpy as np
import torch
from data_loader import load_all
from experiment import cv_torch, cv_sklearn, fmt
RANDOM_SEED = 42

def main():
    # 给numpy的随机数生成器固定种子
    np.random.seed(RANDOM_SEED)
    # 给pytorch的随机数生成器固定种子
    torch.manual_seed(RANDOM_SEED)
    # loaded:{"Mushroom":(X数组, y数组)}
    loaded, load_errors = load_all()
    for name, err in load_errors.items():
        print(f"数据集{name}加载失败:{err}")
    if not loaded:
        print("没有可用数据集")
        return
    for name, (X, y) in loaded.items():
        print(f"数据集 {name}: 样本数={X.shape[0]}, 特征数={X.shape[1]}, 类别数={len(np.unique(y))}")
    print()
    print("训练pytorch两层神经网络......")
    # 调torch的5折验证函数
    torch_scores = cv_torch(X, y)
    print()
    print("训练sklearn对照模型......")
    # 调sklearn的对照模型
    sk_results = cv_sklearn(X, y)
    print()
    print("=" * 20 + " 表1: Accuracy (5折交叉验证 均值±标准差) " + "=" * 20)
    print(f"PyTorch TwoLayerNet    {fmt(torch_scores)}")
    print(f"LogisticRegression     {fmt(sk_results['LogisticRegression'])}")
    print(f"MLPClassifier          {fmt(sk_results['MLPClassifier'])}")
    print()
    print("思考题验证: 所有权重初始化为0 (nn.init.zeros_) 再跑5折交叉验证...")
    # 假如所有权重初始化为0 跑pytorch
    zero_scores = cv_torch(X, y, zero_init=True)
    print()
    print("=" * 20 + " 表2: 权重全零初始化 vs 默认初始化 " + "=" * 20)
    print(f"PyTorch TwoLayerNet 默认初始化   {fmt(torch_scores)}")
    print(f"PyTorch TwoLayerNet 全零初始化   {fmt(zero_scores)}")

if __name__ == "__main__":
    main()

    