## 代码
#### data_loader.py
选了作业二的蘑菇数据集 此程序用于加载数据集
数据集现在在程序所在文件夹里的data文件夹里，.gitignore使数据不会被上传到仓库

#### experiment.py
此程序包含：
- TwoLayerNet 两层神经网络的定义
- train_one_fold 单折训练循环
- predict 预测
- cv-torch pytorch的5折交叉验证
- build_sklearn_models 建立sklearn对照模型
- cv_learn sklearn的5折交叉验证
- fmt 格式化均值±标准差

#### main.py
调pytorch的训练和sklearn的训练
分所有权重初始不为0 和 初始全为0


## 运行
在assignment1目录下，终端直接python main.py
(需要装torch pandas scikit-learn)


## 函数作用
#### optimizer.zero_grad()
把模型所有参数的`.grad`清零：pytorch会默认把梯度累加，所以每次反向传播前要把上一步的梯度清零 

#### loss.backward()
反向传播：自动求导，算Loss关于各个参数的梯度

#### optimizer.step()
更新参数：根据算出来的梯度和优化器设置的学习率，更新模型所有参数

#### nn.CrossEntropyLoss
里面包含LogSoftmax和NLLLoss：首先对原始的logits应用softmax,然后取正确类别概率的对数，最后取负数，求平均。
所以，网络最后一层后不要再加一个softmax，这里已经包含softmax，不应该重复计算。softmax里求e的x次方会把大数放大、小数缩小，但是算完一次softmax后的值是归一化后的小数，每个数都在0~1之间，然后再做一次softmax，会把这些概率都变得更平均，把数值上的差异缩小了。
这样反向传播传回去，梯度特别小，模型学不到什么东西，所以准确率上不去，loss下不来了。


## 思考题
如果把所有权重初始化为0，会出现对称性锁死：
第一层输出w1x+b1,w和b都为0，输出结果始终为0，ReLU之后还是0，第二层输出什么取决于b2，就是一个常数。
反向传播时，第一层所有的神经元参数全是一样的(0)，反向传播计算出来的梯度也是一样的，不管隐藏层有多少个神经元，它们的更新动作完全同步，步长一样、方向一样，更新完后的权重也是一样的，就像只有一个神经元一样。
所以从头到尾，只有b2学到了东西，而b2的作用是控制两个类的固定概率。没法通过特征判断时，用b2预测的最优策略就是把概率设成这个数据集里两类数据的占比。我的蘑菇数据集里大概有61.8%是多数类，38.2%是少数类，所以accuracy=0.618, loss=-0.618xln(0.618)-0.382xln(0.382)=0.665, 是模型学习的极限(我的程序的运行结果见终端，下方 ## 我的思考尝试里复制了一部分)。
由此，应该在初始化的时候让模型里每个权重都有所不同，这样每个神经元的输出不同，反向传播得到不同的梯度，向各自不同的方向学习，这样它们才能被训练成很多个不同的特征检测器，实现更有效的学习预测。


## 我的思考尝试
#### 神经网络多加了一层
**以下是两层神经网络训练后的预测结果：**
```text
训练pytorch两层神经网络......
epoch  1/30 loss=0.4707
epoch 10/30 loss=0.0497
epoch 20/30 loss=0.0191
epoch 30/30 loss=0.0107
fold1/5 accuracy=0.9982
epoch  1/30 loss=0.4719
epoch 10/30 loss=0.0503
epoch 20/30 loss=0.0191
epoch 30/30 loss=0.0107
fold2/5 accuracy=1.0000
epoch  1/30 loss=0.5095
epoch 10/30 loss=0.0479
epoch 20/30 loss=0.0195
epoch 30/30 loss=0.0115
fold3/5 accuracy=0.9991
epoch  1/30 loss=0.4613
epoch 10/30 loss=0.0555
epoch 20/30 loss=0.0216
epoch 30/30 loss=0.0121
fold4/5 accuracy=0.9991
epoch  1/30 loss=0.4904
epoch 10/30 loss=0.0507
epoch 20/30 loss=0.0199
epoch 30/30 loss=0.0113
fold5/5 accuracy=0.9965

训练sklearn对照模型......

==================== 表1: Accuracy (5折交叉验证 均值±标准差) ====================
PyTorch TwoLayerNet    0.9986±0.0012
LogisticRegression     0.9872±0.0045
MLPClassifier          1.0000±0.0000
```

**加到三层以后：**
```text
训练pytorch三层神经网络......
epoch  1/30 loss=0.5796
epoch 10/30 loss=0.0283
epoch 20/30 loss=0.0072
epoch 30/30 loss=0.0034
fold1/5 accuracy=1.0000
epoch  1/30 loss=0.5576
epoch 10/30 loss=0.0259
epoch 20/30 loss=0.0069
epoch 30/30 loss=0.0032
fold2/5 accuracy=1.0000
epoch  1/30 loss=0.6073
epoch 10/30 loss=0.0289
epoch 20/30 loss=0.0072
epoch 30/30 loss=0.0035
fold3/5 accuracy=1.0000
epoch  1/30 loss=0.5894
epoch 10/30 loss=0.0273
epoch 20/30 loss=0.0071
epoch 30/30 loss=0.0033
fold4/5 accuracy=1.0000
epoch  1/30 loss=0.6180
epoch 10/30 loss=0.0267
epoch 20/30 loss=0.0072
epoch 30/30 loss=0.0035
fold5/5 accuracy=1.0000

训练sklearn对照模型......

==================== 表1: Accuracy (5折交叉验证 均值±标准差) ====================
PyTorch TwoLayerNet    1.0000±0.0000
LogisticRegression     0.9872±0.0045
MLPClassifier          1.0000±0.0000
```
发现：pytorch的预测准确率提高了，不过权重初始为0的话是没有任何变化的(那显然没有变化了)。
不过预测结果是1.0000，应该没有过拟合，还是不错的。

#### 换了三个别的激活函数：
**LeakyReLU(0.1)，Tanh(), GELU()**, 然后结果汇总如下：
| 激活函数 | Accuracy (均值±标准差) | 第30轮训练loss | 特点 |
|---|---|---|---|
| ReLU（基线） | 0.9986±0.0012 | ~0.011 | 非饱和，负区恒零，收敛最快最稳 |
| GELU | 0.9982±0.0019 | ~0.011 | 非饱和，平滑版ReLU，与基线重合 |
| LeakyReLU(0.1) | 0.9982±0.0014 | ~0.013 | 非饱和，负区小斜率，与基线无显著差异 |
| Tanh | 0.9961±0.0026 | ~0.025 | 饱和型，收敛慢约一倍，折间波动最大 |
| LogisticRegression（线性参照） | 0.9872±0.0045 | — | 无隐藏层的下限 |
| MLPClassifier（结构相同的现成实现） | 1.0000±0.0000 | — | 同结构成熟实现的上限参照 |

这里就是每次改了TwoLayerNet类里面的nn.Sequential，换成不同的函数，所以git里没有每个版本代码都上传。

三个激活函数：
- Tanh是一个饱和型函数，所以它的收敛速度比ReLU差不多慢一倍，最终loss也高一倍
- 其他三个非饱和的函数结果差不多
- 我的蘑菇数据集应该是线性可分度比较高的，所以几个模型差异不大，准确率也都比较高