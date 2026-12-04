import copy
import torch

class Trainer:
    def __init__(self, model, optimizer, loss_fn, train_loader, val_loader, device="cpu"):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        # 存最优参数
        self.best_state = None
        # 学习曲线的原始数据
        # 训练损失 训练准确率 验证损失 验证准确率
        self.history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}


    def _run_epoch(self, loader, train):
        # train:True 此轮为训练
        if train:
            self.model.train()
        # False 此轮为评估
        else:
            self.model.eval()
        # 本epoch的总损失
        total_loss = 0.0
        # 预测正确的样本数
        correct = 0
        # 见过的样本总数
        total = 0
        # 根据训练/评估决定是否记录梯度
        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                # 把特征/标签搬到设备上
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                # 向前传播
                logits = self.model(xb)
                # 算交叉熵损失
                loss = self.loss_fn(logits, yb)
                # 只在训练时执行
                if train:
                    # 清梯度 反向传播 按梯度改参数
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                # 这批总损失
                total_loss += loss.item() * yb.size(0)
                # 预测类别等于标签的话 答对数总数加一
                correct += (logits.argmax(dim=1) == yb).sum().item()
                # 算样本总数
                total += yb.size(0)
        # 返回 平均损失 准确率
        return total_loss / total, correct / total

    # epochs:最多训练多少轮 patience:验证准确率连续多少轮不提升就放弃
    def train(self, epochs, patience):
        # 历史最优验证准确率
        best_val_acc = -1.0
        # 最优轮次号
        best_epoch = -1
        # 连续无提升的次数
        wait = 0
        for epoch in range(1, epochs+1):
            # 训练一轮 得到平均损失和准确率
            train_loss, train_acc = self._run_epoch(self.train_loader, train=True)
            # 训出来的模型用验证集跑一次
            val_loss, val_acc = self._run_epoch(self.val_loader, train=False)
            # 记录四个指标 打印本轮信息
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            print(f"epoch {epoch:3d}/{epochs} "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
                  )
            # 如果本轮准确率历史新高 更新
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                # 拷贝当前的模型参数
                self.best_state = copy.deepcopy(self.model.state_dict())
                # 保存最优模型
                torch.save(self.best_state, "best_model.pth")
                # 有了最新的最好的准确率 容忍度重新清零开始计算
                wait = 0
            else:
                # 预测准确率没有提升
                wait += 1
                # 容忍度达到上限
                if wait >= patience:
                    print(f"early stopping: val_acc 连续{patience}轮无提升，在第{epoch}轮停止")
                    break
        # 把模型定为历史最优的状态
        self.model.load_state_dict(self.best_state)
        print(f"best epoch={best_epoch}  best val_acc={best_val_acc:.4f}  (best_model.pth已保存)")
        # 返回四条曲线的数据
        return self.history
