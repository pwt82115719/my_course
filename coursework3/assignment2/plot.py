import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "cm-unicode-0.7.0")
for _f in os.listdir(FONTS_DIR):
    if _f.endswith(".ttf"):
        fm.fontManager.addfont(os.path.join(FONTS_DIR, _f))
plt.rcParams["font.family"] = ["CMU Serif", "DejaVu Sans"]


def plot_learning_curves(history, save_path="learning_curves.png"):
    # 建一张空白画布 9x4英寸
    fig = plt.figure(figsize=(9, 4))
    # 把画布氛围一行两列 此子图占左半边
    ax1 = fig.add_subplot(1, 2, 1)
    # 画两线曲线
    ax1.plot(history["train_loss"], label="train", color="#F40B70")
    ax1.plot(history["val_loss"], label="val", color="#007eff")
    # 写坐标轴
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    # 显示图例 标题
    ax1.legend()
    ax1.set_title("Loss")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(history["train_acc"], label="train", color="#F40B70")
    ax2.plot(history["val_acc"], label="val", color="#007eff")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.legend()
    ax2.set_title("Accuracy")
    # 在整张画布上写图的名字 底部居中
    fig.text(0.5, 0.01, "Fig.1 Learning curves of loss and accuracy(train/validation)", ha="center", fontsize=12)
    # 自动排版 左边界0% 下边界4% 右边界100% 上边界100%
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    # 存为图片 每英寸150像素
    plt.savefig(save_path, dpi=150)
    # 关闭画布 释放内存
    plt.close(fig)
    # 返回保存路径
    return save_path
