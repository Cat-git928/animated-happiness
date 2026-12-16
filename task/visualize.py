"""可视化模块：训练曲线、混淆矩阵、错分样本图与分析 JSON。"""
import json

import matplotlib
# 必须在 import pyplot 之前设置：使用无界面后端，避免 Windows 下弹窗阻塞脚本
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_curves(histories, figures_dir):
    """把多个模型的训练/验证 loss 和 accuracy 画在同一张图上对比。"""
    # 一行两列：左 loss，右 accuracy
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for name, h in histories.items():
        # 横轴是 epoch，从 1 开始
        epochs = range(1, len(h["train_loss"]) + 1)
        # 实线 = 训练集，虚线 = 验证集，便于观察是否过拟合
        axes[0].plot(epochs, h["train_loss"], label=f"{name}-train")
        axes[0].plot(epochs, h["val_loss"], "--", label=f"{name}-val")
        axes[1].plot(epochs, h["train_acc"], label=f"{name}-train")
        axes[1].plot(epochs, h["val_acc"], "--", label=f"{name}-val")

    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)  # 图例小一点，模型多时不会挡住曲线
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend(fontsize=8)

    fig.tight_layout()  # 自动调整间距，防止标签被裁掉
    fig.savefig(figures_dir / "curves.png", dpi=150)
    plt.close(fig)  # 关掉画布，避免连续画图时占用内存


def plot_confusion(y_true, y_pred, name, figures_dir):
    """画 10x10 混淆矩阵：行是真实类别，列是预测类别。"""
    # labels=range(10) 保证即使某个数字没出现，矩阵也是固定 10x10
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")  # 颜色越深表示样本数越多
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {name}")

    # 在每个格子里写数字；深色格子用白字，浅色格子用黑字，保证可读
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black", fontsize=8)

    fig.colorbar(im, ax=ax)  # 颜色条说明颜色对应的数量
    fig.tight_layout()
    fig.savefig(figures_dir / f"confusion_{name}.png", dpi=150)
    plt.close(fig)
    return cm  # 返回矩阵本身，main.py 会把它写进 metrics.json


def plot_misclassified(meta, y_true, y_pred, probs, positions, name, figures_dir, outputs_dir):
    """保存前 3 个错分样本的图和分析 JSON。"""
    # np.atleast_1d / 取最大值是为了兼容只找到 0 个或 1 个错分样本的情况
    n = max(len(positions), 1)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    axes = list(np.atleast_1d(axes))

    items = []
    for ax, pos in zip(axes, positions):
        # pos 是测试集内部的顺序；gidx 是该样本在全部 1797 张图中的编号
        gidx = int(meta["idx_test"][pos])
        p = probs[pos]  # 该样本的 10 类概率
        # argsort 默认升序，[::-1] 反转后取前 3，得到概率最高的 3 个类别
        top3 = np.argsort(p)[::-1][:3]

        # 用原始 8x8 像素画图（不用标准化后的数据，那样显示不直观）
        ax.imshow(meta["images"][gidx], cmap="gray", interpolation="nearest")
        ax.set_title(f"idx={gidx} true={y_true[pos]} pred={y_pred[pos]}\n"
                     f"p={p[y_pred[pos]]:.2f}", fontsize=9)
        ax.axis("off")  # 隐藏坐标轴，只保留数字图像

        # 记录结构化分析，方便写进作业：真实标签、预测标签、置信度、Top3 概率
        items.append({
            "global_index": gidx,
            "true_label": int(y_true[pos]),
            "predicted_label": int(y_pred[pos]),
            "predicted_probability": round(float(p[y_pred[pos]]), 4),
            "top3": [{"label": int(i), "prob": round(float(p[i]), 4)} for i in top3],
        })

    fig.tight_layout()
    fig.savefig(figures_dir / f"misclassified_{name}.png", dpi=150)
    plt.close(fig)
    # ensure_ascii=False 让 JSON 中的中文正常显示（这里虽是英文键，但保持习惯）
    (outputs_dir / f"misclassified_{name}.json").write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return items
