"""训练与评估引擎：训练单轮、评估、保存检查点、按验证损失早停。"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def _check_batch(x, y):
    """现场检查：确认输入/输出/标签的形状和类型符合要求。"""
    # 输入必须是二维 (N, 64)，N 是本 batch 的样本数
    assert x.ndim == 2 and x.shape[1] == 64, f"输入应为 (N,64)，实际 {tuple(x.shape)}"
    # 标签必须是一维 long 型，否则 CrossEntropyLoss 会报错
    assert y.ndim == 1 and y.dtype == torch.long, f"标签应为 long 型一维张量，实际 {y.dtype}"


def train_one_epoch(model, loader, optimizer, criterion, device):
    """训练一个 epoch（完整过一遍训练集），三步训练过程在此清晰可见。"""
    model.train()  # 切换到训练模式（若有 Dropout/BatchNorm 会生效）
    total_loss, correct, n = 0.0, 0, 0  # 累计 loss、正确个数、样本总数

    for x, y in loader:
        # 把一个 batch 搬到 CPU/GPU
        x, y = x.to(device), y.to(device)
        _check_batch(x, y)

        # ===== 训练三步曲 =====
        optimizer.zero_grad()              # (1) 清零上一轮累积的梯度；不清零会跨 batch 累加
        logits = model(x)                  #    前向传播，得到 (N, 10) 的 logits
        assert logits.shape[1] == 10       #    现场检查：输出必须是 10 类
        loss = criterion(logits, y)        #    CrossEntropy 内部会做 softmax + 负对数似然
        loss.backward()                    # (2) 反向传播，autograd 把梯度写进 param.grad
        optimizer.step()                   # (3) 优化器读取 .grad 并真正更新参数
        # 注意：backward 只算梯度不改参数，step 才改参数

        # loss.item() 是单 batch 平均值，乘样本数得到该 batch 的 loss 总和
        total_loss += loss.item() * y.size(0)
        # argmax(dim=1) 取每行概率最大的类别，与真实标签比较得到正确数
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += y.size(0)

    # 除以总样本数得到整个 epoch 的平均 loss 和准确率
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在验证集/测试集上评估：不更新参数，也不构建计算图。"""
    # @torch.no_grad() 关闭梯度记录，节省显存和计算；model.eval() 切到评估模式
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    probs_list, y_list = [], []  # 保存每个 batch 的概率和标签，最后拼起来

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _check_batch(x, y)

        logits = model(x)
        loss = criterion(logits, y)
        probs = F.softmax(logits, dim=1)  # logits -> 概率，每行 10 个数之和为 1

        total_loss += loss.item() * y.size(0)
        # 硬预测：取概率最大的类别索引；准确率用的是这个"硬预测"，不是概率值本身
        correct += (probs.argmax(dim=1) == y).sum().item()
        n += y.size(0)
        # 搬到 CPU 再保存，避免占用 GPU 显存
        probs_list.append(probs.cpu())
        y_list.append(y.cpu())

    return {
        "loss": total_loss / n,                 # 平均交叉熵
        "acc": correct / n,                     # 准确率
        "probs": torch.cat(probs_list),         # 按 batch 顺序拼成 (N, 10)
        "y": torch.cat(y_list),                 # 对应的真实标签 (N,)
    }


def save_checkpoint(path, model, model_kwargs, cfg, epoch, val_loss, val_acc):
    """把当前最佳模型保存到磁盘，供之后重新加载推理。"""
    torch.save(
        {
            "model_kwargs": model_kwargs,       # 重建模型所需的构造参数
            "model_state_dict": model.state_dict(),  # 真正的权重
            "epoch": epoch,                     # 这是第几轮的最佳结果
            "val_loss": val_loss,               # 当时的验证 loss
            "val_acc": val_acc,                 # 当时的验证准确率
            "config": cfg,                      # 完整超参数，方便复现实验
        },
        path,
    )


def fit(model, loaders, cfg, device, ckpt_path):
    """完整训练流程：按验证损失保存最佳检查点 + 早停。

    返回加载了最佳权重（而非最后一轮权重）的模型、历史曲线和最佳验证 loss。
    """
    # Adam 优化器：利用动量自适应调整每个参数的学习率
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0)
    )
    criterion = nn.CrossEntropyLoss()  # 分类任务的标准损失
    patience = cfg.get("patience")     # 容忍多少轮验证 loss 不下降

    # 记录每轮指标，最后画曲线用
    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}

    # best_val 初始为正无穷；best_state 用 deepcopy 深拷贝权重，
    # 因为 state_dict 里的张量后续会被训练原地修改
    best_val, best_state, bad_epochs = float("inf"), copy.deepcopy(model.state_dict()), 0

    for epoch in range(1, cfg["epochs"] + 1):
        # 训练一轮 → 在验证集上评估一轮
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], optimizer, criterion, device
        )
        val = evaluate(model, loaders["val"], criterion, device)

        # 追加到历史记录
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val["acc"])

        # 只有验证 loss 变小（超过 1e-6 才算真下降）才更新最佳模型并保存
        if val["loss"] < best_val - 1e-6:
            best_val = val["loss"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            save_checkpoint(
                ckpt_path, model, cfg["model_kwargs"], cfg,
                epoch, best_val, val["acc"],
            )
        else:
            # 没变好就累计一次"坏轮数"，达到 patience 就早停，防止过拟合
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                print(f"  提前停止于 epoch {epoch}")
                break

    # 训练结束后把最佳权重装回模型，保证后续评估用的是最佳而不是最后一轮
    model.load_state_dict(best_state)
    return model, history, best_val
