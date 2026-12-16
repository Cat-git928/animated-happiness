"""主程序：串起整个作业流程。

01 逻辑回归基线 → 02 MLP 训练 → 选做单因素对比 → 测试评估 → 03 加载检查点单图推理。
"""
import copy
import json
import platform

import matplotlib
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (ABLATION, CHECKPOINTS, FIGURES, LOGISTIC_CFG, MLP_CFG,
                    OUTPUTS, SEED)
from data import get_loaders
from engine import evaluate, fit
from models import LogisticRegression, MLP
from visualize import plot_confusion, plot_curves, plot_misclassified


def build_model(cfg):
    """工厂函数：根据配置里的 name 造出对应模型，避免在主流程里写死类型。"""
    if cfg["name"] == "logistic":
        return LogisticRegression(**cfg["model_kwargs"])
    if cfg["name"] == "mlp":
        return MLP(**cfg["model_kwargs"])
    raise ValueError(f"未知模型: {cfg['name']}")


def evaluate_on_test(model, loaders, device, name, meta):
    """只在最终阶段调用：评估测试集，并产出混淆矩阵和 3 张错分分析。"""
    criterion = nn.CrossEntropyLoss()
    # 这里复用 engine.evaluate，它不会更新参数
    result = evaluate(model, loaders["test"], criterion, device)

    # probs / y 的顺序与 idx_test 一致（因为测试 DataLoader 没有 shuffle）
    y_true = result["y"].numpy()
    probs = result["probs"].numpy()
    y_pred = probs.argmax(axis=1)  # 取概率最大的类别作为硬预测

    cm = plot_confusion(y_true, y_pred, name, FIGURES)
    # np.where 找出预测错误的下标，取前 3 个做错分分析
    mis_pos = np.where(y_true != y_pred)[0][:3]
    examples = plot_misclassified(
        meta, y_true, y_pred, probs, mis_pos, name, FIGURES, OUTPUTS
    )

    return {
        "loss": round(result["loss"], 4),
        "accuracy": round(result["acc"], 4),
        "error_count": int((y_true != y_pred).sum()),
        "confusion_matrix": cm.tolist(),  # ndarray 不能直接 json 序列化，转成 list
        "misclassified_examples": examples,
    }


def main():
    # 固定两个库的随机种子，保证结果可复现
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # 有 GPU 就用 GPU，否则用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    loaders, meta = get_loaders()
    # 取一个 batch 做"现场检查"：确认输入 (N,64)、标签 long 型
    x_check, y_check = next(iter(loaders["test"]))
    print(f"现场检查: input={tuple(x_check.shape)}, logits 应为 (N,10), "
          f"label dtype={y_check.dtype}")

    # 把实际依赖版本写进文件，交作业时能说明环境
    dependencies = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (OUTPUTS / "dependency_versions.json").write_text(
        json.dumps(dependencies, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # 保存完整配置，便于别人复现实验
    (OUTPUTS / "config.json").write_text(
        json.dumps({"logistic": LOGISTIC_CFG, "mlp": MLP_CFG, "ablation": ABLATION},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 收集所有模型的训练历史，最后一起画曲线
    histories = {}

    # ===== 01 运行基线：逻辑回归 =====
    print("\n[01] 运行基线：逻辑回归（固定划分）")
    logistic, history, best = fit(
        build_model(LOGISTIC_CFG).to(device), loaders, LOGISTIC_CFG, device,
        CHECKPOINTS / "logistic_best.pt",
    )
    histories["logistic"] = history
    print(f"  最佳验证 loss = {best:.4f}")

    # ===== 02 观察训练：MLP =====
    print("\n[02] 观察训练：MLP（zero_grad / backward / step 见 engine.py）")
    mlp, history, best = fit(
        build_model(MLP_CFG).to(device), loaders, MLP_CFG, device,
        CHECKPOINTS / "mlp_best.pt",
    )
    histories["mlp"] = history
    print(f"  最佳验证 loss = {best:.4f}")

    # ===== 选做：只改一个因素（隐藏层宽度）=====
    selected_mlp, ablation_scores = mlp, {}
    if ABLATION["enabled"]:
        print("\n[选做] 只改一个因素：隐藏层宽度（用验证集选择，测试集保持独立）")
        # 把默认 64 也放进候选，用 deepcopy 避免改到原配置对象
        candidates = {MLP_CFG["model_kwargs"]["hidden_dim"]: (mlp, best)}
        for width in ABLATION["values"]:
            cfg = copy.deepcopy(MLP_CFG)
            cfg["model_kwargs"]["hidden_dim"] = width  # 唯一改变的地方
            label = f"mlp_h{width}"  # 用于命名检查点和曲线图例
            model, h, val_loss = fit(
                build_model(cfg).to(device), loaders, cfg, device,
                CHECKPOINTS / f"{label}_best.pt",
            )
            histories[label] = h
            ablation_scores[str(width)] = round(val_loss, 4)
            candidates[width] = (model, val_loss)
            print(f"  hidden_dim={width}: 最佳验证 loss = {val_loss:.4f}")
        # 验证 loss 越小越好，选最小的那个；测试集此刻还没被使用
        chosen = min(candidates, key=lambda w: candidates[w][1])
        selected_mlp = candidates[chosen][0]
        print(f"  按验证集选定 hidden_dim={chosen}")

    # 所有模型都训练完后再画曲线（含选做对比）
    plot_curves(histories, FIGURES)

    # ===== 测试集只在最终阶段评估一次 =====
    print("\n[测试] 仅在最终阶段评估测试集")
    metrics = {}
    for name, model in [("logistic", logistic), ("mlp_selected", selected_mlp)]:
        metrics[name] = evaluate_on_test(model, loaders, device, name, meta)
        print(f"  {name}: acc={metrics[name]['accuracy']:.4f}, "
              f"loss={metrics[name]['loss']:.4f}, "
              f"错分={metrics[name]['error_count']}")

    # 落盘：测试指标、训练历史、选做对比结果
    (OUTPUTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUTPUTS / "training_history.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )
    (OUTPUTS / "ablation.json").write_text(
        json.dumps(ablation_scores, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ===== 03 验证保存：从磁盘加载检查点，对单张测试图推理 =====
    print("\n[03] 验证保存：加载检查点，对单张测试图推理")
    ckpt = torch.load(CHECKPOINTS / "mlp_best.pt", map_location=device,
                      weights_only=False)  # weights_only=False 才能读取字典形式的配置
    # 先用保存的构造参数重建网络骨架，再把权重装进去
    restored = MLP(**ckpt["model_kwargs"]).to(device)
    restored.load_state_dict(ckpt["model_state_dict"])
    restored.eval()  # 切到评估模式

    # 取测试集第一张图；unsqueeze(0) 把 (64,) 变成 (1, 64)，因为模型要求输入是 (N,64)
    first_idx = int(meta["idx_test"][0])
    x0 = torch.from_numpy(meta["X_scaled"][first_idx]).unsqueeze(0).to(device)
    with torch.no_grad():  # 推理不需要算梯度
        logits = restored(x0)
        prob = F.softmax(logits, dim=1)[0]  # 去掉 batch 维，得到长度为 10 的概率

    print(f"  检查点 epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}")
    print(f"  样本全局索引={first_idx}, 真实={int(meta['y'][first_idx])}, "
          f"预测={int(prob.argmax())}, 置信度={float(prob.max()):.4f}")
    print("  概率分布: " + ", ".join(f"{i}:{float(prob[i]):.3f}" for i in range(10)))

    print("\n全部输出已保存至 outputs/、figures/、checkpoints/")


if __name__ == "__main__":
    # 只有直接运行本文件才执行 main；被别的模块 import 时不会自动跑
    main()
