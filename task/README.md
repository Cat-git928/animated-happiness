# Digits 训练、验证与保存（课堂实操 + 课后作业）

用 PyTorch 在 scikit-learn `Digits` 数据集上完成一次完整建模：逻辑回归基线、MLP 训练观察、按验证损失保存检查点、加载后单张推理，并输出曲线、混淆矩阵和 3 张错分分析。

## 环境与运行

```powershell
cd d:\python_learning\task
pip install -r requirements.txt
python main.py
```

运行后实际依赖版本会写入 `outputs/dependency_versions.json`。

> 本机 `PATH` 中的 `python` 是 Microsoft Store 占位程序，运行无输出也不会生成文件。请改用课程环境：
> `& 'D:\python_home\anaconda\envs\python_learning\python.exe' main.py`
> （已验证环境：torch 2.11.0+cu128 / scikit-learn 1.9.1 / matplotlib 3.10.8 / numpy 2.5.5）

## 文件结构

| 文件 | 作用 |
| --- | --- |
| `config.py` | 随机种子、划分比例、超参数、输出目录 |
| `data.py` | 加载 Digits、固定分层划分、标准化、DataLoader，保存 `split.json` |
| `models.py` | `LogisticRegression`、`MLP` 定义 |
| `engine.py` | 训练单轮、评估、按验证损失保存/加载检查点、早停 |
| `visualize.py` | 曲线、混淆矩阵、错分样本图与分析 JSON |
| `main.py` | 主流程：基线 → MLP → 选做对比 → 测试评估 → 单图推理 |

输出：

- `outputs/split.json`：固定划分索引与数量，可复现
- `outputs/config.json`：超参数与实验配置
- `outputs/dependency_versions.json`：实际依赖版本
- `outputs/training_history.json`：各模型每轮 loss/acc，供曲线复核
- `outputs/metrics.json`：测试 loss、accuracy、混淆矩阵、3 个错分样本
- `outputs/misclassified_*.json`：错分样本的索引、真伪标签、Top-3 概率
- `outputs/ablation.json`：选做对比的验证 loss
- `figures/curves.png`、`figures/confusion_*.png`、`figures/misclassified_*.png`
- `checkpoints/*_best.pt`：按验证损失保存的最佳检查点（含模型参数、配置、epoch）

## 必答：训练过程解释

**1. train / val / test 如何分工？**
训练集用于计算梯度并更新参数；验证集不参与更新，只用于挑选超参数、早停和选取最佳检查点；测试集在整个训练和选择过程中完全不参与，只在最终评估一次，避免数据泄露导致指标虚高。本作业按 60%/20%/20% 分层划分，随机种子固定为 42，标准化只在训练集上 `fit`。

**2. `backward` 与 `step` 有什么区别？**
`loss.backward()` 利用 autograd 计算各参数的梯度，写入 `param.grad`，**不修改参数**；`optimizer.step()` 读取 `param.grad` 并按优化器规则（这里是 Adam）**真正更新参数**。三者顺序为 `zero_grad()` → `forward/loss` → `backward()` → `step()`。`zero_grad()` 不可省略，否则梯度会跨 batch 累积。代码位置见 `engine.py` 的 `train_one_epoch`。

**3. 分类概率与准确率有什么区别？**
概率是 `softmax(logits)` 输出的每个类别置信度，是一个长度为 10、和为 1 的向量，反映模型对各类别的相对信心；准确率是 `(argmax(prob) == label)` 的正确数占总样本数的比例，是一个标量。准确率由概率经 argmax 变成硬预测后统计得到，并不直接使用概率数值；概率还能用于置信度筛选、Top-k 和阈值调整。

## 简短结果分析

本次实测（固定种子 42，已运行验证）：

| 模型 | 最佳验证 loss | 测试准确率 | 测试 loss | 错分数 |
| --- | --- | --- | --- | --- |
| 逻辑回归 | 0.0968 | 0.9556 | 0.1176 | 16 / 361 |
| MLP（hidden=128，按验证集选中） | 0.0485 | 0.9806 | 0.0771 | 7 / 361 |

检查点加载后对首张测试图推理：全局索引 618，真实 5，预测 5，置信度 0.9955。

分析：逻辑回归是线性决策边界，验证 loss 下降较快但会较早 plateau；MLP 有 ReLU 非线性，测试准确率更高。隐藏层宽度对比中 128 > 64（0.0652）> 32（0.0830）按验证集胜出，且测试集只在选定后评估一次。混淆矩阵对角线越集中越好，非对角线数值指出最容易混淆的数字对；错分图和 `misclassified_*.json` 给出具体样本的预测概率，便于判断是否属于“低置信度错判”或“高置信度错判”。

各方案完整验证对比见 `outputs/ablation.json`。

## 问题记录（已在处理过程中的应对）

| 问题 | 处理方式 |
| --- | --- |
| Windows 下 matplotlib 可能弹出 GUI 阻塞脚本 | `visualize.py` 使用 `matplotlib.use("Agg")` 无界面后端 |
| `CrossEntropyLoss` 要求标签为 long 型 | `data.py` 强制 `astype(np.int64)`，`engine.py` 中断言检查 |
| 新版 PyTorch `torch.load` 默认 `weights_only=True` 会拒绝加载含配置的字典 | 加载检查点时显式传入 `weights_only=False` |
| 标准化若用全量数据会泄露验证/测试信息 | `StandardScaler` 仅在训练集 `fit` |
| 训练轮数过多可能过拟合 | 按验证集最佳 loss 保存检查点，并设置早停 `patience=12` |

如运行中出现其他问题，可在此表继续追加“现象 → 原因 → 处理”。
