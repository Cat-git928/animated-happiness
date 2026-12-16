"""全局配置：集中放随机种子、数据划分比例、超参数和输出路径。

做实验时优先改这里，不要把参数散落到各个文件里。
"""
from pathlib import Path

# __file__ 是当前文件路径；resolve() 得到绝对路径；parent 取所在目录。
# 这样无论从哪个工作目录运行脚本，输出目录都固定指向项目根目录。
ROOT = Path(__file__).resolve().parent

# 三类输出：结果数据 / 图片 / 模型检查点
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "figures"
CHECKPOINTS = ROOT / "checkpoints"

# exist_ok=True：目录已存在时不报错，方便反复运行
for _d in (OUTPUTS, FIGURES, CHECKPOINTS):
    _d.mkdir(exist_ok=True)

# 固定随机种子：让数据划分、batch 打乱顺序、参数初始化都可复现
SEED = 42

# 第一次切分先留 20% 作测试集；剩下 80% 中再取 25% 作验证集。
# 最终比例 = 训练 60% / 验证 20% / 测试 20%
TEST_SIZE = 0.20
VAL_SIZE = 0.25

# 每个 batch 送 64 张图，兼顾训练速度和梯度稳定性
BATCH_SIZE = 64

# 逻辑回归基线配置
LOGISTIC_CFG = {
    "name": "logistic",                                   # main.py 据此选择模型类
    "model_kwargs": {"input_dim": 64, "num_classes": 10},  # 造模型时传给构造函数
    "lr": 0.01,           # Adam 优化器的学习率
    "weight_decay": 1e-4, # L2 正则，抑制权重过大
    "epochs": 120,        # 最多训练多少轮
    "patience": None,     # 线性模型不需要早停
}

# MLP 配置：改变 hidden_dim 就是"只改一个训练因素"的对比实验
MLP_CFG = {
    "name": "mlp",
    "model_kwargs": {"input_dim": 64, "hidden_dim": 64, "num_classes": 10},
    "lr": 1e-3,           # 比逻辑回归小：神经网络的 loss 曲面更陡
    "weight_decay": 1e-5,
    "epochs": 80,
    "patience": 12,       # 验证 loss 连续 12 轮不下降就提前停止
}

# 选做实验设置
ABLATION = {
    "enabled": True,
    "factor": "hidden_dim",   # 唯一改变的因素：隐藏层宽度
    "values": [32, 128],      # 与默认 64 一起对比，用验证集选最优
}
