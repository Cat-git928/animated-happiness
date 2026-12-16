"""模型定义。

两个模型都只输出 logits（未归一化的类别分数），再由 CrossEntropyLoss 或
softmax 把它转成概率。这样训练和推理用同一套逻辑。
"""
import torch.nn as nn


class LogisticRegression(nn.Module):
    """线性模型（多类逻辑回归）：logits = XW + b，输出形状 (N, 10)。

    这里用 PyTorch 实现而不是 sklearn，是为了和 MLP 共用同一套训练循环，
    方便观察 zero_grad / backward / step 三个步骤。
    """

    def __init__(self, input_dim=64, num_classes=10):
        super().__init__()  # 必须先调用父类构造函数，参数才能被正确注册
        # 一个全连接层：把 64 维输入映射为 10 个类别分数
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        # x: (N, 64) -> 返回: (N, 10) 的 logits
        return self.linear(x)


class MLP(nn.Module):
    """两层全连接网络：64 -> hidden_dim -> 10。

    中间的 ReLU 引入非线性，因此能拟合比线性模型更复杂的决策边界。
    """

    def __init__(self, input_dim=64, hidden_dim=64, num_classes=10):
        super().__init__()
        # Sequential 按顺序串联各层：线性 -> 激活 -> 线性
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),    # 输入层到隐藏层
            nn.ReLU(),                           # 激活函数 f(x)=max(0,x)
            nn.Linear(hidden_dim, num_classes),  # 隐藏层到输出层，得到 10 个 logits
        )

    def forward(self, x):
        # 前向传播：把输入依次送进 Sequential 中的每一层
        return self.net(x)
