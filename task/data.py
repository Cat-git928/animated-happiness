"""数据准备模块：加载 Digits、固定划分、标准化、打包成 DataLoader。"""
import json

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from config import BATCH_SIZE, OUTPUTS, SEED, TEST_SIZE, VAL_SIZE


def get_loaders():
    """加载 Digits，固定分层划分 60/20/20，并返回可复现的 DataLoader。

    返回:
        loaders: 键为 train/val/test 的 DataLoader 字典，供训练和评估使用
        meta: 原始数据、标准化数据、标签、8x8 图像和测试集索引，供画图和推理使用
    """
    # Digits 是 sklearn 内置手写数字数据集：1797 张 8x8 灰度图，共 10 类
    digits = load_digits()

    # digits.data 已把 8x8 展平成 64 维向量 (1797, 64)；转成 float32 便于 PyTorch 计算
    X = digits.data.astype(np.float32)

    # 标签必须是 long(int64)：CrossEntropyLoss 要求类别索引是整数型，
    # 而不是 float 或 one-hot 向量
    y = digits.target.astype(np.int64)

    # 只生成下标数组，不直接打乱数据：这样能把"哪几个样本进了哪个集合"保存下来
    idx = np.arange(len(y))

    # 第一次切分：留出 20% 作测试集。
    # stratify=y 表示分层抽样，保证各数字类别在三个集合中的比例一致
    idx_trainval, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    # 第二次切分：剩余 80% 中的 25% 作验证集，其余作训练集
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=VAL_SIZE, random_state=SEED, stratify=y[idx_trainval]
    )

    # 标准化（减均值、除标准差）只在训练集上 fit：
    # 如果用全量数据 fit，验证/测试的信息就泄露进训练过程了
    scaler = StandardScaler().fit(X[idx_train])
    # transform 对三套数据都用同一个 scaler，保证输入口径一致
    X_scaled = scaler.transform(X).astype(np.float32)

    def make_ds(indices):
        """按给定下标取特征和标签，打包成 PyTorch 的 TensorDataset。"""
        return TensorDataset(
            torch.from_numpy(X_scaled[indices]),
            torch.from_numpy(y[indices]),
        )

    # 训练集要打乱顺序；generator 固定种子，让每次运行的打乱顺序相同
    generator = torch.Generator().manual_seed(SEED)
    loaders = {
        "train": DataLoader(make_ds(idx_train), batch_size=BATCH_SIZE,
                            shuffle=True, generator=generator),
        # 验证/测试不打乱：这样模型输出 probs 的顺序能和 idx_test 一一对应，
        # 画图找错分样本时才能用同一个位置 pos 取到正确样本
        "val": DataLoader(make_ds(idx_val), batch_size=BATCH_SIZE),
        "test": DataLoader(make_ds(idx_test), batch_size=BATCH_SIZE),
    }

    # 把划分结果写入 JSON，交作业时能复核"数据到底怎么切的"
    split = {
        "seed": SEED,
        "stratified": True,
        "sizes": {
            "train": len(idx_train),
            "val": len(idx_val),
            "test": len(idx_test),
        },
        "train": idx_train.tolist(),
        "val": idx_val.tolist(),
        "test": idx_test.tolist(),
    }
    (OUTPUTS / "split.json").write_text(
        json.dumps(split, indent=2), encoding="utf-8"
    )

    # meta 保存额外信息：
    # - images 是原始 8x8 图像，画错分图要用
    # - X_scaled 是标准化后的数据，单张推理要用
    # - idx_test 记录测试样本在全体数据中的编号
    meta = {
        "X": X,                                  # 原始 64 维特征（取值约 0~16）
        "X_scaled": X_scaled,                    # 标准化后的特征，模型实际输入
        "y": y,                                  # 全体样本标签
        "images": digits.images,                 # 原始 (1797, 8, 8) 图像
        "idx_test": idx_test,                    # 测试集样本的下标
        "scaler_mean": scaler.mean_.tolist(),    # 记录均值，便于以后复用同一标准化
        "scaler_scale": scaler.scale_.tolist(),  # 记录标准差
    }
    return loaders, meta
