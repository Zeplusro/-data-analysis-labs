
# ==============================
# 1. 导入需要使用的库
# ==============================

import os

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import sklearn
import platform
import json

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from itertools import combinations


# ==============================
# 2. 设置实验参数
# ==============================

# 数据文件与Python文件位于同一文件夹
P = Path(__file__).resolve().parent

# 固定随机种子
SEED = 42

# 历史时间区间的划分
BINS = [0, 1, 3, 6, 10, 16, 24,
        36, 52, 72, 100, 132, 168]


# ==============================
# 3. 特征工程
# ==============================

def features(x, v, steps=None):

    # 获取样本数量
    n = len(x)

    # 将预测时刻与输入数据对应起来
    t = np.arange(72, 168) if steps is None else steps + 72

    if t.ndim == 1:
        t = np.broadcast_to(t, (n, len(t)))

    r = np.arange(n)[:, None]

    # --------------------------
    # V1：直接使用原始6个变量
    # --------------------------

    if v == 1:
        return x[r, t]

    # --------------------------
    # V2：恢复实际运行模式
    # --------------------------

    z = x.copy()

    for j in range(1, 168):

        z[:, j, 4] = np.where(
            z[:, j, 4] == 0,
            z[:, j-1, 4],
            z[:, j, 4]
        )

    # --------------------------
    # V3：增加非线性特征
    # --------------------------

    if v == 3:

        # 除运行模式外的5个连续变量
        c = [0, 1, 2, 3, 5]

        # 平方项、交互项、tanh变换
        extra = (
            [z[:, :, i] ** 2 for i in c]
            +
            [z[:, :, i] * z[:, :, j]
             for i, j in combinations(range(6), 2)]
            +
            [np.tanh(z[:, :, i]) for i in c]
        )

        # 将新增特征与原始变量合并
        z = np.concatenate(
            [z, np.stack(extra, axis=-1)],
            axis=-1
        )

    # --------------------------
    # V2和V3：构造历史区间特征
    # --------------------------

    # 计算累积和，加快区间均值的计算
    cs = np.concatenate(
        [
            np.zeros((n, 1, z.shape[-1]), np.float32),
            np.cumsum(z, axis=1, dtype=np.float32)
        ],
        axis=1
    )

    parts = []

    # 依次计算12个历史区间的均值
    for lo, hi in zip(BINS[:-1], BINS[1:]):

        right = np.maximum(t + 1 - lo, 0)

        left = np.maximum(t + 1 - hi, 0)

        parts.append(
            (cs[r, right] - cs[r, left])
            / np.maximum(right - left, 1)[:, :, None]
            .astype(np.float32)
        )

    # 增加预测步位置特征
    parts.append(
        ((t - 72) / 95).astype(np.float32)[:, :, None]
    )

    # 合并所有特征
    return np.concatenate(parts, axis=-1)


# ==============================
# 4. 模型训练
# ==============================

def fit(x, y, ids, v):

    # 将96小时分为12段
    # 每段随机抽取一个预测时刻
    steps = (
        np.arange(0, 96, 8)[None, :]
        +
        np.random.default_rng(SEED).integers(
            0, 8, (len(ids), 12)
        )
    )

    blocks = []

    # 每次处理256个样本，降低内存占用
    for a in range(0, len(ids), 256):

        ix = ids[a:a+256]

        f = features(
            x[ix],
            v,
            steps[a:a+len(ix)]
        )

        blocks.append(
            f.reshape(-1, f.shape[-1])
        )

    # 合并训练特征
    f = np.concatenate(blocks)

    del blocks

    # 建立并训练岭回归模型
    model = Ridge(alpha=10, solver='cholesky')

    model.fit(
        f,
        y[ids[:, None], steps].ravel()
    )

    return model


# ==============================
# 5. 模型预测
# ==============================

def predict(model, x, ids, v):

    out = []

    # 每次处理128个样本
    for a in range(0, len(ids), 128):

        ix = ids[a:a+128]

        # 构造全部96个预测时刻的特征
        f = features(x[ix], v)

        # 使用训练好的模型进行预测
        pred = model.predict(
            f.reshape(-1, f.shape[-1])
        )

        # 恢复每个样本96个预测值的形状
        out.append(
            pred.reshape(len(ix), 96)
        )

    return np.concatenate(out)


# ==============================
# 6. 主实验流程
# ==============================

def run():

    # 读取训练数据
    x = np.load(P / 'train_x.npy')
    y = np.load(P / 'train_y.npy')

    # 检查数据形状及数值有效性
    assert x.shape == (13673, 168, 6)
    assert y.shape == (13673, 96)
    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    # 按80%和20%划分训练集、验证集
    tr, va = train_test_split(
        np.arange(len(x)),
        test_size=0.2,
        random_state=SEED
    )

    scores = []
    preds = []

    # --------------------------
    # 分别训练V1、V2和V3
    # --------------------------

    for v in (1, 2, 3):

        # 模型训练
        model = fit(x, y, tr, v)

        # 验证集预测
        pred = predict(model, x, va, v)

        # 计算MAE
        mae = float(np.abs(y[va] - pred).mean())

        scores.append(mae)
        preds.append(pred)

        print(
            'Version', v,
            'MAE', scores[-1],
            flush=True
        )

    # --------------------------
    # 选择最优版本
    # --------------------------

    best = int(np.argmin(scores)) + 1

    # 使用完整训练集重新训练最优模型
    model = fit(
        x, y,
        np.arange(len(x)),
        best
    )

    # --------------------------
    # 预测测试集
    # --------------------------

    test = np.load(P / 'test_x.npy')

    assert test.shape == (3389, 168, 6)

    pred = predict(
        model,
        test,
        np.arange(len(test)),
        best
    )

    # --------------------------
    # 生成最终提交文件
    # --------------------------

    sub = pd.read_csv(
        P / 'sample_submission.csv'
    )

    # 检查提交文件表头
    assert list(sub.columns) == (
        ['sample_id']
        + [f'y_step_{i}' for i in range(1, 97)]
    )

    # 检查样本编号
    assert np.array_equal(
        sub.sample_id,
        np.arange(3389)
    )

    # 检查预测结果
    assert pred.shape == (3389, 96)
    assert np.isfinite(pred).all()

    # 将预测结果填入模板
    sub.iloc[:, 1:] = pred.astype(np.float64)

    # 保存CSV文件
    sub.to_csv(
        P / 'submission.csv',
        index=False,
        encoding='utf-8',
        float_format='%.6f'
    )

    # 再次读取并检查最终文件
    check = pd.read_csv(P / 'submission.csv')

    assert check.shape == (3389, 97)

    assert np.array_equal(
        check.sample_id,
        np.arange(3389)
    )

    assert np.isfinite(
        check.iloc[:, 1:].to_numpy()
    ).all()

    # --------------------------
    # 保存用于绘图的验证样本
    # --------------------------

    np.savez_compressed(
        P / 'validation_example.npz',
        actual=y[va[0]],
        v1=preds[0][0],
        v2=preds[1][0],
        v3=preds[2][0]
    )

    # --------------------------
    # 保存实验记录
    # --------------------------

    result = dict(
        seed=SEED,
        train_count=len(tr),
        validation_count=len(va),
        mae=scores,
        best=best,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        train_y_min=float(y.min()),
        train_y_max=float(y.max()),
        train_y_mean=float(y.mean()),
        train_y_std=float(y.std())
    )

    (P / 'experiment_results.json').write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding='utf-8'
    )

    print(result, flush=True)


# ==============================
# 7. 执行实验
# ==============================

if __name__ == '__main__':
    run()
