
import os

os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import json
from pathlib import Path
from itertools import combinations
from scipy.signal import lfilter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

# ============================
# 1. 实验参数
# ============================

P = Path(__file__).resolve().parent

SEED = 42

BINS = [0, 1, 3, 6, 10, 16, 24,
        36, 52, 72, 100, 132, 168]

# 指数衰减时间尺度
TAUS = [2, 4, 8, 16, 24, 36, 48, 72]

# 尝试不同的岭回归参数
ALPHAS = [0.1, 1, 10, 100]

# 之前V3的验证集MAE
V3_MAE = 0.9862536787986755

# 每个样本抽取24个时刻训练
TRAIN_STEPS = 24


# ============================
# 2. 构造V4特征
# ============================

def features(x, steps=None):

    n = len(x)

    t = (
        np.arange(72, 168)
        if steps is None
        else steps + 72
    )

    if t.ndim == 1:
        t = np.broadcast_to(t, (n, len(t)))

    r = np.arange(n)[:, None]

    z = x.copy().astype(np.float32)

    # ------------------------
    # 2.1 恢复实际运行模式
    # ------------------------

    for j in range(1, 168):

        z[:, j, 4] = np.where(
            z[:, j, 4] == 0,
            z[:, j-1, 4],
            z[:, j, 4]
        )

    # ------------------------
    # 2.2 构造非线性特征
    # ------------------------

    c = [0, 1, 2, 3, 5]

    extra = (
        # 平方项
        [z[:, :, i] ** 2 for i in c]

        # 交互项
        + [z[:, :, i] * z[:, :, j]
           for i, j in combinations(range(6), 2)]

        # tanh变换
        + [np.tanh(z[:, :, i]) for i in c]

        # 新增立方项
        + [z[:, :, i] ** 3 for i in c]

        # 新增绝对值
        + [np.abs(z[:, :, i]) for i in c]
    )

    z = np.concatenate(
        [z, np.stack(extra, axis=-1)],
        axis=-1
    )

    # ------------------------
    # 2.3 历史区间均值
    # ------------------------

    cs = np.concatenate(
        [
            np.zeros(
                (n, 1, z.shape[-1]),
                dtype=np.float32
            ),
            np.cumsum(
                z,
                axis=1,
                dtype=np.float32
            )
        ],
        axis=1
    )

    parts = []

    for lo, hi in zip(BINS[:-1], BINS[1:]):

        right = np.maximum(t + 1 - lo, 0)
        left = np.maximum(t + 1 - hi, 0)

        mean_value = (
            (cs[r, right] - cs[r, left])
            / np.maximum(
                right - left, 1
            )[:, :, None].astype(np.float32)
        )

        parts.append(mean_value)

    # ------------------------
    # 2.4 新增指数衰减特征
    # ------------------------

    for tau in TAUS:

        decay = np.exp(-1.0 / tau)

        b = np.array(
            [1 - decay],
            dtype=np.float32
        )

        a = np.array(
            [1, -decay],
            dtype=np.float32
        )

        # 沿每个样本内部的时间轴计算
        weighted_sum = lfilter(
            b, a, z,
            axis=1
        )

        # 修正序列开始时的权重和
        time_index = np.arange(
            1, 169,
            dtype=np.float32
        )

        correction = (
            1 - decay ** time_index
        )

        weighted_mean = (
            weighted_sum
            / correction[None, :, None]
        )

        parts.append(
            weighted_mean[r, t].astype(np.float32)
        )

    # ------------------------
    # 2.5 预测步位置特征
    # ------------------------

    parts.append(
        ((t - 72) / 95)
        .astype(np.float32)[:, :, None]
    )

    return np.concatenate(parts, axis=-1)


# ============================
# 3. 构造训练数据
# ============================

def make_training_data(x, y, ids):

    width = 96 // TRAIN_STEPS

    # 每4小时随机抽取1个时刻
    steps = (
        np.arange(0, 96, width)[None, :]
        + np.random.default_rng(SEED).integers(
            0, width,
            (len(ids), TRAIN_STEPS)
        )
    )

    # 提前确定特征数量
    example = features(
        x[ids[:1]],
        steps[:1]
    )

    feature_count = example.shape[-1]

    print(
        'Number of features:',
        feature_count,
        flush=True
    )

    # 提前分配内存，避免重复拼接
    f_all = np.empty(
        (
            len(ids) * TRAIN_STEPS,
            feature_count
        ),
        dtype=np.float32
    )

    for start in range(0, len(ids), 128):

        end = min(start + 128, len(ids))

        ix = ids[start:end]

        f = features(
            x[ix],
            steps[start:end]
        )

        f_all[
            start * TRAIN_STEPS:
            end * TRAIN_STEPS
        ] = f.reshape(-1, feature_count)

    labels = y[
        ids[:, None],
        steps
    ].ravel()

    return f_all, labels


# ============================
# 4. 模型预测
# ============================

def predict(model, x, ids):

    out = []

    for start in range(0, len(ids), 64):

        ix = ids[start:start+64]

        f = features(x[ix])

        pred = model.predict(
            f.reshape(-1, f.shape[-1])
        )

        out.append(
            pred.reshape(len(ix), 96)
        )

    return np.concatenate(out)


# ============================
# 5. 主实验流程
# ============================

def run():

    print('Loading data...', flush=True)

    x = np.load(P / 'train_x.npy')
    y = np.load(P / 'train_y.npy')

    assert x.shape == (13673, 168, 6)
    assert y.shape == (13673, 96)

    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    # 保持之前的训练集和验证集划分
    tr, va = train_test_split(
        np.arange(len(x)),
        test_size=0.2,
        random_state=SEED
    )

    print(
        'Training samples:', len(tr),
        flush=True
    )

    print(
        'Validation samples:', len(va),
        flush=True
    )

    # ------------------------
    # 5.1 构造训练特征
    # ------------------------

    print(
        'Building V4 training features...',
        flush=True
    )

    train_f, train_labels = make_training_data(
        x, y, tr
    )

    scores = []

    best_mae = float('inf')
    best_alpha = None
    best_pred = None

    # ------------------------
    # 5.2 尝试不同alpha
    # ------------------------

    for alpha in ALPHAS:

        print(
            'Training alpha =', alpha,
            flush=True
        )

        model = Ridge(
            alpha=alpha,
            solver='cholesky'
        )

        model.fit(
            train_f,
            train_labels
        )

        pred = predict(model, x, va)

        mae = float(
            np.abs(y[va] - pred).mean()
        )

        scores.append({
            'alpha': alpha,
            'mae': mae
        })

        print(
            f'V4 alpha={alpha}, MAE={mae:.6f}',
            flush=True
        )

        if mae < best_mae:

            best_mae = mae
            best_alpha = alpha
            best_pred = pred.copy()

    # 释放训练特征占用的内存
    del train_f, train_labels

    # ------------------------
    # 5.3 比较V3和V4
    # ------------------------

    improvement = (
        (V3_MAE - best_mae)
        / V3_MAE * 100
    )

    print('\n========== RESULTS ==========')

    print(f'V3 MAE: {V3_MAE:.6f}')
    print(f'V4 MAE: {best_mae:.6f}')
    print(f'Best alpha: {best_alpha}')
    print(f'Improvement: {improvement:.2f}%')

    result = {
        'seed': SEED,
        'v3_mae': V3_MAE,
        'v4_mae': best_mae,
        'best_alpha': best_alpha,
        'improvement_percent': improvement,
        'train_steps': TRAIN_STEPS,
        'taus': TAUS,
        'alpha_results': scores
    }

    # 保存真实实验记录
    (P / 'experiment_results_v4.json').write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding='utf-8'
    )

    # 保存绘图数据
    np.savez_compressed(
        P / 'validation_example_v4.npz',
        actual=y[va[0]],
        v4=best_pred[0]
    )

    # ------------------------
    # 5.4 判断是否值得提交
    # ------------------------

    if best_mae >= V3_MAE:

        print(
            '\nV4 did not improve V3.',
            flush=True
        )

        print(
            'Keep the original submission.csv.',
            flush=True
        )

        return

    # ------------------------
    # 5.5 完整训练集重新训练
    # ------------------------

    print(
        '\nV4 improved V3!',
        flush=True
    )

    print(
        'Training on the full dataset...',
        flush=True
    )

    full_f, full_labels = make_training_data(
        x, y, np.arange(len(x))
    )

    model = Ridge(
        alpha=best_alpha,
        solver='cholesky'
    )

    model.fit(full_f, full_labels)

    del full_f, full_labels

    # ------------------------
    # 5.6 预测测试集
    # ------------------------

    test = np.load(P / 'test_x.npy')

    assert test.shape == (3389, 168, 6)

    pred = predict(
        model,
        test,
        np.arange(len(test))
    )

    assert pred.shape == (3389, 96)
    assert np.isfinite(pred).all()

    # ------------------------
    # 5.7 保存新版提交文件
    # ------------------------

    sub = pd.read_csv(
        P / 'sample_submission.csv'
    )

    assert list(sub.columns) == (
        ['sample_id']
        + [f'y_step_{i}' for i in range(1, 97)]
    )

    assert np.array_equal(
        sub['sample_id'].to_numpy(),
        np.arange(3389)
    )

    sub = pd.DataFrame(
        pred,
        columns=sub.columns[1:]
    )

    sub.insert(
        0,
        'sample_id',
        np.arange(3389)
    )

    sub.to_csv(
        P / 'submission_v4.csv',
        index=False,
        encoding='utf-8',
        float_format='%.6f'
    )

    # 再次检查提交文件
    check = pd.read_csv(
        P / 'submission_v4.csv'
    )

    assert check.shape == (3389, 97)

    assert np.array_equal(
        check['sample_id'].to_numpy(),
        np.arange(3389)
    )

    assert np.isfinite(
        check.iloc[:, 1:].to_numpy()
    ).all()

    print(
        '\nSaved: submission_v4.csv',
        flush=True
    )


if __name__ == '__main__':
    run()
