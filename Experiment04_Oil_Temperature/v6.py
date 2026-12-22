
import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
import json
import joblib
import copy

from pathlib import Path
from itertools import combinations
from scipy.signal import lfilter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor


# =====================================
# 1. 实验参数
# =====================================

P = Path(__file__).resolve().parent

SEED = 42

MODEL_SEEDS = [42, 2026]

TRAIN_STEPS = 24

MAX_EPOCHS = 60

PATIENCE = 12

LR_PATIENCE = 4

INITIAL_LR = 0.001

MIN_LR = 0.000025

V5_MAE = 0.775572

BINS = [
    0, 1, 3, 6, 10, 16, 24,
    36, 52, 72, 100, 132, 168
]

TAUS = [4, 12, 24, 48, 96]

# 373个V3特征 + 30个指数加权特征
FEATURE_COUNT = 403


# =====================================
# 2. 数据预处理
# =====================================

def preprocess(x):

    z = x.copy().astype(np.float32)

    # 恢复实际运行模式
    for j in range(1, 168):

        z[:, j, 4] = np.where(
            z[:, j, 4] == 0,
            z[:, j-1, 4],
            z[:, j, 4]
        )

    return z


# =====================================
# 3. 特征工程
# =====================================

def features(x, steps=None):

    n = len(x)

    t = (
        np.arange(72, 168)
        if steps is None
        else steps + 72
    )

    if t.ndim == 1:

        t = np.broadcast_to(
            t, (n, len(t))
        )

    r = np.arange(n)[:, None]

    # -------------------------------
    # 3.1 恢复运行模式
    # -------------------------------

    raw = preprocess(x)

    z = raw.copy()

    c = [0, 1, 2, 3, 5]

    # -------------------------------
    # 3.2 构造非线性特征
    # -------------------------------

    extra = (

        [z[:, :, i] ** 2 for i in c]

        +

        [z[:, :, i] * z[:, :, j]
         for i, j in combinations(range(6), 2)]

        +

        [np.tanh(z[:, :, i]) for i in c]
    )

    z = np.concatenate(
        [z, np.stack(extra, axis=-1)],
        axis=-1
    )

    # -------------------------------
    # 3.3 历史区间均值
    # -------------------------------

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

    for lo, hi in zip(
        BINS[:-1], BINS[1:]
    ):

        right = np.maximum(
            t + 1 - lo, 0
        )

        left = np.maximum(
            t + 1 - hi, 0
        )

        mean_value = (

            (cs[r, right] - cs[r, left])

            /

            np.maximum(
                right - left, 1
            )[:, :, None].astype(np.float32)
        )

        parts.append(mean_value)

    # 预测步位置特征
    parts.append(

        ((t - 72) / 95)
        .astype(np.float32)[:, :, None]
    )

    # -------------------------------
    # 3.4 指数加权历史特征
    # -------------------------------

    # 只对6个基础变量进行指数加权，
    # 避免像V4一样产生大量冗余特征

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

        weighted = lfilter(

            b,

            a,

            raw,

            axis=1
        )

        correction = (

            1 - decay ** np.arange(1, 169)
        )

        weighted = (

            weighted

            /

            correction[None, :, None]
        )

        parts.append(

            weighted[r, t].astype(np.float32)
        )

    result = np.concatenate(

        parts,

        axis=-1
    )

    assert result.shape[-1] == FEATURE_COUNT

    return result


# =====================================
# 4. 构造特征矩阵
# =====================================

def build_features(x, ids, steps=None):

    num_steps = (

        96

        if steps is None

        else steps.shape[1]
    )

    result = np.empty(

        (
            len(ids) * num_steps,
            FEATURE_COUNT
        ),

        dtype=np.float32
    )

    for start in range(0, len(ids), 128):

        end = min(

            start + 128,

            len(ids)
        )

        ix = ids[start:end]

        current_steps = (

            None

            if steps is None

            else steps[start:end]
        )

        f = features(

            x[ix],

            current_steps
        )

        result[

            start * num_steps:

            end * num_steps

        ] = f.reshape(

            -1,

            FEATURE_COUNT
        )

    return result


# =====================================
# 5. 动态抽样
# =====================================

def sample_steps(n, rng):

    width = 96 // TRAIN_STEPS

    steps = (

        np.arange(

            0, 96, width

        )[None, :]

        +

        rng.integers(

            0,

            width,

            (n, TRAIN_STEPS)
        )
    )

    return steps


# =====================================
# 6. 分批预测
# =====================================

def predict_batches(model, f):

    out = []

    for start in range(0, len(f), 8192):

        pred = model.predict(

            f[start:start+8192]
        )

        out.append(pred)

    return np.concatenate(out)


# =====================================
# 7. 训练单个MLP模型
# =====================================

def train_model(

    x,

    y,

    tr,

    va,

    scaler,

    val_f,

    val_y,

    y_mean,

    y_std,

    model_seed

):

    rng = np.random.default_rng(

        model_seed
    )

    model = MLPRegressor(

        hidden_layer_sizes=(256, 128, 64),

        activation="relu",

        solver="adam",

        alpha=0.0003,

        batch_size=256,

        learning_rate_init=INITIAL_LR,

        max_iter=1,

        shuffle=True,

        random_state=model_seed,

        early_stopping=False
    )

    best_mae = float("inf")

    best_model = None

    best_pred = None

    best_epoch = 0

    wait = 0

    lr_wait = 0

    lr = INITIAL_LR

    history = []

    print(

        f"\nTraining model seed={model_seed}",

        flush=True
    )

    for epoch in range(

        1, MAX_EPOCHS + 1
    ):

        # ---------------------------
        # 7.1 每轮重新抽取训练时刻
        # ---------------------------

        steps = sample_steps(

            len(tr), rng
        )

        train_f = build_features(

            x,

            tr,

            steps
        )

        train_y = y[

            tr[:, None],

            steps

        ].ravel()

        train_f = scaler.transform(

            train_f
        )

        train_y = (

            train_y - y_mean

        ) / y_std

        # ---------------------------
        # 7.2 训练神经网络
        # ---------------------------

        order = rng.permutation(

            len(train_f)
        )

        for start in range(

            0, len(order), 8192
        ):

            ix = order[

                start:start+8192
            ]

            # 避免最后一个批次过小
            model.batch_size = min(

                256,

                len(ix)
            )

            model.partial_fit(

                train_f[ix],

                train_y[ix]
            )

        del train_f, train_y

        # ---------------------------
        # 7.3 验证集预测
        # ---------------------------

        val_pred = predict_batches(

            model,

            val_f
        )

        val_pred = (

            val_pred * y_std

            + y_mean
        )

        mae = float(

            np.abs(

                val_y - val_pred

            ).mean()
        )

        improved = mae < best_mae

        if improved:

            best_mae = mae

            best_epoch = epoch

            best_model = copy.deepcopy(

                model
            )

            best_pred = val_pred.copy()

            wait = 0

            lr_wait = 0

            joblib.dump(

                best_model,

                P / f"best_v6_{model_seed}.joblib"
            )

        else:

            wait += 1

            lr_wait += 1

        # ---------------------------
        # 7.4 学习率自动衰减
        # ---------------------------

        if lr_wait >= LR_PATIENCE:

            new_lr = max(

                lr * 0.5,

                MIN_LR
            )

            if new_lr < lr:

                lr = new_lr

                model.learning_rate_init = lr

                # 更新Adam优化器当前学习率
                optimizer = getattr(
                    model, "_optimizer", None
                )

                if optimizer is None:
                    raise RuntimeError(
                        "Cannot access Adam optimizer."
                    )

                optimizer.learning_rate_init = lr

                optimizer.learning_rate = lr

                print(

                    f"Reduce LR to {lr:.7f}",

                    flush=True
                )

                # 降低学习率后重新给予模型
                # 一定的优化机会
                wait = 0

            lr_wait = 0

        history.append({

            "epoch": epoch,

            "validation_mae": mae,

            "best_mae": best_mae,

            "learning_rate": lr
        })

        pd.DataFrame(history).to_csv(

            P / f"history_v6_{model_seed}.csv",

            index=False
        )

        marker = "*" if improved else ""

        print(

            f"Seed {model_seed} | "

            f"Epoch {epoch:03d} | "

            f"Val MAE: {mae:.6f} | "

            f"Best: {best_mae:.6f} | "

            f"LR: {lr:.7f} "

            f"{marker}",

            flush=True
        )

        if wait >= PATIENCE:

            print(

                "Early stopping.",

                flush=True
            )

            break

    print(

        f"Model {model_seed} best MAE: "

        f"{best_mae:.6f}, "

        f"epoch: {best_epoch}",

        flush=True
    )

    return (

        best_model,

        best_pred,

        best_mae,

        best_epoch
    )


# =====================================
# 8. 主实验
# =====================================

def run():

    print("Device: CPU", flush=True)

    print("Loading data...", flush=True)

    x = np.load(P / "train_x.npy")

    y = np.load(

        P / "train_y.npy"

    ).astype(np.float32)

    assert x.shape == (13673, 168, 6)

    assert y.shape == (13673, 96)

    assert np.isfinite(x).all()

    assert np.isfinite(y).all()

    # 保持与之前一致的验证集
    tr, va = train_test_split(

        np.arange(len(x)),

        test_size=0.2,

        random_state=SEED
    )

    print("Training samples:", len(tr))

    print("Validation samples:", len(va))

    print("Feature count:", FEATURE_COUNT)

    # -------------------------------
    # 8.1 拟合标准化参数
    # -------------------------------

    print(

        "Fitting feature scaler...",

        flush=True
    )

    scaler = StandardScaler(copy=False)

    rng = np.random.default_rng(SEED)

    steps = sample_steps(

        len(tr), rng
    )

    # 分批计算训练集统计量
    for start in range(

        0, len(tr), 128
    ):

        end = min(

            start + 128,

            len(tr)
        )

        f = features(

            x[tr[start:end]],

            steps[start:end]
        )

        scaler.partial_fit(

            f.reshape(

                -1,

                FEATURE_COUNT
            )
        )

    # 仅使用训练集标签计算统计量
    y_mean = float(y[tr].mean())

    y_std = max(

        float(y[tr].std()),

        1e-6
    )

    # -------------------------------
    # 8.2 构造验证集特征
    # -------------------------------

    print(

        "Building validation features...",

        flush=True
    )

    val_f = build_features(

        x, va
    )

    val_f = scaler.transform(

        val_f
    )

    val_y = y[va].ravel()

    joblib.dump(

        {

            "scaler": scaler,

            "y_mean": y_mean,

            "y_std": y_std

        },

        P / "normalization_v6.joblib"
    )

    # -------------------------------
    # 8.3 分别训练两个模型
    # -------------------------------

    models = []

    predictions = []

    individual_results = []

    for model_seed in MODEL_SEEDS:

        model, pred, mae, epoch = train_model(

            x,

            y,

            tr,

            va,

            scaler,

            val_f,

            val_y,

            y_mean,

            y_std,

            model_seed
        )

        models.append(model)

        predictions.append(pred)

        individual_results.append({

            "seed": model_seed,

            "mae": mae,

            "best_epoch": epoch
        })

    # -------------------------------
    # 8.4 模型集成
    # -------------------------------

    print(

        "\nTesting ensemble weights...",

        flush=True
    )

    best_mae = float("inf")

    best_weight = None

    best_pred = None

    ensemble_results = []

    # 尝试两种模型的不同组合比例
    # 包括只使用其中一个模型的情况

    for weight in np.linspace(0, 1, 11):

        pred = (

            weight * predictions[0]

            +

            (1 - weight) * predictions[1]
        )

        mae = float(

            np.abs(

                val_y - pred

            ).mean()
        )

        ensemble_results.append({

            "weight_model_1": float(weight),

            "weight_model_2": float(1 - weight),

            "mae": mae
        })

        print(

            f"Model1={weight:.1f}, "

            f"Model2={1-weight:.1f}, "

            f"MAE={mae:.6f}",

            flush=True
        )

        if mae < best_mae:

            best_mae = mae

            best_weight = float(weight)

            best_pred = pred.copy()

    # -------------------------------
    # 8.5 实验结果汇总
    # -------------------------------

    improvement = (

        (V5_MAE - best_mae)

        / V5_MAE * 100
    )

    print(

        "\n========== RESULTS =========="
    )

    for item in individual_results:

        print(

            f"Model seed={item['seed']}: "

            f"MAE={item['mae']:.6f}, "

            f"Epoch={item['best_epoch']}"
        )

    print(f"V5 MAE: {V5_MAE:.6f}")

    print(f"V6 MAE: {best_mae:.6f}")

    print(

        f"Best weights: "

        f"{best_weight:.2f}, "

        f"{1-best_weight:.2f}"
    )

    print(

        f"Improvement: {improvement:.2f}%"
    )

    result = {

        "model": "Dynamic sampling MLP ensemble",

        "seed": SEED,

        "device": "CPU",

        "feature_count": FEATURE_COUNT,

        "train_steps_per_epoch": TRAIN_STEPS,

        "hidden_layers": [256, 128, 64],

        "train_count": len(tr),

        "validation_count": len(va),

        "v5_mae": V5_MAE,

        "v6_mae": best_mae,

        "individual_results": individual_results,

        "ensemble_results": ensemble_results,

        "best_weight": best_weight,

        "improvement_percent": improvement
    }

    (P / "experiment_results_v6.json").write_text(

        json.dumps(

            result,

            ensure_ascii=False,

            indent=2
        ),

        encoding="utf-8"
    )

    np.savez_compressed(

        P / "validation_example_v6.npz",

        actual=y[va[0]],

        v6=best_pred.reshape(

            len(va), 96

        )[0]
    )

    del val_f, val_y

    # -------------------------------
    # 8.6 判断是否优于V5
    # -------------------------------

    if best_mae >= V5_MAE:

        print(

            "\nV6 did not improve V5."

        )

        print(

            "Keep submission_mlp_v5.csv."

        )

        return

    print(

        "\nV6 improved V5!",

        flush=True
    )

    # -------------------------------
    # 8.7 预测测试集
    # -------------------------------

    print(

        "Predicting test data...",

        flush=True
    )

    test = np.load(

        P / "test_x.npy"
    )

    assert test.shape == (

        3389, 168, 6
    )

    output = []

    for start in range(

        0, len(test), 64
    ):

        batch = test[

            start:start+64
        ]

        f = features(batch)

        f = f.reshape(

            -1,

            FEATURE_COUNT
        )

        # 使用训练集的标准化参数
        f = scaler.transform(f)

        pred1 = models[0].predict(f)

        pred2 = models[1].predict(f)

        pred = (

            best_weight * pred1

            +

            (1 - best_weight) * pred2
        )

        # 还原油温尺度
        pred = (

            pred * y_std + y_mean
        )

        output.append(

            pred.reshape(

                len(batch), 96
            )
        )

    pred = np.concatenate(output)

    assert pred.shape == (3389, 96)

    assert np.isfinite(pred).all()

    # -------------------------------
    # 8.8 生成提交文件
    # -------------------------------

    template = pd.read_csv(

        P / "sample_submission.csv"
    )

    assert list(template.columns) == (

        ["sample_id"]

        +

        [
            f"y_step_{i}"

            for i in range(1, 97)
        ]
    )

    assert np.array_equal(

        template["sample_id"].to_numpy(),

        np.arange(3389)
    )

    sub = pd.DataFrame(

        pred,

        columns=template.columns[1:]
    )

    sub.insert(

        0,

        "sample_id",

        template["sample_id"].to_numpy()
    )

    sub.to_csv(

        P / "submission_v6.csv",

        index=False,

        encoding="utf-8",

        float_format="%.6f"
    )

    check = pd.read_csv(

        P / "submission_v6.csv"
    )

    assert check.shape == (3389, 97)

    assert np.array_equal(

        check["sample_id"].to_numpy(),

        np.arange(3389)
    )

    assert np.isfinite(

        check.iloc[:, 1:].to_numpy()

    ).all()

    print(

        "Saved: submission_v6.csv",

        flush=True
    )


if __name__ == "__main__":

    run()
