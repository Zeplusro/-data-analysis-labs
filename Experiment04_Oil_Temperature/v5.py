
import os

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# 导入之前V1-V3代码中的特征构造函数
from oil_temperature import features

# ==========================
# 1. 实验参数
# ==========================

P = Path(__file__).resolve().parent

SEED = 42

TRAIN_STEPS = 24

MAX_EPOCHS = 80

PATIENCE = 12

BATCH_SIZE = 1024

V4_MAE = 0.961131

rng = np.random.default_rng(SEED)


# ==========================
# 2. 构造特征
# ==========================

def build_features(x, ids, steps=None):

    num_steps = 96 if steps is None else steps.shape[1]

    result = np.empty(
        (len(ids) * num_steps, 373),
        dtype=np.float32
    )

    for start in range(0, len(ids), 128):

        end = min(start + 128, len(ids))

        ix = ids[start:end]

        current_steps = (
            None if steps is None
            else steps[start:end]
        )

        f = features(
            x[ix],
            3,
            current_steps
        )

        result[
            start * num_steps:
            end * num_steps
        ] = f.reshape(-1, 373)

    return result


# ==========================
# 3. 抽取训练时刻
# ==========================

def sample_steps(n):

    width = 96 // TRAIN_STEPS

    return (
        np.arange(0, 96, width)[None, :]
        +
        np.random.default_rng(SEED).integers(
            0,
            width,
            (n, TRAIN_STEPS)
        )
    )


# ==========================
# 4. 分批预测
# ==========================

def predict_batches(model, f):

    predictions = []

    for start in range(0, len(f), 8192):

        pred = model.predict(
            f[start:start + 8192]
        )

        predictions.append(pred)

    return np.concatenate(predictions)


# ==========================
# 5. 主实验
# ==========================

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

    # 保持与之前完全相同的验证集
    tr, va = train_test_split(
        np.arange(len(x)),
        test_size=0.2,
        random_state=SEED
    )

    print("Training samples:", len(tr))
    print("Validation samples:", len(va))

    # ==========================
    # 5.1 构造训练特征
    # ==========================

    print(
        "Building training features...",
        flush=True
    )

    steps = sample_steps(len(tr))

    train_f = build_features(
        x, tr, steps
    )

    train_y = y[
        tr[:, None], steps
    ].ravel()

    print(
        "Building validation features...",
        flush=True
    )

    val_f = build_features(
        x, va
    )

    val_y = y[va].ravel()

    # ==========================
    # 5.2 标准化
    # ==========================

    print(
        "Standardizing features...",
        flush=True
    )

    # 只使用训练数据拟合标准化参数
    scaler = StandardScaler(copy=False)

    train_f = scaler.fit_transform(train_f)

    val_f = scaler.transform(val_f)

    y_mean = float(train_y.mean())

    y_std = max(
        float(train_y.std()),
        1e-6
    )

    train_y = (
        train_y - y_mean
    ) / y_std

    # ==========================
    # 5.3 建立MLP神经网络
    # ==========================

    model = MLPRegressor(

        hidden_layer_sizes=(128, 64, 32),

        activation="relu",

        solver="adam",

        alpha=0.0001,

        batch_size=BATCH_SIZE,

        learning_rate_init=0.001,

        max_iter=1,

        shuffle=True,

        random_state=SEED,

        early_stopping=False
    )

    best_mae = float("inf")

    best_epoch = 0

    wait = 0

    history = []

    checkpoint = P / "best_mlp_v5.joblib"

    # ==========================
    # 5.4 多轮训练
    # ==========================

    print(
        "\nStart MLP training...",
        flush=True
    )

    for epoch in range(1, MAX_EPOCHS + 1):

        # 打乱训练观测顺序
        order = rng.permutation(
            len(train_f)
        )

        # 增量训练，保留上一轮参数
        for start in range(
            0, len(order), 8192
        ):

            ix = order[start:start+8192]

            model.partial_fit(
                train_f[ix],
                train_y[ix]
            )

        # 预测验证集全部96小时
        val_pred = predict_batches(
            model,
            val_f
        )

        # 还原真实油温尺度
        val_pred = (
            val_pred * y_std + y_mean
        )

        # 计算真实MAE
        mae = float(
            np.abs(
                val_y - val_pred
            ).mean()
        )

        history.append({
            "epoch": epoch,
            "validation_mae": mae
        })

        pd.DataFrame(history).to_csv(
            P / "training_history_mlp_v5.csv",
            index=False
        )

        improved = mae < best_mae

        if improved:

            best_mae = mae

            best_epoch = epoch

            wait = 0

            # 保存最佳模型
            joblib.dump(
                model,
                checkpoint
            )

        else:

            wait += 1

        marker = "*" if improved else ""

        print(
            f"Epoch {epoch:03d} | "
            f"Val MAE: {mae:.6f} | "
            f"Best MAE: {best_mae:.6f} "
            f"{marker}",
            flush=True
        )

        # 连续多轮没有提升则停止
        if wait >= PATIENCE:

            print(
                "Early stopping.",
                flush=True
            )

            break

    # ==========================
    # 5.5 恢复最佳模型
    # ==========================

    model = joblib.load(checkpoint)

    best_pred = predict_batches(
        model, val_f
    )

    best_pred = (
        best_pred * y_std + y_mean
    )

    best_mae = float(
        np.abs(val_y - best_pred).mean()
    )

    improvement = (
        (V4_MAE - best_mae)
        / V4_MAE * 100
    )

    print("\n========== RESULTS ==========")

    print(f"V4 MAE: {V4_MAE:.6f}")

    print(f"V5 MLP MAE: {best_mae:.6f}")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Improvement: {improvement:.2f}%"
    )

    # 保存实验记录
    result = {

        "model": "MLPRegressor",

        "seed": SEED,

        "device": "CPU",

        "train_count": len(tr),

        "validation_count": len(va),

        "features": 373,

        "hidden_layers": [128, 64, 32],

        "train_steps": TRAIN_STEPS,

        "v4_mae": V4_MAE,

        "v5_mae": best_mae,

        "best_epoch": best_epoch,

        "improvement_percent": improvement
    }

    (P / "experiment_results_mlp_v5.json").write_text(

        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    # 保存验证样本，用于画图
    np.savez_compressed(

        P / "validation_example_mlp_v5.npz",

        actual=y[va[0]],

        v5=best_pred.reshape(
            len(va), 96
        )[0]
    )

    # 保存模型标准化参数
    joblib.dump(

        {
            "scaler": scaler,
            "y_mean": y_mean,
            "y_std": y_std
        },

        P / "normalization_mlp_v5.joblib"
    )

    # 释放内存
    del train_f, train_y, val_f, val_y

    # ==========================
    # 5.6 判断是否取得改进
    # ==========================

    if best_mae >= V4_MAE:

        print(
            "\nV5 did not improve V4.",
            flush=True
        )

        print(
            "Keep submission_v4.csv.",
            flush=True
        )

        return

    # ==========================
    # 5.7 预测测试集
    # ==========================

    print(
        "\nV5 improved V4!",
        flush=True
    )

    print(
        "Predicting test data...",
        flush=True
    )

    test = np.load(P / "test_x.npy")

    assert test.shape == (3389, 168, 6)

    test_predictions = []

    for start in range(0, len(test), 128):

        batch = test[start:start+128]

        # 每个样本仅使用自身的数据
        f = features(batch, 3)

        f = f.reshape(-1, 373)

        # 使用训练集标准化参数
        f = scaler.transform(f)

        pred = model.predict(f)

        pred = pred * y_std + y_mean

        test_predictions.append(
            pred.reshape(len(batch), 96)
        )

    pred = np.concatenate(
        test_predictions
    )

    assert pred.shape == (3389, 96)

    assert np.isfinite(pred).all()

    # ==========================
    # 5.8 保存新版预测结果
    # ==========================

    template = pd.read_csv(
        P / "sample_submission.csv"
    )

    assert list(template.columns) == (
        ["sample_id"]
        + [f"y_step_{i}" for i in range(1, 97)]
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

        P / "submission_mlp_v5.csv",

        index=False,

        encoding="utf-8",

        float_format="%.6f"
    )

    check = pd.read_csv(
        P / "submission_mlp_v5.csv"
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
        "Saved: submission_mlp_v5.csv",
        flush=True
    )


if __name__ == "__main__":

    run()
