# -*- coding: utf-8 -*-
# =====================================================
# Titanic 逻辑回归作业：数据清洗 + 手写BGD/SGD/Mini-batch GD
# 用法：把本文件和三个数据文件放在同一文件夹，直接运行即可
# 依赖：pip install pandas numpy matplotlib
# =====================================================

# %% 步骤0：导入库、读数据
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Arial Unicode MS"]  # 中文显示
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = "."   # 数据所在文件夹，按需修改
train_raw = pd.read_csv(f"{DATA_DIR}/titanic_student_train_polluted.csv")
test_raw = pd.read_csv(f"{DATA_DIR}/titanic_student_test_polluted.csv")
print(train_raw.shape, test_raw.shape)          # (445, 9) (446, 8)

# %% 步骤1：数据清洗（所有"统计量"都只从训练集算，再用到测试集，防止数据泄露）
def clean_basic(df):
    """第一遍清洗：统一格式 + 把非法值变成NaN（缺失），还不填补"""
    df = df.copy()

    # --- Pclass：'First'/'Third' 转数字；0、4 不是合法舱位 -> NaN
    df["Pclass"] = df["Pclass"].astype(str).str.strip().replace({"First": "1", "Second": "2", "Third": "3"})
    df["Pclass"] = pd.to_numeric(df["Pclass"], errors="coerce")
    df.loc[~df["Pclass"].isin([1, 2, 3]), "Pclass"] = np.nan

    # --- Sex：去空格、转小写、统一写法 -> 1=男 0=女
    s = df["Sex"].astype(str).str.strip().str.lower()
    s = s.replace({"man": "male", "m": "male", "woman": "female", "f": "female"})
    df["Sex"] = s.map({"male": 1, "female": 0})

    # --- Embarked：去空格、转大写、全称->字母；'X'等非法值 -> NaN
    e = df["Embarked"].astype("string").str.strip().str.upper()
    e = e.replace({"SOUTHAMPTON": "S", "CHERBOURG": "C", "QUEENSTOWN": "Q"})
    df["Embarked"] = e.where(e.isin(["S", "C", "Q"]), np.nan)

    # --- Age：<=0 或 >100 不合理 -> NaN
    df.loc[(df["Age"] <= 0) | (df["Age"] > 100), "Age"] = np.nan

    # --- Fare：负数、9999 -> NaN（0元票真实存在，保留；512.3是真实最高票价，保留）
    df.loc[(df["Fare"] < 0) | (df["Fare"] > 600), "Fare"] = np.nan

    # --- SibSp / Parch：负数、99、20 等超出常识范围 -> NaN（真实数据最大 SibSp=8, Parch=6）
    df.loc[(df["SibSp"] < 0) | (df["SibSp"] > 8), "SibSp"] = np.nan
    df.loc[(df["Parch"] < 0) | (df["Parch"] > 6), "Parch"] = np.nan

    # --- Cabin：缺失太多(约78%)，不填补，改造成"是否有船舱记录"
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    return df.drop(columns=["Cabin"])


train = clean_basic(train_raw)
test = clean_basic(test_raw)
print("清洗后缺失值（训练集）：\n", train.isna().sum())

# %% 步骤2：缺失值填补（统计量来自训练集）
# 说明：445+446=891，正好是完整Titanic，所以没有被"复制"的行；
#       表中的重复行是真实乘客（没有姓名列时难免相同），不要去重，测试集也必须保留446行。
fill = {}
fill["embarked_mode"] = train["Embarked"].mode()[0]
fill["sibsp_median"] = train["SibSp"].median()
fill["parch_median"] = train["Parch"].median()
fill["age_by_group"] = train.groupby(["Pclass", "Sex"])["Age"].median()   # 按舱位+性别分组的年龄中位数
fill["age_all"] = train["Age"].median()
fill["fare_by_class"] = train.groupby("Pclass")["Fare"].median()          # 按舱位的票价中位数
fill["fare_all"] = train["Fare"].median()
fill["class_median_fare"] = train.groupby("Pclass")["Fare"].median()      # 用来反推缺失的舱位


def impute(df):
    df = df.copy()
    df["Embarked"] = df["Embarked"].fillna(fill["embarked_mode"])
    df["SibSp"] = df["SibSp"].fillna(fill["sibsp_median"])
    df["Parch"] = df["Parch"].fillna(fill["parch_median"])

    # Pclass 缺失：看票价最接近哪个舱位的中位数票价（Fare也缺就用众数3）
    def guess_class(row):
        if pd.isna(row["Fare"]):
            return 3
        return (fill["class_median_fare"] - row["Fare"]).abs().idxmin()
    m = df["Pclass"].isna()
    if m.any():
        df.loc[m, "Pclass"] = df[m].apply(guess_class, axis=1)

    # Age：先用(舱位,性别)分组中位数，没有就用总体中位数；记录"年龄是否缺失"也是一个有用信息
    df["AgeMissing"] = df["Age"].isna().astype(int)
    def fill_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        return fill["age_by_group"].get((row["Pclass"], row["Sex"]), fill["age_all"])
    df["Age"] = df.apply(fill_age, axis=1)

    # Fare：用舱位中位数
    mf = df["Fare"].isna()
    df.loc[mf, "Fare"] = df.loc[mf, "Pclass"].map(fill["fare_by_class"]).fillna(fill["fare_all"])
    return df


train = impute(train)
test = impute(test)
assert train.drop(columns=["Survived"]).isna().sum().sum() == 0 and test.isna().sum().sum() == 0

# %% 步骤3：特征工程
def add_features(df):
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1           # 家庭人数
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)        # 是否独自一人
    df["FareLog"] = np.log1p(df["Fare"])                       # 票价右偏很厉害，取对数
    df["IsChild"] = (df["Age"] < 12).astype(int)               # 儿童（"妇女儿童优先"）
    # 类别变量 one-hot（Pclass、Embarked 不是"大小关系"，所以独热）
    for c in [1, 2, 3]:
        df[f"Pclass_{c}"] = (df["Pclass"] == c).astype(int)
    for p in ["S", "C", "Q"]:
        df[f"Embarked_{p}"] = (df["Embarked"] == p).astype(int)
    return df


train = add_features(train)
test = add_features(test)

# %% 步骤4：标准化（梯度下降对量纲很敏感，必须做）+ 保存处理后的表格
num_cols = ["Age", "FareLog", "FamilySize", "SibSp", "Parch"]
mu = train[num_cols].mean()
sd = train[num_cols].std()

def finalize(df):
    out = df.copy()
    out[num_cols] = (out[num_cols] - mu) / sd                   # 用训练集的均值/标准差
    return out

feature_cols = ["Pclass_1", "Pclass_2", "Pclass_3", "Sex", "Age", "SibSp", "Parch", "FareLog",
                "HasCabin", "AgeMissing", "FamilySize", "IsAlone", "IsChild",
                "Embarked_S", "Embarked_C", "Embarked_Q"]

train_final = finalize(train)
test_final = finalize(test)

# 保存：第一列为标签，一行一位乘客，一列一个特征（与原csv格式一致）
train_final[["Survived"] + feature_cols].to_csv("train_processed.csv", index=False)
test_final[feature_cols].to_csv("test_processed.csv", index=False)

# 同时保存一份"可读版"清洗表（保持原始9列格式，只是值被清洗干净）
readable = train[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "HasCabin"]].copy()
readable["Sex"] = readable["Sex"].map({1: "male", 0: "female"})
readable.to_csv("train_cleaned_readable.csv", index=False)

# %% 步骤5：从零实现逻辑回归（三种梯度下降）
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def loss_fn(X, y, w, lam=0.0):
    """交叉熵损失 + L2正则（不惩罚偏置w[0]）"""
    p = sigmoid(X @ w)
    eps = 1e-12
    ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return ce + lam / 2 * np.sum(w[1:] ** 2) / len(y)

def grad_fn(X, y, w, lam=0.0, m_total=None):
    """梯度：X^T (sigmoid(Xw) - y) / 批大小  (+ L2项)
    注意：L2项要除以"整个训练集大小"m_total，而不是当前批大小，否则SGD(批大小=1)的正则会被放大几百倍"""
    m_total = m_total or len(y)
    g = X.T @ (sigmoid(X @ w) - y) / len(y)
    reg = lam * np.r_[0.0, w[1:]] / m_total
    return g + reg

def train_lr(X, y, mode="bgd", lr=0.1, epochs=200, batch_size=32, lam=0.0, seed=0):
    """
    mode = 'bgd'   批量：每次用全部样本算梯度，一个epoch更新1次
           'sgd'   随机：每次用1个样本，一个epoch更新m次
           'mini'  小批量：每次用batch_size个样本，一个epoch更新 m/batch_size 次
    返回：权重、每个epoch结束时在全训练集上的loss、累计耗时
    """
    rng = np.random.default_rng(seed)
    m, n = X.shape
    w = np.zeros(n)
    losses, times = [loss_fn(X, y, w, lam)], [0.0]
    t0 = time.time()
    for ep in range(epochs):
        if mode == "bgd":
            w -= lr * grad_fn(X, y, w, lam)
        else:
            idx = rng.permutation(m)                    # 每个epoch打乱顺序
            bs = 1 if mode == "sgd" else batch_size
            for s in range(0, m, bs):
                b = idx[s:s + bs]
                w -= lr * grad_fn(X[b], y[b], w, lam, m_total=m)
        losses.append(loss_fn(X, y, w, lam))
        times.append(time.time() - t0)
    return w, np.array(losses), np.array(times)

def predict(X, w, thr=0.5):
    return (sigmoid(X @ w) >= thr).astype(int)

def add_bias(X):
    return np.c_[np.ones(len(X)), X]

# %% 步骤6：划分验证集，比较三种方法
X_all = add_bias(train_final[feature_cols].values.astype(float))
y_all = train_final["Survived"].values.astype(float)

rng = np.random.default_rng(42)
perm = rng.permutation(len(y_all))
n_val = int(0.2 * len(y_all))
val_idx, tr_idx = perm[:n_val], perm[n_val:]
X_tr, y_tr, X_val, y_val = X_all[tr_idx], y_all[tr_idx], X_all[val_idx], y_all[val_idx]

configs = {
    "BGD":        dict(mode="bgd",  lr=0.5,  epochs=300),
    "SGD":        dict(mode="sgd",  lr=0.01, epochs=60),
    "Mini-batch": dict(mode="mini", lr=0.1,  epochs=150, batch_size=32),
}
results = {}
for name, cfg in configs.items():
    w, losses, times = train_lr(X_tr, y_tr, lam=1.0, **cfg)
    acc_tr = (predict(X_tr, w) == y_tr).mean()
    acc_val = (predict(X_val, w) == y_val).mean()
    results[name] = (w, losses, times)
    print(f"{name:10s} 最终loss={losses[-1]:.4f}  训练准确率={acc_tr:.4f}  验证准确率={acc_val:.4f}")

# %% 步骤7：画loss曲线（评分点3）
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
colors = {"BGD": "tab:blue", "SGD": "tab:red", "Mini-batch": "tab:green"}
for name, (w, losses, times) in results.items():
    axes[0].plot(losses, label=name, color=colors[name])
    axes[1].plot(times, losses, label=name, color=colors[name])
    axes[2].plot(losses, label=name, color=colors[name])
axes[0].set(title="Loss vs Epoch", xlabel="Epoch（遍历一遍训练集）", ylabel="Loss")
axes[1].set(title="Loss vs 运行时间", xlabel="时间 (秒)", ylabel="Loss")
axes[2].set(title="Loss vs Epoch（前30轮放大）", xlabel="Epoch", ylabel="Loss", xlim=(0, 30))
for a in axes:
    a.grid(alpha=0.3); a.legend()
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=150)
plt.show()

# %% 步骤8：用全部训练集重新训练 -> 预测测试集 -> 生成提交文件
# 选验证集上最好的那种方法（也可以三种各提交一次，正好3次机会）
X_train_full = X_all
X_test = add_bias(test_final[feature_cols].values.astype(float))

best_name = max(results, key=lambda k: (predict(X_val, results[k][0]) == y_val).mean())
print("选用方法：", best_name)
w_full, _, _ = train_lr(X_train_full, y_all, lam=1.0, **configs[best_name])
pred = predict(X_test, w_full)

with open("submit.txt", "w") as f:               # 与 submit_sample.txt 一致：446行，每行一个0/1
    f.write("\n".join(map(str, pred)) + "\n")
print("预测存活比例：", pred.mean(), " 行数：", len(pred))

# 想用另外两次机会：把 best_name 分别换成 "BGD" / "SGD" / "Mini-batch" 再生成 submit_bgd.txt 等即可

# %% 步骤9（可选）：和sklearn对照，检查自己实现有没有问题
try:
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr[:, 1:], y_tr)
    print("sklearn 验证准确率：", clf.score(X_val[:, 1:], y_val))
except ImportError:
    pass
