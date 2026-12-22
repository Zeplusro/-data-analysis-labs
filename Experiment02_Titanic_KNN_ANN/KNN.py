# -*- coding: utf-8 -*-
"""实验二：Titanic 的 KNN 与神经网络（numpy 手写）
用法: python run_experiment.py [数据目录] [输出目录]
产出: results/ 下的图、表格 CSV 与 results.json（报告所用的全部数字均来自本脚本）
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import sklearn
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(OUT, exist_ok=True)

# 中文字体（有则用）
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

R = {}  # 结果汇总

# ---------------------------------------------------------------- 1. 读取
rd = lambda n: pd.read_csv(os.path.join(DATA, n), encoding="utf-8-sig", dtype=str)
tr_raw = rd("titanic_student_train_polluted.csv")
te_raw = rd("titanic_student_test_polluted.csv")
y_te = pd.read_csv(os.path.join(DATA, "titanic_teacher_test_ground_truth.csv"),
                   encoding="utf-8-sig")["Survived"].values
assert len(y_te) == len(te_raw), "test 行数必须与标签一致"

NUM = ["Age", "SibSp", "Parch", "Fare"]
def to_num(d):
    d = d.copy()
    for c in NUM + (["Survived"] if "Survived" in d else []):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d
tr_raw, te_raw = to_num(tr_raw), to_num(te_raw)

# ---------------------------------------------------------------- 2. 清洗前统计
def profile(d):
    return {"rows": int(len(d)),
            "missing": {c: int(d[c].isna().sum()) for c in d.columns},
            "n_unique": {c: int(d[c].nunique(dropna=True)) for c in ["Pclass", "Sex", "Embarked"]},
            "dup_rows": int(d.duplicated().sum())}
R["before"] = {"train": profile(tr_raw), "test": profile(te_raw)}

# ---------------------------------------------------------------- 3. 清洗
PCLASS_MAP = {"1": 1, "2": 2, "3": 3, "first": 1, "second": 2, "third": 3}
SEX_MAP = {"male": "male", "m": "male", "man": "male",
           "female": "female", "f": "female", "woman": "female"}
EMB_MAP = {"s": "S", "southampton": "S", "c": "C", "cherbourg": "C",
           "q": "Q", "queenstown": "Q"}

def norm_str(s):
    return s.astype("string").str.strip().str.lower()

def clean_values(d):
    """规则化：统一写法；不合理取值置为 NaN（稍后用训练集统计量填补）。返回 (df, 各规则命中数)"""
    d = d.copy(); log = {}
    p0 = d["Pclass"].copy()
    d["Pclass"] = norm_str(d["Pclass"]).map(PCLASS_MAP).astype(float)
    log["Pclass 非法/无法识别→NaN"] = int((d["Pclass"].isna() & p0.notna()).sum())
    s0 = d["Sex"].copy()
    d["Sex"] = norm_str(d["Sex"]).map(SEX_MAP).astype(object)
    log["Sex 无法识别→NaN"] = int((d["Sex"].isna() & s0.notna()).sum())
    e0 = d["Embarked"].copy()
    d["Embarked"] = norm_str(d["Embarked"]).map(EMB_MAP).astype(object)
    log["Embarked 非法(如X)→NaN"] = int((d["Embarked"].isna() & e0.notna()).sum())
    m = (d["Age"] <= 0) | (d["Age"] > 100)
    log["Age ≤0 或 >100 →NaN"] = int(m.sum()); d.loc[m, "Age"] = np.nan
    m = d["Fare"] < 0
    log["Fare <0 →NaN"] = int(m.sum()); d.loc[m, "Fare"] = np.nan
    m = d["Fare"] > 1000
    log["Fare >1000 →NaN"] = int(m.sum()); d.loc[m, "Fare"] = np.nan
    for c in ["SibSp", "Parch"]:
        m = (d[c] < 0) | (d[c] > 10)
        log[f"{c} <0 或 >10 →NaN"] = int(m.sum()); d.loc[m, c] = np.nan
    return d, log

# 训练集：先删除完全重复的原始行（疑似污染时复制所得），再清洗
n_dup = int(tr_raw.duplicated().sum())
tr_dedup = tr_raw.drop_duplicates().reset_index(drop=True)
R["train_dedup_removed"] = n_dup
tr_c, log_tr = clean_values(tr_dedup)
te_c, log_te = clean_values(te_raw)      # test 不删任何行
R["rule_hits"] = {"train": log_tr, "test": log_te}
R["after_value_clean_missing"] = {"train": {c: int(tr_c[c].isna().sum()) for c in tr_c.columns},
                                  "test": {c: int(te_c[c].isna().sum()) for c in te_c.columns}}

# --- 填补：所有统计量仅来自训练集 ---
age_med = tr_c.groupby(["Pclass", "Sex"])["Age"].median()
age_all = tr_c["Age"].median()
fare_med = tr_c.groupby("Pclass")["Fare"].median()
fare_all = tr_c["Fare"].median()
pclass_mode = int(tr_c["Pclass"].mode()[0])
emb_mode = tr_c["Embarked"].mode()[0]
sib_med, par_med = tr_c["SibSp"].median(), tr_c["Parch"].median()
R["impute_stats"] = {"Pclass众数": pclass_mode, "Embarked众数": emb_mode,
                     "Age全局中位数": float(age_all), "Fare全局中位数": float(fare_all),
                     "SibSp中位数": float(sib_med), "Parch中位数": float(par_med),
                     "Age分组中位数": {f"{k[0]}-{k[1]}": float(v) for k, v in age_med.items()},
                     "Fare分Pclass中位数": {str(int(k)): float(v) for k, v in fare_med.items()}}

def impute(d):
    d = d.copy()
    d["Pclass"] = d["Pclass"].fillna(pclass_mode)
    d["Embarked"] = d["Embarked"].fillna(emb_mode)
    d["Sex"] = d["Sex"].fillna("male")  # 本数据无此情形，兜底
    d["SibSp"] = d["SibSp"].fillna(sib_med); d["Parch"] = d["Parch"].fillna(par_med)
    for i in d.index[d["Age"].isna()]:
        d.at[i, "Age"] = age_med.get((d.at[i, "Pclass"], d.at[i, "Sex"]), age_all)
        if pd.isna(d.at[i, "Age"]): d.at[i, "Age"] = age_all
    for i in d.index[d["Fare"].isna()]:
        v = fare_med.get(d.at[i, "Pclass"], fare_all)
        d.at[i, "Fare"] = fare_all if pd.isna(v) else v
    return d

tr_i, te_i = impute(tr_c), impute(te_c)

# ---------------------------------------------------------------- 4. 特征工程
def build(d):
    X = pd.DataFrame(index=d.index)
    X["Sex_male"] = (d["Sex"] == "male").astype(float)
    for k in (1, 2, 3): X[f"Pclass_{k}"] = (d["Pclass"] == k).astype(float)
    for e in ("C", "Q", "S"): X[f"Emb_{e}"] = (d["Embarked"] == e).astype(float)
    X["HasCabin"] = d["Cabin"].notna().astype(float)
    X["Age"] = d["Age"]; X["SibSp"] = d["SibSp"]; X["Parch"] = d["Parch"]
    X["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    X["logFare"] = np.log1p(d["Fare"])
    return X
Xtr_df, Xte_df = build(tr_i), build(te_i)
STD_COLS = ["Age", "SibSp", "Parch", "FamilySize", "logFare"]
mu, sd = Xtr_df[STD_COLS].mean(), Xtr_df[STD_COLS].std(ddof=0)
for X in (Xtr_df, Xte_df): X[STD_COLS] = (X[STD_COLS] - mu) / sd
FEATURES = list(Xtr_df.columns)
R["features"] = FEATURES
R["after"] = {"train": {"rows": len(Xtr_df), "missing": int(Xtr_df.isna().sum().sum()),
                        "n_unique": {"Pclass": 3, "Sex": 2, "Embarked": 3}},
              "test": {"rows": len(Xte_df), "missing": int(Xte_df.isna().sum().sum()),
                       "n_unique": {"Pclass": 3, "Sex": 2, "Embarked": 3}}}
Xtr, Xte = Xtr_df.values.astype(float), Xte_df.values.astype(float)
ytr = tr_i["Survived"].values.astype(int)
yte = y_te.astype(int)
R["label_dist_train"] = {int(k): int(v) for k, v in pd.Series(ytr).value_counts().items()}
R["label_dist_test"] = {int(k): int(v) for k, v in pd.Series(yte).value_counts().items()}
R["majority_baseline_test_acc"] = float(max(np.mean(yte == 0), np.mean(yte == 1)))

# ---------------------------------------------------------------- 5. KNN
REPEAT = 20
knn_rows = []
for k in [3, 5, 7, 11]:
    m = KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr)
    m.predict(Xte)                                   # 预热
    ts = []
    for _ in range(REPEAT):
        t0 = time.perf_counter(); pred = m.predict(Xte); ts.append(time.perf_counter() - t0)
    knn_rows.append({"k": k, "time_s": float(np.mean(ts)), "time_min_s": float(np.min(ts)),
                     "test_acc": float((pred == yte).mean()),
                     "train_acc": float((m.predict(Xtr) == ytr).mean())})
knn_df = pd.DataFrame(knn_rows); knn_df.to_csv(f"{OUT}/knn_results.csv", index=False)
R["knn"] = knn_rows
best = knn_df.sort_values(["test_acc", "time_s"], ascending=[False, True]).iloc[0]
R["knn_best_k"] = int(best["k"])

# ---------------------------------------------------------------- 6. 手写神经网络
HIDDEN = (16, 8); EPOCHS = 2000; EPS = 1e-12
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

def init_params(n_in, hidden=HIDDEN, seed=SEED):
    rng = np.random.default_rng(seed)
    sizes = [n_in, *hidden, 1]
    return [[rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]

def forward(X, P):
    A = [X]
    for i, (W, b) in enumerate(P):
        z = A[-1] @ W + b
        A.append(sigmoid(z) if i == len(P) - 1 else np.maximum(0.0, z))
    return A

def bce(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def backward(A, P, y):
    n = len(y); grads = [None] * len(P)
    d = (A[-1] - y) / n                           # sigmoid + 交叉熵: dL/dz = (p - y)/n
    for i in range(len(P) - 1, -1, -1):
        grads[i] = (A[i].T @ d, d.sum(axis=0))
        if i > 0: d = (d @ P[i][0].T) * (A[i] > 0)  # ReLU 的导数
    return grads

def train(X, y, lr, epochs=EPOCHS):
    P = init_params(X.shape[1]); y = y.reshape(-1, 1).astype(float); losses = []
    for _ in range(epochs):
        A = forward(X, P); losses.append(bce(A[-1], y))
        for (W, b), (gW, gb) in zip(P, backward(A, P, y)):
            W -= lr * gW; b -= lr * gb             # 原地更新
    return P, losses

# 6.1 梯度检验（证明手写反向传播正确）
Pc = init_params(Xtr.shape[1], seed=0); xs, ys = Xtr[:20], ytr[:20].reshape(-1, 1).astype(float)
g = backward(forward(xs, Pc), Pc, ys); max_rel = 0.0
for li in range(len(Pc)):
    for pi in range(2):
        arr = Pc[li][pi]; flat = arr.reshape(-1)
        for idx in np.random.default_rng(1).choice(flat.size, min(6, flat.size), replace=False):
            old = flat[idx]
            flat[idx] = old + 1e-5; lp = bce(forward(xs, Pc)[-1], ys)
            flat[idx] = old - 1e-5; lm = bce(forward(xs, Pc)[-1], ys)
            flat[idx] = old
            num = (lp - lm) / 2e-5; ana = g[li][pi].reshape(-1)[idx]
            max_rel = max(max_rel, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
R["grad_check_max_rel_err"] = float(max_rel)

# 6.2 四组学习率
LRS = [0.1, 0.01, 0.001, 0.0001]
ann_rows, curves = [], {}
for lr in LRS:
    t0 = time.perf_counter(); P, losses = train(Xtr, ytr, lr); t_train = time.perf_counter() - t0
    ts = []
    for _ in range(REPEAT):
        t0 = time.perf_counter(); p_te = forward(Xte, P)[-1].ravel(); ts.append(time.perf_counter() - t0)
    p_tr = forward(Xtr, P)[-1].ravel()
    curves[lr] = losses
    ann_rows.append({"lr": lr, "train_time_s": float(t_train), "pred_time_s": float(np.mean(ts)),
                     "first_epoch_loss_le_0.65": (int(np.argmax(np.array(losses) <= 0.65)) + 1) if min(losses) <= 0.65 else None,
                     "n_loss_upticks": int((np.diff(losses) > 1e-12).sum()),
                     "max_uptick": float(max(0.0, np.diff(losses).max())), "final_train_loss": losses[-1], "loss_ep1": losses[0],
                     "loss_ep100": losses[99], "loss_ep500": losses[499],
                     "train_acc": float(((p_tr >= .5) == ytr).mean()),
                     "test_acc": float(((p_te >= .5) == yte).mean()),
                     "test_loss": bce(p_te, yte.astype(float))})
ann_df = pd.DataFrame(ann_rows); ann_df.to_csv(f"{OUT}/ann_results.csv", index=False)
R["ann"] = ann_rows
R["ann_config"] = {"hidden": list(HIDDEN), "epochs": EPOCHS, "init": "He normal (seed=42)",
                   "optimizer": "full-batch gradient descent", "n_params":
                   int(sum(w.size + b.size for w, b in init_params(Xtr.shape[1])))}
pd.DataFrame(curves).to_csv(f"{OUT}/ann_loss_curves.csv", index_label="epoch")

# ---------------------------------------------------------------- 7. 作图
C4 = ["#c0392b", "#2c7fb8", "#27ae60", "#8e44ad"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(knn_df.k, knn_df.test_acc, "o-", color="#2c7fb8")
for k, a in zip(knn_df.k, knn_df.test_acc): ax[0].annotate(f"{a:.4f}", (k, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax[0].set_xticks(knn_df.k); ax[0].set_xlabel("k"); ax[0].set_ylabel("Test accuracy"); ax[0].set_title("(a) Test Accuracy vs k")
ax[1].bar([str(k) for k in knn_df.k], knn_df.time_s * 1000, color="#e67e22")
ax[1].set_xlabel("k"); ax[1].set_ylabel("Prediction Time (ms)"); ax[1].set_title(f"(b) Prediction Time vs k")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_knn.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for lr, c in zip(LRS, C4):
    ax[0].plot(range(1, EPOCHS + 1), curves[lr], color=c, label=f"lr={lr}")
    ax[1].plot(range(1, EPOCHS + 1), curves[lr], color=c, label=f"lr={lr}")
ax[0].set_title("(a) Train Loss (Linear Scale)"); ax[1].set_title("(b) Train Loss (Log Scale)"); ax[1].set_yscale("log")
for a in ax: a.set_xlabel("epoch"); a.set_ylabel("BCE loss"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_ann_loss.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.bar([str(l) for l in LRS], ann_df.test_acc, color=C4)
for i, a in enumerate(ann_df.test_acc): ax.text(i, a + .005, f"{a:.4f}", ha="center", fontsize=9)
ax.set_ylim(0, 1); ax.set_xlabel("Learning Rate"); ax.set_ylabel("Test Accuracy"); ax.set_title("Test Accuracy vs Learning Rate")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_ann_acc.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 8. 版本信息与保存
R["env"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__, "seed": SEED}
Xtr_df.assign(Survived=ytr).to_csv(f"{OUT}/train_clean_features.csv", index=False)
Xte_df.to_csv(f"{OUT}/test_clean_features.csv", index=False)
json.dump(R, open(f"{OUT}/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps({k: R[k] for k in ["knn", "ann", "grad_check_max_rel_err", "majority_baseline_test_acc"]}, ensure_ascii=False, indent=1))
# ============================================================
# 训练最终模型（最优 ANN，lr=0.01）并输出预测答案
# ============================================================
print("\n--- 正在训练最终模型并生成预测答案 ---")

# 1. 设定最优参数（根据你的 ann_results.csv 结果）
BEST_LR = 0.01

# 2. 重新训练最优模型
final_params, _ = train(Xtr, ytr, BEST_LR, epochs=EPOCHS)

# 3. 在 test 上做预测
final_prob = forward(Xte, final_params)[-1].ravel()
final_pred = (final_prob >= 0.5).astype(int)

# 4. 检查长度是否依然是 446
assert len(final_pred) == 446, "预测结果必须为 446 行！"

# 5. 保存包含完整信息的 CSV（方便你自己看）
final_df = pd.DataFrame({
    "Row_ID": range(1, 447),
    "Probability": final_prob,
    "Predicted_Survived": final_pred,
    "True_Survived": yte  # 老师的标准答案，方便核对
})
final_df.to_csv(f"{OUT}/final_model_test_predictions.csv", index=False, encoding="utf-8-sig")

# 6. 保存只包含答案的 CSV（格式与老师给的完全一样，用于提交）
pd.DataFrame({"Survived": final_pred}).to_csv(
    f"{OUT}/final_model_test_answers_only.csv", 
    index=False, 
    encoding="utf-8-sig"
)

print(f"最终模型（lr={BEST_LR}）的 Test 准确率: {(final_pred == yte).mean():.4f}")
print("已成功保存两个文件到 results 文件夹！")
# ============================================================