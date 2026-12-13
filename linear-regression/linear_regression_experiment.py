# -*- coding: utf-8 -*-
"""
线性回归分析实验（基于 PyTorch 实现）
====================================
课程：深度学习理论与实践
数据集：Advertising（ISL 经典数据集，已下载至本地 Advertising.csv）
       字段：TV, radio, newspaper（广告投入，单位：千美元） -> sales（销量，单位：千件）
实现方法：
   1) 一元线性回归        Sales ~ TV
   2) 多元线性回归(OLS)   Sales ~ TV + radio + newspaper
   3) 岭回归(Ridge, L2)   在多元线性回归基础上加入 L2 正则
   4) LASSO回归(L1)        在多元线性回归基础上加入 L1 正则
   5) 不同损失函数对比     MSE 损失 vs MAE 损失（多元线性回归）
对比指标：MSE / RMSE / MAE / R²
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无图形界面环境下保存图片
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
# 注册中文字体，避免标签显示为方框
for _fp in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
    if os.path.exists(_fp):
        _fm.fontManager.addfont(_fp)
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
        break
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------- 全局配置 -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cpu")
DATA_PATH = "Advertising.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


# =====================================================================
# 1. 数据加载与预处理
# =====================================================================
def load_data():
    """加载 Advertising 数据集并打印基本信息。"""
    df = pd.read_csv(DATA_PATH, index_col=0)
    print("=" * 60)
    print("数据集预览（前 5 行）：")
    print(df.head())
    print("\n数据维度：", df.shape)
    print("描述性统计：")
    print(df.describe().round(2))
    print("=" * 60)
    return df


def make_tensors(X, y):
    """numpy -> torch 张量。"""
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE).view(-1, 1)
    return Xt, yt


def train_test_split(X, y, test_ratio=0.2, seed=SEED):
    """简单的可复现划分。"""
    rng = np.random.RandomState(seed)
    n = len(X)
    idx = rng.permutation(n)
    k = int(n * (1 - test_ratio))
    tr, te = idx[:k], idx[k:]
    return X[tr], X[te], y[tr], y[te]


def standardize(Xtr, Xte):
    """对特征做 Z-score 标准化（仅在训练集上拟合均值/标准差）。"""
    mu = Xtr.mean(axis=0)
    sigma = Xtr.std(axis=0) + 1e-8
    return (Xtr - mu) / sigma, (Xte - mu) / sigma


# =====================================================================
# 2. 评估指标
# =====================================================================
def metrics(y_true, y_pred):
    """返回 MSE / RMSE / MAE / R²。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    e = y_true - y_pred
    mse = float(np.mean(e ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(e)))
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


# =====================================================================
# 3. 线性回归模型（PyTorch）
# =====================================================================
class LinearRegressor(nn.Module):
    """
    通用线性回归模型。
    in_features : 输入特征维度
    reg_type    : 'none' | 'l2' | 'l1'  正则化方式
    reg_lambda  : 正则化系数
    loss_type   : 'mse' | 'mae'  损失函数
    """

    def __init__(self, in_features, reg_type="none", reg_lambda=0.0, loss_type="mse"):
        super().__init__()
        self.linear = nn.Linear(in_features, 1, bias=True)
        self.reg_type = reg_type
        self.reg_lambda = reg_lambda
        self.loss_type = loss_type
        # 用 Kaiming 初始化让初始权重不为 0
        nn.init.normal_(self.linear.weight, 0.0, 0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.linear(x)

    def compute_loss(self, y_pred, y_true):
        # 基础损失
        if self.loss_type == "mse":
            base = nn.functional.mse_loss(y_pred, y_true)
        elif self.loss_type == "mae":
            base = torch.mean(torch.abs(y_pred - y_true))
        else:
            raise ValueError("loss_type must be 'mse' or 'mae'")
        # 正则项（仅对权重 w 施加，不惩罚偏置 b）
        w = self.linear.weight
        if self.reg_type == "l2":
            reg = self.reg_lambda * torch.sum(w ** 2)
        elif self.reg_type == "l1":
            reg = self.reg_lambda * torch.sum(torch.abs(w))
        else:
            reg = 0.0
        return base + reg


def train_model(model, Xtr, ytr, Xte, yte, epochs=2000, lr=0.01,
                batch_size=None, verbose=True):
    """训练模型，返回 (训练历史 loss 列表, 测试集预测, 拟合的系数)。"""
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    Xtr_t, ytr_t = make_tensors(Xtr, ytr)
    Xte_t, yte_t = make_tensors(Xte, yte)

    n = len(Xtr_t)
    bs = batch_size if batch_size else n  # 默认全批量
    history = []

    for epoch in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            optimizer.zero_grad()
            loss = model.compute_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
        # 记录每轮在全量训练集上的 loss
        with torch.no_grad():
            tr_loss = model.compute_loss(model(Xtr_t), ytr_t).item()
        history.append(tr_loss)
        if verbose and (epoch + 1) % 500 == 0:
            print(f"  epoch {epoch+1:5d} | train loss = {tr_loss:.4f}")

    with torch.no_grad():
        yte_pred = model(Xte_t).cpu().numpy().ravel()
    return history, yte_pred, model.linear.weight.detach().cpu().numpy().ravel()


# =====================================================================
# 4. 主实验流程
# =====================================================================
def main():
    df = load_data()
    features_all = ["TV", "radio", "newspaper"]
    target = "sales"

    results = {}      # 方法名 -> 指标
    coeffs = {}       # 方法名 -> 系数向量（用于系数对比图）
    loss_curves = {}  # 方法名 -> loss 历史

    # ---------- 4.1 一元线性回归：Sales ~ TV ----------
    print("\n[1/5] 一元线性回归  Sales ~ TV")
    X1 = df[["TV"]].values
    y = df[target].values
    X1tr, X1te, ytr, yte = train_test_split(X1, y)
    X1tr_s, X1te_s = standardize(X1tr, X1te)
    model1 = LinearRegressor(in_features=1)
    hist1, pred1, w1 = train_model(model1, X1tr_s, ytr, X1te_s, yte,
                                   epochs=2000, lr=0.05)
    results["一元线性回归 (TV)"] = metrics(yte, pred1)
    loss_curves["一元线性回归"] = hist1
    # 记录未标准化前的可解释系数（反标准化）
    sigma_tv = X1tr.std() + 1e-8
    mu_tv = X1tr.mean()
    beta1 = w1[0] / sigma_tv
    intercept1 = model1.linear.bias.item() - w1[0] * mu_tv / sigma_tv
    coeffs["一元"] = {"intercept": intercept1, "TV": beta1}

    # ---------- 4.2 多元线性回归(OLS)：Sales ~ TV+radio+newspaper ----------
    print("\n[2/5] 多元线性回归(OLS)  Sales ~ TV+radio+newspaper")
    X3 = df[features_all].values
    X3tr, X3te, y3tr, y3te = train_test_split(X3, y)
    X3tr_s, X3te_s = standardize(X3tr, X3te)
    model2 = LinearRegressor(in_features=3, reg_type="none")
    hist2, pred2, w2 = train_model(model2, X3tr_s, y3tr, X3te_s, y3te,
                                   epochs=2000, lr=0.05)
    results["多元线性回归(OLS)"] = metrics(y3te, pred2)
    loss_curves["多元线性回归(OLS)"] = hist2
    # 反标准化系数
    sigma3 = X3tr.std(axis=0) + 1e-8
    mu3 = X3tr.mean(axis=0)
    beta3 = w2 / sigma3
    intercept3 = model2.linear.bias.item() - np.dot(w2, mu3 / sigma3)
    coeffs["OLS"] = {"intercept": intercept3,
                     "TV": beta3[0], "radio": beta3[1], "newspaper": beta3[2]}

    # ---------- 4.3 岭回归(Ridge, L2) ----------
    print("\n[3/5] 岭回归(Ridge, L2)  lambda=0.1")
    model3 = LinearRegressor(in_features=3, reg_type="l2", reg_lambda=0.1)
    hist3, pred3, w3 = train_model(model3, X3tr_s, y3tr, X3te_s, y3te,
                                   epochs=2000, lr=0.05)
    results["岭回归(Ridge)"] = metrics(y3te, pred3)
    loss_curves["岭回归(Ridge)"] = hist3
    beta_r = w3 / sigma3
    intercept_r = model3.linear.bias.item() - np.dot(w3, mu3 / sigma3)
    coeffs["Ridge"] = {"intercept": intercept_r,
                       "TV": beta_r[0], "radio": beta_r[1], "newspaper": beta_r[2]}

    # ---------- 4.4 LASSO回归(L1) ----------
    print("\n[4/5] LASSO回归(L1)  lambda=0.01")
    model4 = LinearRegressor(in_features=3, reg_type="l1", reg_lambda=0.01)
    hist4, pred4, w4 = train_model(model4, X3tr_s, y3tr, X3te_s, y3te,
                                   epochs=5000, lr=0.02)
    results["LASSO回归(L1)"] = metrics(y3te, pred4)
    loss_curves["LASSO回归(L1)"] = hist4
    beta_l = w4 / sigma3
    intercept_l = model4.linear.bias.item() - np.dot(w4, mu3 / sigma3)
    coeffs["LASSO"] = {"intercept": intercept_l,
                       "TV": beta_l[0], "radio": beta_l[1], "newspaper": beta_l[2]}

    # 系数汇总（原始量纲，便于报告引用）
    coeff_rows = []
    for m in ["一元", "OLS", "Ridge", "LASSO"]:
        row = {"方法": m}
        row.update({k: round(v, 4) for k, v in coeffs[m].items()})
        coeff_rows.append(row)
    coeff_df = pd.DataFrame(coeff_rows)
    coeff_df.to_csv("coeffs_summary.csv", index=False)
    print("\n各方法拟合系数（原始量纲）：")
    print(coeff_df.to_string(index=False))

    # ---------- 4.5 不同损失函数对比：MAE 损失 ----------
    print("\n[5/5] 多元线性回归(OLS) 使用 MAE 损失（对比 MSE 损失）")
    model5 = LinearRegressor(in_features=3, reg_type="none", loss_type="mae")
    hist5, pred5, w5 = train_model(model5, X3tr_s, y3tr, X3te_s, y3te,
                                   epochs=3000, lr=0.05)
    results["多元线性回归(MAE损失)"] = metrics(y3te, pred5)
    # 注：MAE 损失量纲与 MSE 不同，不放入同一坐标轴的收敛图，仅在结果表中对比

    # =================================================================
    # 5. 结果汇总
    # =================================================================
    print("\n" + "=" * 60)
    print("各模型测试集性能对比：")
    res_df = pd.DataFrame(results).T
    print(res_df.round(4))
    print("=" * 60)

    # =================================================================
    # 6. 绘图（关键过程与结果截图）
    # =================================================================
    # 图1：一元线性回归拟合（结果截图）
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(X1te.ravel(), yte, c="#2c7fb8", s=28, label="测试集样本", alpha=0.8)
    xs = np.linspace(X1.min(), X1.max(), 100)
    xs_s = (xs - mu_tv) / sigma_tv
    ys = intercept1 + beta1 * xs
    ax.plot(xs, ys, c="#d95f02", lw=2.5, label="拟合直线")
    ax.set_xlabel("TV 广告投入 (千美元)")
    ax.set_ylabel("Sales 销量 (千件)")
    ax.set_title("一元线性回归：Sales ~ TV 拟合结果")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_univariate_fit.png"), dpi=120)
    plt.close(fig)

    # 图2：训练损失曲线（关键过程截图）
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, h in loss_curves.items():
        ax.plot(range(1, len(h) + 1), h, label=name, lw=1.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (含正则项)")
    ax.set_title("各模型训练损失下降过程")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_loss_curves.png"), dpi=120)
    plt.close(fig)

    # 图3：正则化对系数的影响（结果截图）
    methods = ["OLS", "Ridge", "LASSO"]
    feat = ["TV", "radio", "newspaper"]
    x = np.arange(len(feat))
    w_mat = np.array([[coeffs[m][f] for f in feat] for m in methods])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    width = 0.25
    colors = ["#2c7fb8", "#7fcdbb", "#edf8b1"]
    for i, m in enumerate(methods):
        ax.bar(x + (i - 1) * width, w_mat[i], width, label=m, color=colors[i])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(feat)
    ax.set_ylabel("标准化系数 (原始量纲)")
    ax.set_title("不同正则化方法对特征系数的影响")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_coefficients.png"), dpi=120)
    plt.close(fig)

    # 图4：性能对比（结果截图）
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    r2 = [results[n]["R2"] for n in names]
    rmse = [results[n]["RMSE"] for n in names]
    xpos = np.arange(len(names))
    ax2 = ax.twinx()
    b1 = ax.bar(xpos - 0.2, r2, width=0.4, color="#2c7fb8", label="R²")
    b2 = ax2.bar(xpos + 0.2, rmse, width=0.4, color="#d95f02", label="RMSE")
    ax.set_xticks(xpos)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("R² (越高越好)")
    ax2.set_ylabel("RMSE (越低越好)")
    ax.set_title("各算法测试集性能对比")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_performance.png"), dpi=120)
    plt.close(fig)

    print("\n结果图片已保存至 ./figures/ ：")
    for f in sorted(os.listdir(FIG_DIR)):
        print("  -", f)

    # 保存结果表供报告使用
    res_df.to_csv("results_summary.csv")
    print("\n实验完成！")


if __name__ == "__main__":
    main()
