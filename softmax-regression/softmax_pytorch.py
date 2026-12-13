"""任务3：直接调用 PyTorch 高层 API 实现 softmax 回归，并分析
batch_size、epoch、学习率(learning rate) 三个参数对训练的影响。

模型：nn.Linear(784, 10) + CrossEntropyLoss + SGD（等价于 softmax 回归）。
采用“控制变量法”：每次只改变一个参数，其余固定，观察损失/准确率曲线与最终测试准确率。

运行：python softmax_pytorch.py
"""
import os
import time
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from fmnist_utils import load_data_fashion_mnist


def build_model(device):
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    return model.to(device)


def train_config(batch_size=256, lr=0.1, num_epochs=10, device="cpu"):
    """训练一个配置，返回每轮指标与总耗时。"""
    train_iter, test_iter = load_data_fashion_mnist(batch_size)
    model = build_model(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    train_losses, train_accs, test_accs = [], [], []
    total_start = time.time()
    for epoch in range(num_epochs):
        model.train()
        train_l_sum, train_acc_sum, n = 0.0, 0.0, 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = model(X)
            l = loss_fn(y_hat, y)
            l.backward()
            optimizer.step()
            train_l_sum += l.item() * y.numel()
            train_acc_sum += (y_hat.argmax(1) == y).sum().item()
            n += y.numel()
        # 评估
        model.eval()
        test_acc, tn = 0.0, 0
        with torch.no_grad():
            for X, y in test_iter:
                X, y = X.to(device), y.to(device)
                test_acc += (model(X).argmax(1) == y).sum().item()
                tn += y.numel()
        train_losses.append(train_l_sum / n)
        train_accs.append(train_acc_sum / n)
        test_accs.append(test_acc / tn)
    total_time = time.time() - total_start
    return {
        "loss": train_losses, "train_acc": train_accs,
        "test_acc": test_accs, "time": total_time,
        "final_test_acc": test_accs[-1],
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("figures", exist_ok=True)
    print(f"device = {device}\n")

    # ---- 实验一：batch_size 的影响（lr=0.1, epoch=10）----
    print("=== 实验一：batch_size 影响 ===")
    bs_set = [64, 256, 1024]
    bs_res = {}
    for bs in bs_set:
        r = train_config(batch_size=bs, lr=0.1, num_epochs=10, device=device)
        bs_res[bs] = r
        print(f"batch_size={bs:5d} | 最终测试acc={r['final_test_acc']:.3f} "
              f"| 耗时 {r['time']:.1f}s")

    # ---- 实验二：epoch 的影响（batch_size=256, lr=0.1）----
    print("\n=== 实验二：epoch 影响 ===")
    ep_set = [5, 10, 20]
    ep_res = {}
    for ep in ep_set:
        r = train_config(batch_size=256, lr=0.1, num_epochs=ep, device=device)
        ep_res[ep] = r
        print(f"epoch={ep:3d} | 最终测试acc={r['final_test_acc']:.3f} "
              f"| 耗时 {r['time']:.1f}s")

    # ---- 实验三：学习率的影响（batch_size=256, epoch=10）----
    print("\n=== 实验三：学习率影响 ===")
    lr_set = [0.01, 0.1, 0.5]
    lr_res = {}
    for lr in lr_set:
        r = train_config(batch_size=256, lr=lr, num_epochs=10, device=device)
        lr_res[lr] = r
        print(f"lr={lr:5.2f} | 最终测试acc={r['final_test_acc']:.3f} "
              f"| 耗时 {r['time']:.1f}s")

    # ---- 绘图 ----
    # 图1：batch_size 对比（损失 + 测试准确率）
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    for bs in bs_set:
        plt.plot(bs_res[bs]["loss"], label=f"bs={bs}")
    plt.title("不同 batch_size 的训练损失"); plt.xlabel("epoch"); plt.ylabel("loss")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    for bs in bs_set:
        plt.plot(bs_res[bs]["test_acc"], label=f"bs={bs}")
    plt.title("不同 batch_size 的测试准确率"); plt.xlabel("epoch"); plt.ylabel("acc")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("figures/pytorch_bs.png", dpi=120); plt.close()

    # 图2：epoch 对比
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    for ep in ep_set:
        plt.plot(range(1, ep + 1), ep_res[ep]["test_acc"], marker="o",
                 label=f"epoch={ep}")
    plt.title("不同 epoch 的测试准确率"); plt.xlabel("epoch"); plt.ylabel("acc")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.bar([str(e) for e in ep_set],
            [ep_res[e]["final_test_acc"] for e in ep_set], color="tab:orange")
    plt.title("最终测试准确率 vs epoch"); plt.xlabel("epoch"); plt.ylabel("acc")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig("figures/pytorch_epoch.png", dpi=120); plt.close()

    # 图3：学习率对比
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    for lr in lr_set:
        plt.plot(lr_res[lr]["loss"], label=f"lr={lr}")
    plt.title("不同学习率的训练损失"); plt.xlabel("epoch"); plt.ylabel("loss")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    for lr in lr_set:
        plt.plot(lr_res[lr]["test_acc"], label=f"lr={lr}")
    plt.title("不同学习率的测试准确率"); plt.xlabel("epoch"); plt.ylabel("acc")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("figures/pytorch_lr.png", dpi=120); plt.close()

    print("\n已保存曲线图：figures/pytorch_bs.png, pytorch_epoch.png, pytorch_lr.png")


if __name__ == "__main__":
    main()
