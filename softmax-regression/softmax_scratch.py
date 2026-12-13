"""任务1：从零开始实现 softmax 回归（不借助 PyTorch 的高层 API）。

流程：
  1. 手动实现 softmax 函数、交叉熵损失、准确率计算、小批量 SGD 优化器；
  2. 在 Fashion-MNIST（28x28 灰度图 -> 784 维向量，10 个类别）上训练；
  3. 记录每轮的训练损失、训练准确率、测试准确率，并保存曲线图。

运行：python softmax_scratch.py
"""
import os
import time
import matplotlib
matplotlib.use("Agg")  # 无界面环境下保存图片
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import torch

from fmnist_utils import load_data_fashion_mnist


# ---------- 1. 算法核心（全部手动实现） ----------
def softmax(X):
    """数值稳定的 softmax：先减去每行最大值，再做 exp 并归一化。"""
    X_exp = torch.exp(X - X.max(dim=1, keepdim=True)[0])
    partition = X_exp.sum(dim=1, keepdim=True)
    return X_exp / partition  # 每行是一个样本的类别概率分布


def net(X, W, b):
    """前向计算：y_hat = softmax(X @ W + b)。输入展平为 [batch, 784]。"""
    return softmax(torch.matmul(X.reshape((X.shape[0], -1)), W) + b)


def cross_entropy(y_hat, y):
    """交叉熵损失（已对正确类别取负对数）。"""
    return -torch.log(y_hat[range(len(y_hat)), y])


def accuracy(y_hat, y):
    """返回预测正确的样本数。"""
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return int(cmp.type(y.dtype).sum())


def evaluate_accuracy(data_iter, W, b, device):
    """在整个数据集迭代器上计算准确率。"""
    acc_sum, n = 0.0, 0
    with torch.no_grad():
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            acc_sum += accuracy(net(X, W, b), y)
            n += y.numel()
    return acc_sum / n


def sgd(params, lr, batch_size):
    """小批量随机梯度下降：params -= lr * grad / batch_size。"""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


# ---------- 2. 训练过程 ----------
def train(batch_size=256, lr=0.1, num_epochs=10, device="cpu"):
    train_iter, test_iter = load_data_fashion_mnist(batch_size)
    num_inputs, num_outputs = 784, 10
    W = torch.normal(0, 0.01, size=(num_inputs, num_outputs),
                     requires_grad=True, device=device)
    b = torch.zeros(num_outputs, requires_grad=True, device=device)

    train_losses, train_accs, test_accs = [], [], []
    total_start = time.time()
    for epoch in range(num_epochs):
        train_l_sum, train_acc_sum, n, start = 0.0, 0.0, 0, time.time()
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            y_hat = net(X, W, b)
            l = cross_entropy(y_hat, y).sum()
            l.backward()
            sgd([W, b], lr, batch_size)
            train_l_sum += l.item()
            train_acc_sum += accuracy(y_hat, y)
            n += y.numel()
        test_acc = evaluate_accuracy(test_iter, W, b, device)
        train_losses.append(train_l_sum / n)
        train_accs.append(train_acc_sum / n)
        test_accs.append(test_acc)
        print(f"epoch {epoch+1:2d} | loss {train_l_sum/n:.4f} | "
              f"train acc {train_acc_sum/n:.3f} | test acc {test_acc:.3f} | "
              f"time {time.time()-start:.1f}s")
    total_time = time.time() - total_start
    print(f"总训练耗时 {total_time:.1f}s，最终测试准确率 {test_accs[-1]:.3f}")
    return train_losses, train_accs, test_accs, total_time


# ---------- 3. 绘图与结果保存 ----------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    losses, train_accs, test_accs, total_time = train(device=device)

    os.makedirs("figures", exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title("训练损失 (从零实现)")
    plt.xlabel("epoch"); plt.ylabel("loss")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(train_accs) + 1), train_accs, marker="o",
             label="train acc")
    plt.plot(range(1, len(test_accs) + 1), test_accs, marker="s",
             label="test acc")
    plt.title("准确率 (从零实现)")
    plt.xlabel("epoch"); plt.ylabel("accuracy")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/softmax_scratch_curve.png", dpi=120)
    plt.close()
    print("已保存曲线图：figures/softmax_scratch_curve.png")


if __name__ == "__main__":
    main()
