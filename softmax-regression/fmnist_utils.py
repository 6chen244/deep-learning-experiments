"""Fashion-MNIST 数据加载与计时工具（供三个实验脚本共用）。

仅在模块顶层定义函数，避免 Windows 多进程数据加载（num_workers>0）时
重复执行顶层代码导致递归派生进程的问题。
"""
import torch
import torchvision
import torchvision.transforms as transforms
import time


def load_data_fashion_mnist(batch_size, num_workers=0, root="./data"):
    """构造 Fashion-MNIST 的训练集与测试集迭代器。

    每个样本为 28x28 的灰度图，经 ToTensor 转为 [0,1] 区间的浮点张量。
    """
    trans = transforms.Compose([transforms.ToTensor()])
    mnist_train = torchvision.datasets.FashionMNIST(
        root=root, train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root=root, train=False, transform=trans, download=True)
    train_iter = torch.utils.data.DataLoader(
        mnist_train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(
        mnist_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers)
    return train_iter, test_iter


def iter_time(data_iter, epochs=1):
    """遍历 data_iter 若干轮，返回总耗时（秒）。"""
    start = time.time()
    for _ in range(epochs):
        for _ in data_iter:
            pass
    return time.time() - start
