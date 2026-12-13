"""任务2：数据读取过程中 batch_size 大小对数据读取性能的影响。

实验设计：
  A. 固定 num_workers=0，改变 batch_size，测量“热身一轮后”单轮遍历训练集的耗时；
  B. 固定 batch_size=256，改变 num_workers（多进程预读取），测量耗时；
通过对比得出影响数据读取速度的主要因素。

运行：python data_loading_perf.py
"""
import os
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import torch

from fmnist_utils import load_data_fashion_mnist


def measure_one_epoch(data_iter):
    """热身 1 轮（触发磁盘读取 / 解码缓存），再精确计时 1 轮遍历。"""
    for _ in data_iter:        # 热身
        pass
    start = torch.cuda.Event(0) if False else None
    import time
    t0 = time.time()
    for _ in data_iter:        # 计时
        pass
    return time.time() - t0


def main():
    os.makedirs("figures", exist_ok=True)
    results = {}

    # -------- A. batch_size 的影响 --------
    batch_sizes = [1, 16, 64, 256, 1024, 4096]
    bs_times = []
    print("=== A. 不同 batch_size 的单轮遍历耗时（num_workers=0）===")
    for bs in batch_sizes:
        train_iter, _ = load_data_fashion_mnist(bs, num_workers=0)
        n_batches = len(train_iter)
        t = measure_one_epoch(train_iter)
        bs_times.append(t)
        print(f"batch_size={bs:5d} | batches={n_batches:6d} | "
              f"耗时 {t:7.3f}s | 每样本 {t*1000/train_iter.dataset.__len__():.4f}ms")
    results["batch_size"] = (batch_sizes, bs_times)

    # -------- B. num_workers 的影响 --------
    workers = [0, 2, 4]
    nw_times = []
    print("\n=== B. 不同 num_workers 的单轮遍历耗时（batch_size=256）===")
    for nw in workers:
        train_iter, _ = load_data_fashion_mnist(256, num_workers=nw)
        t = measure_one_epoch(train_iter)
        nw_times.append(t)
        print(f"num_workers={nw} | 耗时 {t:7.3f}s")
    results["num_workers"] = (workers, nw_times)

    # -------- 绘图 --------
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    plt.plot(batch_sizes, bs_times, marker="o", color="tab:blue")
    plt.title("batch_size 对数据读取耗时的影响")
    plt.xlabel("batch_size"); plt.ylabel("单轮遍历耗时 (s)")
    plt.xscale("log"); plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.bar([str(w) for w in workers], nw_times, color="tab:green")
    plt.title("num_workers 对数据读取耗时的影响")
    plt.xlabel("num_workers"); plt.ylabel("单轮遍历耗时 (s)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/data_loading_perf.png", dpi=120)
    plt.close()
    print("\n已保存曲线图：figures/data_loading_perf.png")


if __name__ == "__main__":
    main()
