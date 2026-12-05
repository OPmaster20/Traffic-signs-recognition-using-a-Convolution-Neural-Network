import os

from matplotlib import pyplot as plt


# this pages for count images


# show image size
def img_dataset():
    train_size = count_classes()
    test_size = count_test_set()
    percentage(train_size, test_size)

# count train images
def count_classes():
    train_dir = "gtsrb/Train"
    total_train = 0

    print("Class\tCount")
    print("-" * 20)
    for class_id in sorted(os.listdir(train_dir), key=int):

        class_path = os.path.join(train_dir, class_id)

        if os.path.isdir(class_path):

            count = len([
                f for f in os.listdir(class_path)
                if f.endswith((".png", ".jpg", ".jpeg"))
            ])

            total_train += count

            print(f"{class_id}\t{count}")

    print("-" * 20)
    print(f"Total Train Images: {total_train}")
    return total_train

# count test images
def count_test_set():
    import pandas as pd
    test_csv = "gtsrb/Test.csv"
    df = pd.read_csv(test_csv)

    print("Total Test Images:", len(df))
    return len(df)

# Calculate the percentage of the training set and test set in the entire dataset.
def percentage(train_num, test_num):
    total = train_num + test_num

    train_percent = train_num / total * 100
    test_percent = test_num / total * 100

    print(f"Train: {train_percent:.2f}%")
    print(f"Test : {test_percent:.2f}%")

# Manually draw the convergence curve
def plot_metrics(losses, accs):
    epochs = range(1, len(losses) + 1)

    plt.figure(figsize=(12, 5))

    # Draw the Loss curve (left figure)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, losses, 'b-o', label='Training Loss')
    plt.title('Training Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Draw the Accuracy curve (as shown in the right figure)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accs, 'r-o', label='Training Accuracy')
    plt.title('Training Accuracy over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    # Adjust the layout and display
    plt.tight_layout()
    plt.savefig('result/training_metrics.png')
    plt.show()


def plot_imbalance(
    counts,
    weights=None,
    class_names=None,
    num_classes=None,
    save_path="class_imbalance.png",
    show=True,
    figsize=(16, 6),
    dpi=200,
    title_suffix="",
    label_density=None,
):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.patches import Patch

    def _to_1d_float(arr, name):
        # 兼容 PyTorch Tensor（含 GPU Tensor）
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        # 兼容 dict / Counter（按 key 升序排列）
        elif isinstance(arr, dict):
            keys = sorted(arr.keys())
            arr = [arr[k] for k in keys]

        arr_np = np.asarray(arr)
        if arr_np.dtype == object:
            raise ValueError(
                f"{name} 包含非数值对象（例如 `...` 或 None），请检查是否传错了变量: {arr_np}"
            )
        return arr_np.astype(float).ravel()

    # ---------- 1. 数据校验与准备 ----------
    counts = _to_1d_float(counts, "counts")
    if counts.size == 0:
        raise ValueError("counts 不能为空")
    if np.any(counts < 0):
        raise ValueError("counts 存在负值，样本数必须 >= 0")

    if num_classes is None:
        num_classes = counts.size
    if num_classes != counts.size:
        raise ValueError(
            f"num_classes={num_classes} 与 len(counts)={counts.size} 不一致"
        )

    # 权重：未提供则用标准 balanced 公式 N / (K * N_c) 计算
    if weights is None:
        total_samples = counts.sum()
        safe_counts = np.where(counts > 0, counts, np.nan)
        weights = total_samples / (num_classes * safe_counts)
        max_w = np.nanmax(weights) if np.any(~np.isnan(weights)) else 1.0
        weights = np.where(np.isnan(weights), max_w, weights)
    else:
        weights = _to_1d_float(weights, "weights")
        if weights.size != counts.size:
            raise ValueError(
                f"weights 长度 ({weights.size}) 与 counts 长度 ({counts.size}) 不一致"
            )

    if class_names is None:
        class_names = [f"C{i}" for i in range(num_classes)]
    else:
        class_names = [str(c) for c in class_names]
        if len(class_names) != num_classes:
            raise ValueError(
                f"class_names 长度 ({len(class_names)}) 与类别数 ({num_classes}) 不一致"
            )

    # x 轴标签：支持按密度稀疏显示
    if label_density is None or label_density <= 1:
        xticks = np.arange(num_classes)
        xticklabels = class_names
    else:
        xticks = np.arange(0, num_classes, label_density)
        xticklabels = [class_names[i] for i in xticks]

    # ---------- 2. 绘图 ----------
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    idx = np.arange(num_classes)

    # ===== 左图：各类别样本数 =====
    ax1 = axes[0]
    mean_count = counts.mean()
    bar_colors_counts = ["crimson" if c < mean_count else "steelblue" for c in counts]
    ax1.bar(idx, counts, color=bar_colors_counts, edgecolor="black", linewidth=0.5)
    ax1.axhline(
        y=mean_count, color="gray", linestyle="--", linewidth=1,
        label=f"mean = {mean_count:.1f}",
    )
    ax1.set_title(f"Class Sample Counts (Imbalance){title_suffix}",
                  fontsize=13, fontweight="bold")
    ax1.set_xlabel("Class")
    ax1.set_ylabel("Number of Samples")
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xticklabels, rotation=90, fontsize=7)
    ax1.set_ylim(0, counts.max() * 1.15 if counts.max() > 0 else 1)
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    max_idx = int(np.argmax(counts))
    min_idx = int(np.argmin(counts))
    ax1.annotate(
        f"max={int(counts[max_idx])}",
        xy=(max_idx, counts[max_idx]),
        xytext=(max_idx, counts[max_idx] * 1.04),
        ha="center", fontsize=9, color="darkred", fontweight="bold",
    )
    if max_idx != min_idx:
        ax1.annotate(
            f"min={int(counts[min_idx])}",
            xy=(min_idx, counts[min_idx]),
            xytext=(min_idx, counts[min_idx] + counts.max() * 0.04),
            ha="center", fontsize=9, color="darkgreen", fontweight="bold",
        )

    # ===== 右图：类别权重 =====
    ax2 = axes[1]
    bar_colors_w = ["crimson" if w > 1.0 else "seagreen" for w in weights]
    ax2.bar(idx, weights, color=bar_colors_w, edgecolor="black", linewidth=0.5)
    baseline = ax2.axhline(
        y=1.0, color="black", linestyle="--", linewidth=1.2,
        label="Unweighted baseline = 1.0"
    )
    ax2.set_title(f"Class Weights (Standard Balanced){title_suffix}",
                  fontsize=13, fontweight="bold")
    ax2.set_xlabel("Class")
    ax2.set_ylabel("Weight")
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(xticklabels, rotation=90, fontsize=7)
    ax2.set_ylim(0, weights.max() * 1.18 if weights.max() > 0 else 1)
    ax2.grid(axis="y", alpha=0.3)

    legend_handles = [
        Patch(facecolor="crimson", edgecolor="black", label="Upweighted (w > 1.0)"),
        Patch(facecolor="seagreen", edgecolor="black", label="Downweighted (w <= 1.0)"),
        baseline,
    ]
    ax2.legend(handles=legend_handles, loc="upper right", fontsize=8)

    max_w_idx = int(np.argmax(weights))
    min_w_idx = int(np.argmin(weights))
    ax2.annotate(
        f"{weights[max_w_idx]:.2f}",
        xy=(max_w_idx, weights[max_w_idx]),
        xytext=(max_w_idx, weights[max_w_idx] * 1.05),
        ha="center", fontsize=9, color="crimson", fontweight="bold",
    )
    if max_w_idx != min_w_idx:
        ax2.annotate(
            f"{weights[min_w_idx]:.2f}",
            xy=(min_w_idx, weights[min_w_idx]),
            xytext=(min_w_idx, weights[min_w_idx] + weights.max() * 0.04),
            ha="center", fontsize=9, color="seagreen", fontweight="bold",
        )

    # ===== 全局：不平衡比标注 =====
    nonzero = counts[counts > 0]
    if nonzero.size >= 2:
        ratio = nonzero.max() / nonzero.min()
        fig.suptitle(
            f"Imbalance Ratio (max/min) ≈ {ratio:.1f}×    |    "
            f"Total classes = {num_classes}",
            fontsize=12, y=1.02,
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"[plot_imbalance] saved to: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
