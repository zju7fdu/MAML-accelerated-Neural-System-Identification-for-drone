import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7)
ax.axis('off')

def box(ax, x, y, w, h, text, fontsize=9):
    rect = plt.Rectangle((x, y), w, h, fill=False)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text,
            ha='center', va='center', fontsize=fontsize)

def arrow(ax, x1, y1, x2, y2, text=None, offset=0.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->'))
    if text is not None:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + offset,
                text, ha='center', va='center', fontsize=8)

# --- Top row: 数据 -> 归一化 -> DataLoader ---
box(ax, 0.6, 4.6, 3.0, 1.4,
    "Closed-loop data\n"
    "• wrench_excitation (w)\n"
    "• output_data (y)\n"
    "train / val / test")

box(ax, 4.1, 4.6, 3.0, 1.4,
    "Normalization\n"
    "(exc_mean, exc_std,\n"
    " y_mean, y_std)")

box(ax, 7.6, 4.6, 3.0, 1.4,
    "Dataset + DataLoader\n"
    "(DroneWrenchExcitationDataset)")

arrow(ax, 3.6, 5.3, 4.1, 5.3, "w, y")
arrow(ax, 7.1, 5.3, 7.6, 5.3, "normalized w, y", offset=0.3)

# --- Middle row: 模型 G 和预测输出 ---
box(ax, 4.1, 2.8, 3.0, 1.4,
    "Identified model G\n"
    "(ContractiveREN)\n"
    "input: normalized w\n"
    "output: normalized y_hat")

box(ax, 8.0, 2.8, 2.5, 1.4,
    "Predicted output\n"
    "y_hat (normalized)")

# 从 DataLoader 到 G：batch 的归一化扰动
arrow(ax, 9.1, 4.6, 5.6, 4.2,
      "batches of\nnormalized w", offset=0.2)

# G -> 预测输出
arrow(ax, 7.1, 3.5, 8.0, 3.5, "y_hat_norm")

# --- Bottom row: 损失 & 优化器 ---
box(ax, 5.2, 1.0, 3.4, 1.2,
    "Loss: MSE on p & v\n"
    "+ Adam optimizer\n"
    "update model parameters")

# 进入 loss：真实 y_norm 和 预测 y_hat_norm
arrow(ax, 8.0, 2.8, 6.9, 2.2, "y_hat_norm", offset=0.1)
arrow(ax, 7.6, 4.6, 6.5, 2.2, "y_norm", offset=-0.1)

# loss 反向到 G（更新 θ）
arrow(ax, 6.9, 2.2, 6.0, 2.8, "update", offset=-0.3)

# 标题
ax.text(6.5, 6.5,
        "System identification of G: training pipeline",
        ha='center', va='center', fontsize=12)

plt.tight_layout()
plt.show()
