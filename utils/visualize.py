"""
图表生成工具
提供三类答辩图：
  1. BN 层 γ 分布直方图（稀疏化前后对比）
  2. 各层通道保留比例热力图
  3. Accuracy vs FLOPs 散点图
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

# 全局字体设置：支持中文（如果系统有中文字体）
# 若无中文字体则用英文 label，不影响内容
matplotlib.rcParams['axes.unicode_minus'] = False
try:
    matplotlib.rcParams['font.family'] = ['DejaVu Sans']
except Exception:
    pass


# ─────────────────────────────────────────────
# 图 1：BN γ 分布直方图（稀疏化前后对比）
# ─────────────────────────────────────────────

def plot_bn_distribution(weights_before, weights_after, save_path):
    """
    绘制稀疏化前后 BN 层 γ 绝对值分布对比直方图

    Args:
        weights_before (ndarray or Tensor): 稀疏化前所有 BN γ 绝对值，一维
        weights_after  (ndarray or Tensor): 稀疏化后所有 BN γ 绝对值，一维
        save_path (str): 图片保存路径
    """
    if hasattr(weights_before, 'numpy'):
        weights_before = weights_before.numpy()
    if hasattr(weights_after, 'numpy'):
        weights_after = weights_after.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    fig.suptitle('BN Scaling Factor (γ) Distribution', fontsize=14, fontweight='bold')

    bins = 80
    color_before = '#4C72B0'
    color_after  = '#DD8452'

    axes[0].hist(weights_before, bins=bins, color=color_before, edgecolor='white',
                 linewidth=0.3, alpha=0.85)
    axes[0].set_title('Before Sparsity Training', fontsize=12)
    axes[0].set_xlabel('|γ|', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_xlim(left=0)

    axes[1].hist(weights_after, bins=bins, color=color_after, edgecolor='white',
                 linewidth=0.3, alpha=0.85)
    axes[1].set_title('After Sparsity Training', fontsize=12)
    axes[1].set_xlabel('|γ|', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_xlim(left=0)

    # 标注均值线
    for ax, w, color in [(axes[0], weights_before, color_before),
                          (axes[1], weights_after, color_after)]:
        mean_val = w.mean()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.2,
                   label=f'Mean={mean_val:.3f}')
        ax.legend(fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


# ─────────────────────────────────────────────
# 图 2：各层通道保留比例热力图
# ─────────────────────────────────────────────

def plot_channel_heatmap(channel_info, save_path):
    """
    绘制各层通道保留比例热力图

    Args:
        channel_info (dict): prune_stats.json 中的 channel_info 字段
            格式：{'layer1.0.bn1': {'before': 16, 'after': 10}, ...}
        save_path (str): 图片保存路径
    """
    # 按 layer/block/pos 整理数据
    layers = []
    ratios = []
    labels = []

    for key, val in channel_info.items():
        ratio = val['after'] / val['before'] * 100
        layers.append(key)
        ratios.append(ratio)
        labels.append(f"{val['after']}/{val['before']}")

    n = len(layers)
    # 整理为矩阵：行 = layer+block，列 = bn1/bn2
    # 提取结构
    layer_blocks = []
    for key in layers:
        parts = key.split('.')
        if len(parts) == 1:
            layer_blocks.append(('init', 'conv1'))
        else:
            layer_blocks.append((f'{parts[0]}.{parts[1]}', parts[2]))

    unique_lb = list(dict.fromkeys([lb[0] for lb in layer_blocks]))
    cols = ['bn1', 'bn2']
    # 去掉 conv1（单独处理）
    block_keys = [lb for lb in unique_lb if lb != 'init']

    matrix = np.full((len(block_keys), 2), np.nan)
    annot_matrix = [[''] * 2 for _ in range(len(block_keys))]

    for i, bk in enumerate(block_keys):
        for j, pos in enumerate(cols):
            full_key = f'{bk}.{pos}'
            if full_key in channel_info:
                v = channel_info[full_key]
                matrix[i, j] = v['after'] / v['before'] * 100
                annot_matrix[i][j] = f"{v['after']}"

    fig_h = max(6, len(block_keys) * 0.35)
    fig, ax = plt.subplots(figsize=(5, fig_h))

    sns.heatmap(matrix, ax=ax,
                xticklabels=cols,
                yticklabels=block_keys,
                annot=annot_matrix, fmt='',
                cmap='RdYlGn', vmin=0, vmax=100,
                linewidths=0.3, linecolor='#cccccc',
                cbar_kws={'label': 'Channel Retention Rate (%)'})

    ax.set_title('Per-layer Channel Retention Rate\n(cell value = retained channels)',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Position in Block', fontsize=10)
    ax.set_ylabel('Layer.Block', fontsize=10)
    ax.tick_params(axis='y', labelsize=7)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


# ─────────────────────────────────────────────
# 图 3：Accuracy vs FLOPs 散点图
# ─────────────────────────────────────────────

def plot_accuracy_flops(data_points, save_path):
    """
    绘制 Accuracy vs FLOPs 散点图

    Args:
        data_points (list of dict): 每个点包含
            {'label': str, 'flops': int, 'accuracy': float, 'color': str, 'marker': str}
        save_path (str): 图片保存路径

    示例：
        data_points = [
            {'label': 'Baseline',          'flops': 127.9e6, 'accuracy': 93.03, 'color': '#4C72B0', 'marker': 'o'},
            {'label': 'Slimming-50% (ft)', 'flops':  70.3e6, 'accuracy': 92.00, 'color': '#DD8452', 'marker': 's'},
        ]
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for pt in data_points:
        flops_m = pt['flops'] / 1e6  # 转换为 MFLOPs
        ax.scatter(flops_m, pt['accuracy'],
                   color=pt.get('color', '#333333'),
                   marker=pt.get('marker', 'o'),
                   s=120, zorder=5,
                   label=f"{pt['label']} ({pt['accuracy']:.2f}%)")
        ax.annotate(pt['label'],
                    xy=(flops_m, pt['accuracy']),
                    xytext=(6, 4), textcoords='offset points',
                    fontsize=9)

    # 连线（如果有多个点，按 FLOPs 排序后连线）
    if len(data_points) >= 2:
        sorted_pts = sorted(data_points, key=lambda p: p['flops'])
        xs = [p['flops'] / 1e6 for p in sorted_pts]
        ys = [p['accuracy'] for p in sorted_pts]
        ax.plot(xs, ys, color='gray', linestyle='--', linewidth=1, alpha=0.6, zorder=3)

    ax.set_xlabel('FLOPs (M)', fontsize=12)
    ax.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
    ax.set_title('Accuracy vs FLOPs (CIFAR-10, ResNet-56)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)

    # y 轴范围：精度区间稍微留白
    all_acc = [p['accuracy'] for p in data_points]
    ax.set_ylim(min(all_acc) - 2, max(all_acc) + 1)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


# ─────────────────────────────────────────────
# 图 4（附加）：训练曲线对比
# ─────────────────────────────────────────────

def plot_cross_model_accuracy_flops(models_data, save_path):
    """
    跨模型 Accuracy vs FLOPs 曲线（CIFAR-10）

    Args:
        models_data: list of dict, each:
            {'name': str, 'points': [{'flops': float, 'acc': float, 'label': str}, ...], 'color': str}
        save_path: str
    """
    MODEL_COLORS = {
        'ResNet-56':  '#4C72B0',
        'ResNet-32':  '#DD8452',
        'ResNet-110': '#55A868',
        'VGG-16-BN':  '#C44E52',
        'MobileNetV2':'#8172B2',
    }
    RATIO_MARKERS = {'baseline': 'o', 'p30': 's', 'p50': '^', 'p70': 'D', 'p85': 'v'}

    fig, ax = plt.subplots(figsize=(10, 6))

    for m in models_data:
        color = MODEL_COLORS.get(m['name'], '#333333')
        pts = sorted(m['points'], key=lambda p: p['flops'])
        xs = [p['flops'] / 1e6 for p in pts]
        ys = [p['acc'] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85)
        for p in pts:
            mk = RATIO_MARKERS.get(p['label'], 'o')
            ax.scatter(p['flops'] / 1e6, p['acc'], color=color, marker=mk,
                       s=80, zorder=5)
        # 在 baseline 点右侧标模型名
        base = next(p for p in pts if p['label'] == 'baseline')
        ax.annotate(m['name'], xy=(base['flops'] / 1e6, base['acc']),
                    xytext=(5, 3), textcoords='offset points', fontsize=8, color=color)

    # 图例：标注 ratio
    from matplotlib.lines import Line2D
    ratio_handles = [Line2D([0], [0], marker=mk, color='gray', linestyle='None',
                            markersize=7, label=lbl.upper())
                     for lbl, mk in RATIO_MARKERS.items()]
    ax.legend(handles=ratio_handles, fontsize=8, loc='lower right', title='Prune Ratio')

    ax.set_xlabel('FLOPs (M)', fontsize=12)
    ax.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
    ax.set_title('Accuracy vs FLOPs — All Models on CIFAR-10', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    all_acc = [p['acc'] for m in models_data for p in m['points']]
    ax.set_ylim(min(all_acc) - 2, max(all_acc) + 1.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


def plot_p50_summary(summary_rows, save_path):
    """
    p50 档各模型压缩效果汇总条形图

    Args:
        summary_rows: list of dict:
            {'name': str, 'acc_drop': float, 'flops_red': float, 'params_red': float}
        save_path: str
    """
    names = [r['name'] for r in summary_rows]
    acc_drops  = [r['acc_drop']  for r in summary_rows]
    flops_reds = [r['flops_red'] for r in summary_rows]
    param_reds = [r['params_red'] for r in summary_rows]

    x = np.arange(len(names))
    width = 0.28

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width, flops_reds, width, label='FLOPs Reduction (%)', color='#4C72B0', alpha=0.85)
    bars2 = ax1.bar(x,         param_reds, width, label='Params Reduction (%)', color='#55A868', alpha=0.85)
    bars3 = ax2.bar(x + width, acc_drops,  width, label='Accuracy Drop (%)',    color='#C44E52', alpha=0.85)

    ax1.set_xlabel('Model', fontsize=11)
    ax1.set_ylabel('Compression Rate (%)', fontsize=11)
    ax2.set_ylabel('Accuracy Drop (%)', fontsize=11, color='#C44E52')
    ax2.tick_params(axis='y', labelcolor='#C44E52')
    ax1.set_title('Network Slimming at p=50% — All CIFAR-10 Models', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)

    # 标值
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7)
    for bar in bars3:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=7, color='#C44E52')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


def plot_pruning_sensitivity(models_sensitivity, save_path):
    """
    跨模型剪枝敏感度曲线：Accuracy Drop vs Prune Ratio

    Args:
        models_sensitivity: list of dict:
            {'name': str, 'points': [{'ratio': float, 'acc_drop': float}, ...]}
        save_path: str
    """
    MODEL_COLORS = {
        'ResNet-56':  '#4C72B0',
        'ResNet-32':  '#DD8452',
        'ResNet-110': '#55A868',
        'VGG-16-BN':  '#C44E52',
        'MobileNetV2':'#8172B2',
    }
    MARKERS = ['o', 's', '^', 'D', 'v']

    # 留出右侧空间给图例
    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(right=0.72)

    for i, m in enumerate(models_sensitivity):
        color  = MODEL_COLORS.get(m['name'], '#333333')
        marker = MARKERS[i % len(MARKERS)]
        ratios = [p['ratio'] * 100 for p in m['points']]
        drops  = [p['acc_drop'] for p in m['points']]

        ax.plot(ratios, drops, color=color, marker=marker, linewidth=2.2,
                markersize=8, label=m['name'], zorder=4)

        # 只在最后一个点（p85）标注数值，避免拥挤
        ax.annotate(f'{drops[-1]:.1f}%',
                    xy=(ratios[-1], drops[-1]),
                    xytext=(6, 0), textcoords='offset points',
                    fontsize=8, color=color, va='center', fontweight='bold')

    ax.set_xlabel('Prune Ratio (%)', fontsize=12)
    ax.set_ylabel('Accuracy Drop (%)', fontsize=12)
    ax.set_title('Pruning Sensitivity — All CIFAR-10 Models', fontsize=13, fontweight='bold')

    # 图例放在图外右侧，完全不遮挡曲线
    ax.legend(fontsize=10, loc='upper left',
              bbox_to_anchor=(1.02, 1), borderaxespad=0,
              framealpha=0.9, edgecolor='#cccccc')

    ax.grid(True, alpha=0.3)
    ax.set_xticks([30, 50, 70, 85])
    ax.set_xticklabels(['p=30%', 'p=50%', 'p=70%', 'p=85%'], fontsize=10)

    all_drops = [p['acc_drop'] for m in models_sensitivity for p in m['points']]
    ax.set_ylim(-0.5, max(all_drops) + 2)

    # 在 y=0 处画一条参考线（无精度损失基准）
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.4)
    ax.text(29, -0.3, 'No Drop', fontsize=8, color='gray', va='bottom')

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


def plot_cifar10_vs_cifar100(c10_data, c100_data, save_path):
    """
    CIFAR-10 vs CIFAR-100 剪枝敏感度对比

    Args:
        c10_data:  [{'ratio': float, 'acc_drop': float}, ...]  VGG-16 on CIFAR-10
        c100_data: [{'ratio': float, 'acc_drop': float}, ...]  VGG-19 on CIFAR-100
        save_path: str
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    ratios10  = [d['ratio'] * 100 for d in c10_data]
    drops10   = [d['acc_drop'] for d in c10_data]
    ratios100 = [d['ratio'] * 100 for d in c100_data]
    drops100  = [d['acc_drop'] for d in c100_data]

    ax.plot(ratios10,  drops10,  color='#4C72B0', marker='o', linewidth=2,
            markersize=7, label='VGG-16-BN / CIFAR-10  (baseline 93.61%)')
    ax.plot(ratios100, drops100, color='#DD8452', marker='s', linewidth=2,
            markersize=7, label='VGG-19-BN / CIFAR-100  (baseline 72.81%)')

    ax.set_xlabel('Prune Ratio (%)', fontsize=12)
    ax.set_ylabel('Accuracy Drop (%)', fontsize=12)
    ax.set_title('Pruning Sensitivity: CIFAR-10 vs CIFAR-100', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()   # 越往下损失越大，直觉更好

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')


def plot_training_curves(baseline_log, finetune_log, save_path):
    """
    绘制 baseline 训练曲线 vs 微调曲线（test accuracy 对比）

    Args:
        baseline_log (list of dict): baseline log.json 内容
        finetune_log (list of dict): finetune_log.json 内容
        save_path (str): 保存路径
    """
    base_epochs = [r['epoch'] for r in baseline_log]
    base_acc    = [r['test_acc'] for r in baseline_log]
    ft_epochs   = [r['epoch'] for r in finetune_log]
    ft_acc      = [r['test_acc'] for r in finetune_log]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(base_epochs, base_acc, color='#4C72B0', linewidth=1.5, label='Baseline (ResNet-56)')
    ax.plot(ft_epochs,   ft_acc,   color='#DD8452', linewidth=1.5,
            linestyle='--', label='Slimming Finetune (pruned)')

    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('Training Curve Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'已保存：{save_path}')
