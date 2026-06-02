"""
统一分析脚本 — 汇总全部剪枝实验结果，生成论文级图表与 CSV 汇总表

覆盖范围：
  CIFAR-10  : ResNet-32/56/110, VGG-16-BN, MobileNetV2  × magnitude/taylor/isomorphic/slimming/dmc × p30/50/70/85
  CIFAR-100 : VGG-19-BN                                 × magnitude/taylor/isomorphic/slimming/dmc × p30/50/70/85
  Tiny-ImageNet CNN : ResNet-34, ResNet-50              × magnitude/taylor/isomorphic/slimming/dmc × p30/50/70
  Tiny-ImageNet Transformer: ViT/DeiT/Swin             × magnitude/taylor/dmc × p30/50/70

用法：
  python analyze_all.py                    # 生成全部图表到 results/figures/
  python analyze_all.py --out results/figures
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.colors
import matplotlib.ticker
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# 全局样式（thesis-ready：DPI 300，无顶/右坐标轴，一致字体）
# ──────────────────────────────────────────────────────────────
def _setup_style():
    from matplotlib import font_manager
    # 加载 Windows SimHei 以支持中文标题
    _simhei = '/mnt/c/Windows/Fonts/simhei.ttf'
    if os.path.exists(_simhei):
        font_manager.fontManager.addfont(_simhei)
    # 西文字体回退列表
    _western = next((n for n in ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
                     if any(f.name == n for f in font_manager.fontManager.ttflist)),
                    'DejaVu Sans')
    matplotlib.rcParams.update({
        'font.family':        'sans-serif',
        'font.sans-serif':    ['SimHei', _western],
        'font.size':          12,
        'axes.titlesize':     15,
        'axes.titleweight':   'bold',
        'axes.labelsize':     13,
        'xtick.labelsize':    12,
        'ytick.labelsize':    12,
        'legend.fontsize':    12,
        'legend.framealpha':  0.9,
        'legend.edgecolor':   '#cccccc',
        'axes.spines.top':    False,
        'axes.spines.right':  False,
        'axes.grid':          True,
        'grid.alpha':         0.28,
        'grid.linewidth':     0.6,
        'grid.color':         '#bbbbbb',
        'axes.unicode_minus': False,
        'figure.facecolor':   'white',
        'axes.facecolor':     'white',
        'axes.edgecolor':     '#444444',
        'xtick.color':        '#444444',
        'ytick.color':        '#444444',
    })

_setup_style()

# ──────────────────────────────────────────────────────────────
# 样式常量
# ──────────────────────────────────────────────────────────────
METHOD_COLORS = {
    'magnitude':  '#1976D2',   # 深蓝
    'taylor':     '#388E3C',   # 深绿
    'isomorphic': '#E65100',   # 深橙
    'slimming':   '#C62828',   # 深红
    'dmc':        '#6A1B9A',   # 深紫
}
METHOD_MARKERS = {
    'magnitude':  'o',
    'taylor':     's',
    'isomorphic': '^',
    'slimming':   'D',
    'dmc':        'P',
}
METHOD_LABELS = {
    'magnitude':  'Magnitude',
    'taylor':     'Taylor',
    'isomorphic': 'Isomorphic',
    'slimming':   'Slimming',
    'dmc':        'DMC',
}
RATIO_LABELS = {'p30': '30%', 'p50': '50%', 'p70': '70%', 'p85': '85%'}

TRANSFORMER_DATASET = 'Tiny-ImageNet (Transformer)'

# 中文数据集标签（用于图标题）
DS_CN = {
    'CIFAR-10':            'CIFAR-10',
    'CIFAR-100':           'CIFAR-100',
    'Tiny-ImageNet':       'Tiny-ImageNet（CNN）',
    TRANSFORMER_DATASET:   'Tiny-ImageNet（Transformer）',
}
# 子图序号字母
SUBPLOT_LETTERS = list('abcdefghijklmnopqrstuvwxyz')

# ──────────────────────────────────────────────────────────────
# 数据收集
# ──────────────────────────────────────────────────────────────
BASELINES = {
    # (display_name, dataset, baseline_acc, baseline_flops_M, baseline_params_M)
    'resnet32':    ('ResNet-32',    'CIFAR-10',           92.83,  69.1,   0.46),
    'resnet56':    ('ResNet-56',    'CIFAR-10',           93.03, 127.9,   0.86),
    'resnet110':   ('ResNet-110',   'CIFAR-10',           93.81, 256.9,   1.73),
    'vgg16':       ('VGG-16-BN',    'CIFAR-10',           93.61, 314.4,  14.73),
    'mobilenetv2': ('MobileNetV2',  'CIFAR-10',           94.15,  63.5,   2.30),
    'vgg19':       ('VGG-19-BN',    'CIFAR-100',          72.81, 402.0,  20.09),
    'resnet34':    ('ResNet-34',    'Tiny-ImageNet',      50.45, 300.4,  21.39),
    'resnet50':    ('ResNet-50',    'Tiny-ImageNet',      51.07, 337.7,  23.92),
    # Transformer — baseline_acc 运行时从 checkpoint 读取
    'vit_small':   ('ViT-Small',   TRANSFORMER_DATASET,   0.0,  4240.0, 21.65),
    'deit_small':  ('DeiT-Small',  TRANSFORMER_DATASET,   0.0,  4240.0, 21.65),
    'swin_tiny':   ('Swin-Tiny',   TRANSFORMER_DATASET,   0.0,  4370.0, 27.65),
}

def _build_path_map():
    pmap = {}
    methods = ['magnitude', 'taylor', 'isomorphic', 'slimming', 'dmc']

    # CIFAR-10: resnet32 / resnet110 / vgg16 / mobilenetv2
    for model in ['resnet32', 'resnet110', 'vgg16', 'mobilenetv2']:
        folder = {'resnet32': 'cifar10_resnet32', 'resnet110': 'cifar10_resnet110',
                  'vgg16': 'cifar10_vgg16', 'mobilenetv2': 'cifar10_mobilenetv2'}[model]
        for m in methods:
            for r in ['p30', 'p50', 'p70', 'p85']:
                pmap[(model, m, r)] = f'results/{folder}/{m}_{r}/prune_stats.json'

    # CIFAR-10: resnet56（slimming 在旧路径，其余统一路径）
    for m in ['magnitude', 'taylor', 'isomorphic', 'dmc']:
        for r in ['p30', 'p50', 'p70', 'p85']:
            pmap[('resnet56', m, r)] = f'results/cifar10_resnet56/{m}_{r}/prune_stats.json'
    for r in ['p30', 'p50', 'p70', 'p85']:
        pmap[('resnet56', 'slimming', r)] = f'results/cifar10_resnet56/slimming_{r}/prune_stats.json'

    # CIFAR-100: vgg19
    for m in methods:
        for r in ['p30', 'p50', 'p70', 'p85']:
            pmap[('vgg19', m, r)] = f'results/cifar100_vgg19/{m}_{r}/prune_stats.json'

    # Tiny-ImageNet CNN: resnet34 / resnet50
    for model in ['resnet34', 'resnet50']:
        folder = f'tinyimagenet/{model}'
        for m in methods:
            for r in ['p30', 'p50', 'p70']:
                pmap[(model, m, r)] = f'results/{folder}/{m}_{r}/prune_stats.json'

    # Tiny-ImageNet Transformer: magnitude / taylor / dmc（无 slimming / isomorphic）
    for model in ['vit_small', 'deit_small', 'swin_tiny']:
        folder = f'tinyimagenet/{model}'
        for m in ['magnitude', 'taylor', 'dmc']:
            for r in ['p30', 'p50', 'p70']:
                pmap[(model, m, r)] = f'results/{folder}/{m}_{r}/prune_stats.json'

    return pmap


_TRANSFORMER_BASELINE_ACC_CACHE = {}

def _get_transformer_baseline_acc(model_key):
    if model_key in _TRANSFORMER_BASELINE_ACC_CACHE:
        return _TRANSFORMER_BASELINE_ACC_CACHE[model_key]
    ckpt_path = f'results/tinyimagenet/{model_key}/baseline/checkpoint_best.pth'
    if not os.path.exists(ckpt_path):
        return 0.0
    try:
        import torch
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        acc = float(ckpt.get('best_acc', 0.0))
    except Exception:
        acc = 0.0
    _TRANSFORMER_BASELINE_ACC_CACHE[model_key] = acc
    return acc


def load_all_results():
    pmap = _build_path_map()
    transformer_models = {'vit_small', 'deit_small', 'swin_tiny'}
    records = []
    for (model, method, ratio), path in pmap.items():
        if not os.path.exists(path):
            continue
        s = json.load(open(path))
        bl = list(BASELINES[model])
        if model in transformer_models:
            bl[2] = _get_transformer_baseline_acc(model)
        records.append({
            'model_key':       model,
            'model':           bl[0],
            'dataset':         bl[1],
            'method':          method,
            'ratio':           ratio,
            'ratio_num':       int(ratio[1:]) / 100,
            'baseline_acc':    bl[2],
            'acc':             s['acc_after_finetune'],
            'acc_drop':        s['acc_drop'],
            'flops_before_M':  s['flops_before'] / 1e6,
            'flops_after_M':   s['flops_after'] / 1e6,
            'flops_red_pct':   s['flops_reduction_pct'],
            'params_before_M': s['params_before'] / 1e6,
            'params_after_M':  s['params_after'] / 1e6,
            'params_red_pct':  s['params_reduction_pct'],
        })
    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────
# 通用工具
# ──────────────────────────────────────────────────────────────
def _legend_elements(methods=None):
    methods = methods or list(METHOD_COLORS)
    return [Line2D([0], [0], marker=METHOD_MARKERS[m], color='w',
                   markerfacecolor=METHOD_COLORS[m], markersize=9,
                   label=METHOD_LABELS[m])
            for m in methods if m in METHOD_COLORS]


def savefig(fig, path, dpi=300):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  saved → {path}')


def _bar_label(ax, bar, v, fontsize=9, rotation=0):
    if np.isnan(v):
        return
    ylim = ax.get_ylim()
    pad = abs(ylim[1] - ylim[0]) * 0.015
    if v >= 0:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + pad,
                f'{v:.1f}', ha='center', va='bottom', fontsize=fontsize,
                color='#333333', rotation=rotation)
    else:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - pad,
                f'{v:.1f}', ha='center', va='top', fontsize=fontsize,
                color='#333333', rotation=rotation)


def _auto_ylim(ax, all_vals, margin=0.20):
    finite = [v for v in all_vals if not np.isnan(v)]
    if not finite:
        return
    lo, hi = min(finite), max(finite)
    lo = min(lo, 0)
    hi = max(hi, 0)
    span = hi - lo if hi > lo else 1
    ax.set_ylim(lo - span * margin, hi + span * margin)
    ax.axhline(0, color='#555555', linewidth=0.8, alpha=0.6, zorder=1)


def _model_short(name):
    return (name.replace('MobileNetV2', 'MNv2')
                .replace('VGG-16-BN', 'VGG-16')
                .replace('VGG-19-BN', 'VGG-19'))


# ──────────────────────────────────────────────────────────────
# 图 1: Accuracy vs FLOPs Scatter（4 子图，每数据集一个）
# ──────────────────────────────────────────────────────────────
def fig_acc_flops_scatter(df, out_dir):
    datasets = ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet', TRANSFORMER_DATASET]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), squeeze=False)
    fig.suptitle('剪枝后精度与计算量（FLOPs）关系散点图', fontsize=14, fontweight='bold', y=1.01)

    tr_models = {'vit_small', 'deit_small', 'swin_tiny'}
    axes_flat = axes.flatten()
    for idx, ds in enumerate(datasets):
        ax = axes_flat[idx]
        sub = df[df['dataset'] == ds]
        letter = SUBPLOT_LETTERS[idx]
        cn_label = DS_CN.get(ds, ds)
        if sub.empty:
            ax.set_visible(False)
            continue
        # Baselines
        seen_bl = False
        for mk in sub['model_key'].unique():
            bl = list(BASELINES[mk])
            if mk in tr_models:
                bl[2] = _get_transformer_baseline_acc(mk)
            ax.scatter(bl[3], bl[2], marker='*', s=180, color='black', zorder=6,
                       label='Baseline' if not seen_bl else None)
            seen_bl = True
        # Pruned
        for method in METHOD_COLORS:
            msub = sub[sub['method'] == method]
            if msub.empty:
                continue
            ax.scatter(msub['flops_after_M'], msub['acc'],
                       c=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                       s=55, alpha=0.80, label=METHOD_LABELS[method], zorder=4,
                       edgecolors='none')
        ax.set_xlabel('FLOPs (M)', fontsize=13)
        ax.set_ylabel('Accuracy (%)', fontsize=13)
        ax.set_title(f'({letter}) {cn_label}', fontsize=14)
        if ds == 'CIFAR-10':
            ax.set_xscale('log')
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

    handles = ([Line2D([0], [0], marker='*', color='w', markerfacecolor='black',
                       markersize=11, label='Baseline')]
               + _legend_elements())
    fig.legend(handles=handles, loc='lower center', ncol=6,
               bbox_to_anchor=(0.5, -0.04), frameon=True, fontsize=12)
    fig.tight_layout()
    savefig(fig, f'{out_dir}/fig1_acc_vs_flops_scatter.png')


# ──────────────────────────────────────────────────────────────
# 图 2: Accuracy Drop vs FLOPs Reduction（折线图，每 dataset 一张）
# ──────────────────────────────────────────────────────────────
def fig_acc_drop_vs_ratio(df, out_dir):
    CN_DS_TITLE = {
        'CIFAR-10':          'CIFAR-10 — 精度损失与FLOPs压缩率关系',
        'CIFAR-100':         'CIFAR-100 — 精度损失与FLOPs压缩率关系',
        'Tiny-ImageNet':     'Tiny-ImageNet（CNN）— 精度损失与FLOPs压缩率关系',
        TRANSFORMER_DATASET: 'Tiny-ImageNet（Transformer）— 精度损失与FLOPs压缩率关系',
    }
    for ds in df['dataset'].unique():
        sub = df[df['dataset'] == ds].copy()
        models = sub['model'].unique()
        n = len(models)
        ncols = min(2, n)
        nrows = (n + ncols - 1) // ncols
        fw = 8.0 if n == 1 else 5.0 * ncols
        fh = 6.0 if n == 1 else 5.5 * nrows
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(fw, fh),
                                 squeeze=False)
        fig.suptitle(CN_DS_TITLE.get(ds, ds), fontsize=15, fontweight='bold', y=1.02)

        for idx, model in enumerate(models):
            ax = axes[idx // ncols][idx % ncols]
            letter = SUBPLOT_LETTERS[idx]
            msub = sub[sub['model'] == model]
            for method in METHOD_COLORS:
                mdata = msub[msub['method'] == method].sort_values('flops_red_pct')
                if mdata.empty:
                    continue
                ax.plot(mdata['flops_red_pct'], mdata['acc_drop'],
                        color=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                        linewidth=1.8, markersize=7, label=METHOD_LABELS[method],
                        zorder=3)
            ax.set_title(f'({letter}) {_model_short(model)}', fontsize=13)
            ax.set_xlabel('FLOPs Reduction (%)', fontsize=12)
            ax.set_ylabel('Accuracy Drop (%)', fontsize=12)
            ax.axhline(0, color='#555555', linewidth=0.8, linestyle='--', alpha=0.5)

        for idx in range(len(models), nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        active_methods = [m for m in METHOD_COLORS if not sub[sub['method'] == m].empty]
        ncol_legend = len(active_methods)
        fig.legend(handles=_legend_elements(active_methods), loc='lower center',
                   ncol=ncol_legend,
                   bbox_to_anchor=(0.5, -0.06), frameon=True, fontsize=12)
        fig.tight_layout()
        ds_tag = ds.lower().replace('-', '').replace(' ', '_').replace('(', '').replace(')', '')
        savefig(fig, f'{out_dir}/fig2_acc_drop_{ds_tag}.png')


# ──────────────────────────────────────────────────────────────
# 图 3: 方法横向对比柱状图（每 dataset 一张，4 压缩率子图）
# ──────────────────────────────────────────────────────────────
def fig_method_bar(df, out_dir):
    CN_DS_TITLE = {
        'CIFAR-10':          'CIFAR-10 — 各方法精度损失对比',
        'CIFAR-100':         'CIFAR-100 — 各方法精度损失对比',
        'Tiny-ImageNet':     'Tiny-ImageNet（CNN）— 各方法精度损失对比',
        TRANSFORMER_DATASET: 'Tiny-ImageNet（Transformer）— 各方法精度损失对比',
    }
    for ds in df['dataset'].unique():
        sub = df[df['dataset'] == ds]
        ratios = sorted(sub['ratio'].unique(), key=lambda x: int(x[1:]))
        all_methods = list(METHOD_COLORS)
        active_methods = [m for m in all_methods if not sub[sub['method'] == m].empty]

        model_order = (sub.groupby('model')['flops_red_pct'].mean()
                       .sort_values().index.tolist())

        n_ratios = len(ratios)
        # 最多2列，超过2个时折行
        ncols = min(2, n_ratios)
        nrows = (n_ratios + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(7.0 * ncols, 7.0 * nrows),
                                 sharey=False, squeeze=False)
        fig.suptitle(CN_DS_TITLE.get(ds, ds), fontsize=15, fontweight='bold', y=1.02)

        for r_idx, ratio in enumerate(ratios):
            ax = axes[r_idx // ncols][r_idx % ncols]
            letter = SUBPLOT_LETTERS[r_idx]
            rsub = sub[sub['ratio'] == ratio]
            x = np.arange(len(model_order))
            w = 0.80 / len(active_methods)
            all_vals = []
            bar_data = []
            for i, method in enumerate(active_methods):
                vals = []
                for model in model_order:
                    row = rsub[(rsub['model'] == model) & (rsub['method'] == method)]
                    vals.append(row['acc_drop'].values[0] if not row.empty else np.nan)
                all_vals.extend(vals)
                bar_data.append((i, method, vals))

            bars_drawn = []
            for i, method, vals in bar_data:
                offset = (i - len(active_methods) / 2 + 0.5) * w
                bars = ax.bar(x + offset, vals, w,
                              color=METHOD_COLORS[method], alpha=0.85,
                              label=METHOD_LABELS[method], zorder=2)
                bars_drawn.append((bars, vals))

            _auto_ylim(ax, all_vals, margin=0.30)

            for bars, vals in bars_drawn:
                for bar, v in zip(bars, vals):
                    _bar_label(ax, bar, v, fontsize=9, rotation=90)

            ax.set_title(f'({letter}) 剪枝率 {RATIO_LABELS[ratio]}', fontsize=13)
            ax.set_xticks(x)
            ax.set_xticklabels([_model_short(m) for m in model_order],
                               rotation=35, ha='right', fontsize=11)
            ax.set_ylabel('Accuracy Drop (%)', fontsize=12)

        # 隐藏多余子图
        for r_idx in range(n_ratios, nrows * ncols):
            axes[r_idx // ncols][r_idx % ncols].set_visible(False)

        legend_elems = [e for e in _legend_elements()
                        if any(e.get_label() == METHOD_LABELS[m] for m in active_methods)]
        fig.legend(handles=legend_elems, loc='lower center',
                   ncol=len(active_methods),
                   bbox_to_anchor=(0.5, -0.04), frameon=True, fontsize=12)
        fig.tight_layout()
        ds_tag = ds.lower().replace('-', '').replace(' ', '_').replace('(', '').replace(')', '')
        savefig(fig, f'{out_dir}/fig3_method_bar_{ds_tag}.png')


# ──────────────────────────────────────────────────────────────
# 图 4: Pareto 前沿（Accuracy vs FLOPs）
# ──────────────────────────────────────────────────────────────
def _pareto_front(pts):
    pts = sorted(pts, key=lambda x: x[0])
    front, best_acc = [], -1
    for p in pts:
        if p[1] > best_acc:
            front.append(p)
            best_acc = p[1]
    return front


def fig_pareto(df, out_dir):
    datasets = ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet', TRANSFORMER_DATASET]
    datasets = [d for d in datasets if d in df['dataset'].values]
    n = len(datasets)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6.0 * ncols, 5.5 * nrows),
                             squeeze=False)
    fig.suptitle('效率-精度帕累托前沿', fontsize=16, fontweight='bold', y=1.01)
    tr_models = {'vit_small', 'deit_small', 'swin_tiny'}
    axes_flat = axes.flatten()

    for idx, ds in enumerate(datasets):
        ax = axes_flat[idx]
        letter = SUBPLOT_LETTERS[idx]
        cn_label = DS_CN.get(ds, ds)
        sub = df[df['dataset'] == ds]
        for method in METHOD_COLORS:
            msub = sub[sub['method'] == method]
            if msub.empty:
                continue
            pts = list(zip(msub['flops_after_M'], msub['acc']))
            front = _pareto_front(pts)
            fx, fy = zip(*front)
            ax.scatter(msub['flops_after_M'], msub['acc'],
                       c=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                       s=45, alpha=0.45, zorder=3, edgecolors='none')
            ax.plot(fx, fy, color=METHOD_COLORS[method], linewidth=2.2,
                    alpha=0.9, zorder=4, label=METHOD_LABELS[method])

        seen_bl = False
        for mk in sub['model_key'].unique():
            bl = list(BASELINES[mk])
            if mk in tr_models:
                bl[2] = _get_transformer_baseline_acc(mk)
            ax.scatter(bl[3], bl[2], marker='*', s=180, color='black', zorder=6,
                       label='Baseline' if not seen_bl else None)
            seen_bl = True

        ax.set_xlabel('FLOPs (M)', fontsize=13)
        ax.set_ylabel('Accuracy (%)', fontsize=13)
        ax.set_title(f'({letter}) {cn_label}', fontsize=13)

    for idx in range(n, nrows * ncols):
        axes_flat[idx].set_visible(False)

    handles = ([Line2D([0], [0], marker='*', color='w', markerfacecolor='black',
                       markersize=11, label='Baseline')]
               + _legend_elements())
    fig.legend(handles=handles, loc='lower center', ncol=6,
               bbox_to_anchor=(0.5, -0.04), frameon=True, fontsize=12)
    fig.tight_layout()
    savefig(fig, f'{out_dir}/fig4_pareto_frontier.png')


# ──────────────────────────────────────────────────────────────
# 图 5: 热力图 — 各方法在不同模型 acc_drop（p50）
# ──────────────────────────────────────────────────────────────
def fig_heatmap(df, out_dir):
    for ds in df['dataset'].unique():
        sub = df[(df['dataset'] == ds) & (df['ratio'] == 'p50')]
        if sub.empty:
            continue

        all_methods = list(METHOD_COLORS)
        models = sub['model'].unique().tolist()

        matrix_full = np.full((len(all_methods), len(models)), np.nan)
        for i, m in enumerate(all_methods):
            for j, mo in enumerate(models):
                row = sub[(sub['method'] == m) & (sub['model'] == mo)]
                if not row.empty:
                    matrix_full[i, j] = row['acc_drop'].values[0]

        active_mask = [not np.all(np.isnan(matrix_full[i]))
                       for i in range(len(all_methods))]
        active_methods = [m for m, keep in zip(all_methods, active_mask) if keep]
        matrix = matrix_full[active_mask]

        finite_vals = matrix[~np.isnan(matrix)]
        if len(finite_vals) == 0:
            continue
        vmax = max(abs(finite_vals.min()), abs(finite_vals.max()))
        vmin = -vmax
        ds_label = ds.replace(TRANSFORMER_DATASET, 'Tiny-ImageNet (Transformer)')
        ds_tag = ds.lower().replace('-', '').replace(' ', '_').replace('(', '').replace(')', '')

        # Single-model: horizontal bar chart (heatmap degenerates to a single column)
        if len(models) == 1:
            model_name = models[0]
            cmap = plt.cm.get_cmap('RdYlGn_r')
            norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
            vals = [matrix[i, 0] for i in range(len(active_methods))]
            labels = [METHOD_LABELS[m] for m in active_methods]
            bar_colors = [cmap(norm(v)) if not np.isnan(v) else '#cccccc' for v in vals]
            y_pos = np.arange(len(labels))

            fig, ax = plt.subplots(figsize=(8, 4.5))
            bars = ax.barh(y_pos, vals, color=bar_colors, height=0.55,
                           edgecolor='#888888', linewidth=0.5, zorder=2)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=13)
            ax.set_xlabel('Accuracy Drop (%)', fontsize=13)
            ax.axvline(0, color='#555555', linewidth=1.0, alpha=0.7, zorder=1)

            x_rng = max(abs(v) for v in vals if not np.isnan(v))
            ax.set_xlim(-x_rng * 1.35, x_rng * 1.35)
            pad = x_rng * 0.05
            for bar, v in zip(bars, vals):
                if np.isnan(v):
                    continue
                w = bar.get_width()
                if w >= 0:
                    ax.text(w + pad, bar.get_y() + bar.get_height() / 2,
                            f'{v:+.2f}%', va='center', ha='left',
                            fontsize=12, fontweight='bold', color='#222222')
                else:
                    ax.text(w - pad, bar.get_y() + bar.get_height() / 2,
                            f'{v:+.2f}%', va='center', ha='right',
                            fontsize=12, fontweight='bold', color='#222222')

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, shrink=0.85, pad=0.02)
            cbar.set_label('Accuracy Drop (%)', fontsize=12)
            cbar.ax.axhline(0, color='black', linewidth=1.2)
            cn_ds = DS_CN.get(ds, ds_label)
            ax.set_title(f'{cn_ds} — 精度损失热力图（剪枝率50%）'
                         f'\n{_model_short(model_name)}', fontsize=14)
            fig.tight_layout()
            savefig(fig, f'{out_dir}/fig5_heatmap_{ds_tag}.png')
            continue

        # Multi-model: standard heatmap
        fig_w = max(7, len(models) * 1.5)
        fig_h = max(3.5, len(active_methods) * 1.0)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto',
                       vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label('Accuracy Drop (%)', fontsize=12)
        cbar.ax.axhline(0, color='black', linewidth=1.2)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_model_short(m) for m in models],
                           rotation=30, ha='right', fontsize=12)
        ax.set_yticks(range(len(active_methods)))
        ax.set_yticklabels([METHOD_LABELS[m] for m in active_methods], fontsize=12)

        cn_ds = DS_CN.get(ds, ds_label)
        ax.set_title(f'{cn_ds} — 精度损失热力图（剪枝率50%）', fontsize=14)

        for i in range(len(active_methods)):
            for j in range(len(models)):
                v = matrix[i, j]
                if np.isnan(v):
                    continue
                txt_color = 'white' if abs(v) > vmax * 0.55 else '#222222'
                ax.text(j, i, f'{v:+.2f}', ha='center', va='center',
                        fontsize=11, color=txt_color, fontweight='bold')

        fig.tight_layout()
        savefig(fig, f'{out_dir}/fig5_heatmap_{ds_tag}.png')


# ──────────────────────────────────────────────────────────────
# 图 6: 跨数据集泛化对比（p50 均值 acc_drop）
# ──────────────────────────────────────────────────────────────
def fig_cross_dataset(df, out_dir):
    sub = df[df['ratio'] == 'p50']
    all_methods = list(METHOD_COLORS)
    datasets = ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet', TRANSFORMER_DATASET]
    ds_labels = ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet\n(CNN)', 'Tiny-ImageNet\n(Transformer)']

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(datasets))
    w = 0.80 / len(all_methods)

    all_vals_flat = []
    bars_drawn = []
    active_methods = [m for m in all_methods if not sub[sub['method'] == m].empty]

    for i, method in enumerate(active_methods):
        vals = []
        for ds in datasets:
            dsub = sub[(sub['method'] == method) & (sub['dataset'] == ds)]
            vals.append(dsub['acc_drop'].mean() if not dsub.empty else np.nan)
        offset = (i - len(active_methods) / 2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w,
                      color=METHOD_COLORS[method], alpha=0.85,
                      label=METHOD_LABELS[method], zorder=2)
        bars_drawn.append((bars, vals))
        all_vals_flat.extend(vals)

    _auto_ylim(ax, all_vals_flat, margin=0.18)

    for bars, vals in bars_drawn:
        for bar, v in zip(bars, vals):
            _bar_label(ax, bar, v, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=13)
    ax.set_ylabel('Mean Accuracy Drop (%)  @  Pruning Ratio 50%', fontsize=13)
    ax.set_title('跨数据集泛化 — 各方法平均精度损失（剪枝率50%）', fontsize=14)
    ax.legend(fontsize=12, loc='upper right')
    fig.tight_layout()
    savefig(fig, f'{out_dir}/fig6_cross_dataset.png')


# ──────────────────────────────────────────────────────────────
# 图 7: Accuracy vs Parameters Scatter
# ──────────────────────────────────────────────────────────────
def fig_acc_params_scatter(df, out_dir):
    datasets = ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet', TRANSFORMER_DATASET]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), squeeze=False)
    fig.suptitle('剪枝后精度与参数量关系散点图',
                 fontsize=14, fontweight='bold', y=1.01)
    tr_models = {'vit_small', 'deit_small', 'swin_tiny'}
    axes_flat = axes.flatten()

    for idx, ds in enumerate(datasets):
        ax = axes_flat[idx]
        letter = SUBPLOT_LETTERS[idx]
        cn_label = DS_CN.get(ds, ds)
        sub = df[df['dataset'] == ds]
        if sub.empty:
            ax.set_visible(False)
            continue
        seen_bl = False
        for mk in sub['model_key'].unique():
            bl = list(BASELINES[mk])
            if mk in tr_models:
                bl[2] = _get_transformer_baseline_acc(mk)
            ax.scatter(bl[4], bl[2], marker='*', s=180, color='black', zorder=6,
                       label='Baseline' if not seen_bl else None)
            seen_bl = True
        for method in METHOD_COLORS:
            msub = sub[sub['method'] == method]
            if msub.empty:
                continue
            ax.scatter(msub['params_after_M'], msub['acc'],
                       c=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                       s=55, alpha=0.80, zorder=4, edgecolors='none')
        ax.set_xlabel('Parameters (M)', fontsize=13)
        ax.set_ylabel('Accuracy (%)', fontsize=13)
        ax.set_title(f'({letter}) {cn_label}', fontsize=14)
        if ds == 'CIFAR-10':
            ax.set_xscale('log')
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

    handles = ([Line2D([0], [0], marker='*', color='w', markerfacecolor='black',
                       markersize=11, label='Baseline')]
               + _legend_elements())
    fig.legend(handles=handles, loc='lower center', ncol=6,
               bbox_to_anchor=(0.5, -0.04), frameon=True, fontsize=12)
    fig.tight_layout()
    savefig(fig, f'{out_dir}/fig7_acc_vs_params_scatter.png')


# ──────────────────────────────────────────────────────────────
# 图 8: Transformer vs CNN 精度损失对比（Tiny-ImageNet）
# ──────────────────────────────────────────────────────────────
def fig_transformer_vs_cnn(df, out_dir):
    tr_ds  = TRANSFORMER_DATASET
    cnn_ds = 'Tiny-ImageNet'
    sub_tr  = df[df['dataset'] == tr_ds]
    sub_cnn = df[df['dataset'] == cnn_ds]
    if sub_tr.empty:
        return

    ratios  = ['p30', 'p50', 'p70']
    methods = ['magnitude', 'taylor']

    TR_COLOR  = '#3949AB'
    CNN_COLOR = '#D84315'

    fig, axes = plt.subplots(len(ratios), len(methods),
                             figsize=(5.5 * len(methods), 5.2 * len(ratios)),
                             sharey='col', squeeze=False)
    fig.suptitle('Transformer与CNN精度损失对比（Tiny-ImageNet）',
                 fontsize=15, fontweight='bold', y=1.02)

    for col_idx, method in enumerate(methods):
        all_vals_col = []
        for ratio in ratios:
            tr  = sub_tr[(sub_tr['method'] == method) & (sub_tr['ratio'] == ratio)]
            cnn = sub_cnn[(sub_cnn['method'] == method) & (sub_cnn['ratio'] == ratio)]
            all_vals_col.extend(list(tr['acc_drop'].values) + list(cnn['acc_drop'].values))

        for row_idx, ratio in enumerate(ratios):
            ax = axes[row_idx][col_idx]
            letter = SUBPLOT_LETTERS[row_idx * len(methods) + col_idx]
            tr  = sub_tr[(sub_tr['method'] == method) & (sub_tr['ratio'] == ratio)].sort_values('model')
            cnn = sub_cnn[(sub_cnn['method'] == method) & (sub_cnn['ratio'] == ratio)].sort_values('model')

            tr_models  = list(tr['model'].values)
            cnn_models = list(cnn['model'].values)
            tr_drops   = list(tr['acc_drop'].values)
            cnn_drops  = list(cnn['acc_drop'].values)

            all_models = tr_models + [''] + cnn_models
            all_drops  = tr_drops + [np.nan] + cnn_drops
            colors = ([TR_COLOR]  * len(tr_models)
                      + ['white']
                      + [CNN_COLOR] * len(cnn_models))

            x = np.arange(len(all_models))
            bars = ax.bar(x, all_drops, color=colors, alpha=0.85, width=0.65,
                          edgecolor='white', linewidth=0.5, zorder=2)

            _auto_ylim(ax, all_vals_col, margin=0.22)

            for bar, v in zip(bars, all_drops):
                if not np.isnan(v):
                    _bar_label(ax, bar, v, fontsize=10)

            ax.set_title(f'({letter}) {METHOD_LABELS[method]} — 剪枝率{RATIO_LABELS[ratio]}', fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels([_model_short(m) for m in all_models],
                               rotation=35, ha='right', fontsize=11)
            ax.set_ylabel('Accuracy Drop (%)\n(positive = loss,  negative = gain)', fontsize=11)

            sep = len(tr_models) + 0.5
            ax.axvline(sep, color='#888888', linewidth=1.2, linestyle='--', alpha=0.6)
            ylim = ax.get_ylim()
            label_y = ylim[0] + (ylim[1] - ylim[0]) * 0.04
            ax.text(sep - 0.5, label_y, 'Transformer',
                    ha='right', va='bottom', fontsize=10, color=TR_COLOR, style='italic')
            ax.text(sep + 0.5, label_y, 'CNN',
                    ha='left',  va='bottom', fontsize=10, color=CNN_COLOR, style='italic')

    tr_patch  = mpatches.Patch(color=TR_COLOR,  alpha=0.85, label='Transformer (ViT/DeiT/Swin)')
    cnn_patch = mpatches.Patch(color=CNN_COLOR, alpha=0.85, label='CNN (ResNet-34/50)')
    zero_line = Line2D([0], [0], color='#555555', linewidth=1.2,
                       linestyle='--', label='Zero Drop (Baseline)')
    fig.legend(handles=[tr_patch, cnn_patch, zero_line],
               loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.05), frameon=True, fontsize=12)
    fig.tight_layout()
    savefig(fig, f'{out_dir}/fig8_transformer_vs_cnn.png')


# ──────────────────────────────────────────────────────────────
# CSV 汇总表
# ──────────────────────────────────────────────────────────────
def export_csv(df, out_dir):
    cols = ['dataset', 'model', 'method', 'ratio',
            'baseline_acc', 'acc', 'acc_drop',
            'flops_before_M', 'flops_after_M', 'flops_red_pct',
            'params_before_M', 'params_after_M', 'params_red_pct']
    df[cols].sort_values(['dataset', 'model', 'method', 'ratio']).to_csv(
        f'{out_dir}/all_results.csv', index=False, float_format='%.4f')
    print(f'  saved → {out_dir}/all_results.csv')

    pivot = df.pivot_table(
        index=['dataset', 'model', 'ratio'], columns='method',
        values='acc_drop', aggfunc='first').round(2)
    pivot.to_csv(f'{out_dir}/pivot_acc_drop.csv', float_format='%.2f')
    print(f'  saved → {out_dir}/pivot_acc_drop.csv')

    pivot_f = df.pivot_table(
        index=['dataset', 'model', 'ratio'], columns='method',
        values='flops_red_pct', aggfunc='first').round(1)
    pivot_f.to_csv(f'{out_dir}/pivot_flops_reduction.csv', float_format='%.1f')
    print(f'  saved → {out_dir}/pivot_flops_reduction.csv')


# ──────────────────────────────────────────────────────────────
# 控制台汇总
# ──────────────────────────────────────────────────────────────
def print_summary(df):
    print('\n' + '=' * 72)
    print('Experiment Summary')
    print('=' * 72)
    for ds in ['CIFAR-10', 'CIFAR-100', 'Tiny-ImageNet', TRANSFORMER_DATASET]:
        sub = df[df['dataset'] == ds]
        print(f'\n▶ {ds}  ({len(sub)} records)')
        print(f'  {"Model":<14} {"Method":<12} {"Ratio":<6} '
              f'{"Acc":>7} {"Drop":>7} {"FLOPs↓":>8} {"Params↓":>8}')
        print('  ' + '-' * 62)
        for _, row in sub.sort_values(['model', 'method', 'ratio']).iterrows():
            print(f'  {row["model"]:<14} {row["method"]:<12} {row["ratio"]:<6} '
                  f'{row["acc"]:>6.2f}% {row["acc_drop"]:>+6.2f}% '
                  f'{row["flops_red_pct"]:>7.1f}% {row["params_red_pct"]:>7.1f}%')

    print('\n' + '=' * 72)
    print('Mean Accuracy Drop @ p50 by Method')
    print('=' * 72)
    p50 = df[df['ratio'] == 'p50']
    for method in METHOD_COLORS:
        msub = p50[p50['method'] == method]
        if not msub.empty:
            print(f'  {METHOD_LABELS[method]:<14}: mean={msub["acc_drop"].mean():+.2f}%  '
                  f'min={msub["acc_drop"].min():+.2f}%  '
                  f'max={msub["acc_drop"].max():+.2f}%')


# ──────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/figures', help='output directory for figures')
    args = parser.parse_args()

    print('Loading experiment results...')
    df = load_all_results()
    print(f'Loaded {len(df)} records')

    print_summary(df)

    print(f'\nGenerating figures → {args.out}/')
    fig_acc_flops_scatter(df, args.out)
    fig_acc_drop_vs_ratio(df, args.out)
    fig_method_bar(df, args.out)
    fig_pareto(df, args.out)
    fig_heatmap(df, args.out)
    fig_cross_dataset(df, args.out)
    fig_acc_params_scatter(df, args.out)
    fig_transformer_vs_cnn(df, args.out)
    export_csv(df, args.out)

    print('\nAll done!')


if __name__ == '__main__':
    main()
