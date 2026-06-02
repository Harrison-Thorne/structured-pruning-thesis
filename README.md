# 结构化神经网络剪枝方法比较研究

**南京航空航天大学 · 软件工程 · 本科毕业设计**

在统一实验框架下，系统比较 5 种结构化剪枝方法在 CNN 与 Transformer 模型上的精度-效率权衡，覆盖 3 个数据集、11 个模型架构，共 177 组实验记录。

---

## 实验规模

| 维度 | 内容 |
|------|------|
| 数据集 | CIFAR-10 · CIFAR-100 · Tiny-ImageNet |
| CNN 模型 | ResNet-32/56/110 · VGG-16/19-BN · MobileNetV2 · ResNet-34/50 |
| Transformer 模型 | DeiT-Small · ViT-Small · Swin-Tiny |
| 剪枝方法 | Slimming · Magnitude · Taylor · Isomorphic · DMC |
| 压缩率档位 | 30% · 50% · 70% · 85% |
| 实验总量 | **177 组** |

---

## 目录结构

```
pruning_project/
├── configs/                          # YAML 超参配置
│   ├── cifar10_resnet*.yaml          # CIFAR-10 各模型配置
│   ├── cifar100_vgg19_*.yaml         # CIFAR-100 配置
│   ├── tinyimagenet_*.yaml           # Tiny-ImageNet baseline 配置
│   └── tp_*.yaml                     # torch-pruning 剪枝配置
│
├── models/                           # 模型定义
│   ├── resnet_cifar.py               # ResNet-32/56/110（CIFAR 专用）
│   ├── vgg_cifar.py                  # VGG-16/19-BN（CIFAR 专用）
│   ├── mobilenetv2_cifar.py          # MobileNetV2（stride=1 首层）
│   ├── resnet_imagenet.py            # ResNet-34/50（Tiny-ImageNet 64×64）
│   └── transformer_tinyimagenet.py   # DeiT / ViT / Swin（timm 加载）
│
├── pruners/                          # 剪枝算法实现
│   ├── slimming.py                   # ResNet 自定义 Slimming（shortcut 对齐）
│   ├── slimming_vgg.py               # VGG 自定义 Slimming
│   ├── slimming_mobilenetv2.py       # MobileNetV2 自定义 Slimming
│   ├── torch_pruning_runner.py       # torch-pruning 统一接口（4 种方法）
│   └── transformer_pruner.py        # Transformer 剪枝（注意力头 + FFN）
│
├── utils/
│   ├── trainer.py                    # 训练、评估、日志
│   ├── metrics.py                    # FLOPs/Params 计算（thop）
│   └── visualize.py                  # 可视化辅助
│
├── train_baseline.py                 # CIFAR baseline 训练
├── train_slimming.py                 # Network Slimming 三阶段流水线
├── train_tp.py                       # CIFAR torch-pruning 入口
├── train_tinyimagenet_baseline.py    # Tiny-ImageNet CNN baseline
├── train_tp_tinyimagenet.py          # Tiny-ImageNet CNN 剪枝
├── train_transformer_baseline.py     # Transformer baseline
├── train_tp_transformer.py           # Transformer 剪枝
├── analyze_all.py                    # 统一分析：生成图表 + CSV
│
├── scripts/
│   └── prepare_tinyimagenet.py       # Tiny-ImageNet 数据集准备
│
├── results/                          # 实验结果（JSON + 图表，.pth 不入库）
│   ├── cifar10_*/                    # CIFAR-10 各模型结果
│   ├── cifar100_vgg19/               # CIFAR-100 结果
│   ├── tinyimagenet/                 # Tiny-ImageNet 结果
│   └── figures/                     # 论文图表（PNG）+ 汇总 CSV
│
└── thesis/                           # 论文材料
    ├── paper/                        # 各章节 Markdown 草稿
    ├── figures/                      # 论文用图
    └── tables/                       # 论文用表
```

---

## 环境配置

**Python 3.10+ / PyTorch 2.x**

```bash
pip install -r requirements.txt
```

主要依赖：`torch` · `torchvision` · `torch-pruning` · `timm` · `thop` · `datasets`（HuggingFace）

---

## 使用方法

### 1. 训练 Baseline

```bash
# CIFAR-10（以 ResNet-56 为例）
python train_baseline.py --config configs/cifar10_resnet56_baseline.yaml

# CIFAR-100 VGG-19
python train_baseline.py --config configs/cifar100_vgg19_baseline.yaml

# Tiny-ImageNet CNN（ResNet-34 / ResNet-50）
python train_tinyimagenet_baseline.py --config configs/tinyimagenet_resnet34_baseline.yaml

# Tiny-ImageNet Transformer（DeiT / ViT / Swin）
python train_transformer_baseline.py --config configs/tinyimagenet_deit_baseline.yaml
```

### 2. 剪枝实验

```bash
# CIFAR Network Slimming（含稀疏训练 → 剪枝 → 微调）
python train_slimming.py --config configs/cifar10_resnet56_slimming.yaml

# CIFAR torch-pruning（Magnitude / Taylor / Isomorphic / DMC）
python train_tp.py --config configs/tp_cifar10_resnet56.yaml --method taylor --prune_ratio 0.5

# Tiny-ImageNet CNN 剪枝（含断点续传）
bash run_tp_tinyimagenet_resnet34.sh
bash run_tp_tinyimagenet_resnet50.sh

# Tiny-ImageNet Transformer 剪枝
bash run_tp_transformer.sh
```

### 3. 生成分析图表

```bash
python analyze_all.py
# 输出至 results/figures/：PNG 图表 + all_results.csv + 透视表
```

---

## 剪枝方法

| 方法 | 重要性度量 | 适用架构 |
|------|-----------|---------|
| **Network Slimming** | BN-γ（含 L1 稀疏训练） | CNN |
| **Magnitude** | L2 范数 | CNN + Transformer |
| **Taylor** | 权重 × 梯度（一阶泰勒） | CNN + Transformer |
| **Isomorphic** | 同构子结构对齐 | CNN |
| **DMC（GrowingReg）** | 渐进式权重正则化 | CNN + Transformer |

---

## Baseline 精度

| 模型 | 数据集 | Top-1 Acc | FLOPs | Params |
|------|--------|-----------|-------|--------|
| ResNet-32 | CIFAR-10 | 92.83% | 69.1M | 0.46M |
| ResNet-56 | CIFAR-10 | 93.03% | 127.9M | 0.86M |
| ResNet-110 | CIFAR-10 | 93.81% | 256.9M | 1.73M |
| VGG-16-BN | CIFAR-10 | 93.61% | 314.4M | 14.73M |
| MobileNetV2 | CIFAR-10 | 94.15% | 63.5M | 2.30M |
| VGG-19-BN | CIFAR-100 | 72.81% | 402.0M | 20.09M |
| ResNet-34 | Tiny-ImageNet | 50.45% | 300.4M | 21.39M |
| ResNet-50 | Tiny-ImageNet | 51.07% | 337.7M | 23.92M |

---

## 核心发现

1. **Slimming（含稀疏训练）在 CIFAR 小模型上显著领先**：ResNet-56 p50 精度损失仅 1.03%（Magnitude 同比损失 6.44%）；MobileNetV2 p70 损失仅 0.42%。

2. **Transformer 对剪枝更鲁棒**：DeiT-Small 在 p50 时精度损失不足 2%，远优于同等压缩率下的 ResNet 系列。

3. **VGG 结构最耐剪**：无 shortcut 约束，4 种方法在 p50 均损失 < 3%。

4. **ResNet shortcut 是瓶颈**：ResNet-32/56/110 在 p70 时三种 torch-pruning 方法精度损失均超 20%。

5. **Slimming 离开稀疏训练即失效**：CIFAR-100 VGG-19 在 p70/p85 精度归零，Tiny-ImageNet 上表现最差。

---

## 数据集获取

- **CIFAR-10/100**：`torchvision.datasets` 自动下载，缓存至 `./data/`
- **Tiny-ImageNet**：HuggingFace `zh-plus/tiny-imagenet`，首次运行自动拉取

```bash
# 可选：提前下载 Tiny-ImageNet 到本地
python scripts/prepare_tinyimagenet.py
```

---

## 引用

```bibtex
@misc{pruning_comparison_2026,
  title  = {结构化神经网络剪枝方法比较研究},
  author = {南京航空航天大学},
  year   = {2026},
  note   = {本科毕业设计}
}
```
