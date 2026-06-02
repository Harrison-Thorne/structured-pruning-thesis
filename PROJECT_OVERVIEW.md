# 结构化剪枝毕业论文 — 项目总览

> 南京航空航天大学毕业论文
> 课题：神经网络结构化剪枝方法比较研究
> 最后更新：2026-04-16
> **本文档为新对话的唯一入口，读完即可恢复全部上下文。**

---

## 一、当前状态：**全部实验已完成**

实验共 120 条记录，分析脚本和图表已生成，论文写作是唯一剩余任务。

**进度一览：**

| 阶段 | 内容 | 状态 |
|------|------|------|
| Step 1 | CIFAR-10 × 5 模型 × 4 方法 × 4 压缩率 | ✅ 完成 |
| Step 1 | CIFAR-100 × VGG-19 × 4 方法 × 4 压缩率 | ✅ 完成 |
| Step 2 | Tiny-ImageNet × ResNet-34/50 × 4 方法 × 3 压缩率 | ✅ 完成 |
| Step 3 | 统一分析、图表、CSV 汇总 | ✅ 完成 |
| Step 4 | Transformer 压缩（询问老师后决定） | ⬜ 待定 |

---

## 二、项目文件结构

```
pruning_project/
├── PROJECT_OVERVIEW.md              # 本文档
│
├── configs/                         # YAML 超参配置
│   ├── baseline.yaml                # ResNet-56 CIFAR-10 baseline
│   ├── slimming.yaml                # ResNet-56 custom slimming
│   ├── tinyimagenet_resnet34_baseline.yaml
│   ├── tinyimagenet_resnet50_baseline.yaml
│   ├── tp_tinyimagenet_resnet34.yaml   # Tiny-ImageNet 剪枝配置
│   └── tp_tinyimagenet_resnet50.yaml
│
├── models/
│   ├── resnet_cifar.py              # ResNet-32/56/110（CIFAR 版，3×3首层，无池化）
│   ├── vgg_cifar.py                 # VGG-16/19-BN（CIFAR 版，3×maxpool，单FC）
│   ├── mobilenetv2_cifar.py         # MobileNetV2（stride=1首层）
│   └── resnet_imagenet.py           # ResNet-34/50（Tiny-ImageNet 版，64×64输入）
│
├── pruners/
│   ├── slimming.py                  # ResNet-56 自定义 Slimming（shortcut OR-mask 对齐）
│   ├── slimming_vgg.py              # VGG 自定义 Slimming
│   ├── slimming_mobilenetv2.py      # MobileNetV2 自定义 Slimming（只剪 expand BN）
│   └── torch_pruning_runner.py      # torch-pruning 统一接口（4种算法）
│
├── utils/
│   ├── trainer.py                   # train_one_epoch(), evaluate(), log_epoch()
│   ├── metrics.py                   # compute_flops_params()（thop）
│   └── visualize.py                 # 辅助可视化（中文字体回退）
│
├── train_baseline.py                # CIFAR baseline 训练
├── train_slimming.py                # ResNet-56 三阶段 slimming 流水线
├── train_tp.py                      # CIFAR 三种 torch-pruning 算法
├── train_tinyimagenet_baseline.py   # Tiny-ImageNet baseline（HuggingFace 数据集）
├── train_tp_tinyimagenet.py         # Tiny-ImageNet 四种算法剪枝入口
├── run_tp_tinyimagenet_resnet34.sh  # ResNet-34 全量剪枝扫描脚本（含断点跳过）
├── run_tp_tinyimagenet_resnet50.sh  # ResNet-50 全量剪枝扫描脚本
└── analyze_all.py                   # 统一分析脚本（生成论文图表 + CSV）
```

---

## 三、实验设计

### 3.1 数据集

| 数据集 | 规模 | 类别数 | 输入尺寸 | 来源 |
|--------|------|--------|---------|------|
| CIFAR-10 | 50K train / 10K test | 10 | 32×32 | torchvision |
| CIFAR-100 | 50K train / 10K test | 100 | 32×32 | torchvision |
| Tiny-ImageNet | 100K train / 10K val | 200 | 64×64 | HuggingFace `zh-plus/tiny-imagenet` |

### 3.2 模型与 Baseline 精度

| 模型 | 数据集 | Baseline Acc | FLOPs | Params |
|------|--------|-------------|-------|--------|
| ResNet-32 | CIFAR-10 | 92.83% | 69.1M | 0.46M |
| ResNet-56 | CIFAR-10 | 93.03% | 127.9M | 0.86M |
| ResNet-110 | CIFAR-10 | 93.81% | 256.9M | 1.73M |
| VGG-16-BN | CIFAR-10 | 93.61% | 314.4M | 14.73M |
| MobileNetV2 | CIFAR-10 | 94.15% | 63.5M | 2.30M |
| VGG-19-BN | CIFAR-100 | 72.81% | 402.0M | 20.09M |
| ResNet-34 | Tiny-ImageNet | 50.45% | 300.4M | 21.39M |
| ResNet-50 | Tiny-ImageNet | 51.07% | 337.7M | 23.92M |

### 3.3 剪枝方法

| 方法 | 实现 | 特点 |
|------|------|------|
| **Network Slimming** | 自定义（CIFAR ResNet-56）；`torch-pruning` BNScalePruner（其余） | BN γ 作为通道重要性，CIFAR-ResNet-56 有完整稀疏训练流程 |
| **Magnitude** | `torch-pruning` MagnitudePruner | L2 范数，one-shot，无需梯度 |
| **Taylor** | `torch-pruning` + GroupTaylorImportance | 一阶泰勒展开，需少量 forward/backward |
| **Isomorphic** | `torch-pruning` MagnitudePruner(isomorphic=True) | ECCV 2024 同构剪枝，各层等比剪枝 |

### 3.4 压缩率设置

- CIFAR 系列：`p30 / p50 / p70 / p85`（全局通道剪枝比例 30%/50%/70%/85%）
- Tiny-ImageNet：`p30 / p50 / p70`（不含 p85，避免精度崩溃）

---

## 四、结果目录结构

```
results/
├── cifar10_resnet32/
│   ├── baseline/
│   └── {magnitude,taylor,isomorphic,slimming}_{p30,p50,p70,p85}/
│       ├── prune_stats.json            # 核心结果（精度、FLOPs、Params）
│       ├── finetune_log.json           # 微调曲线
│       └── pruned_best.pth            # 最优权重
├── cifar10_resnet56/                   # 含 baseline + 全部4种方法（已统一）
├── cifar10_resnet110/
├── cifar10_vgg16/
├── cifar10_mobilenetv2/
├── cifar100_vgg19/
│   └── baseline/ + 16个剪枝目录
│
├── tinyimagenet/
│   ├── resnet34/
│   │   ├── baseline/                  # best_acc=50.45%
│   │   └── {method}_{ratio}/          # 12个目录
│   └── resnet50/
│       ├── baseline/                  # best_acc=51.07%
│       └── {method}_{ratio}/          # 12个目录
│
└── figures/                           # 由 analyze_all.py 生成
    ├── fig1_acc_vs_flops_scatter.png  # 精度 vs FLOPs 散点（分数据集）
    ├── fig2_acc_drop_cifar10.png      # 精度损失 vs 压缩率折线（每模型）
    ├── fig2_acc_drop_cifar100.png
    ├── fig2_acc_drop_tinyimagenet.png
    ├── fig3_method_bar_cifar10.png    # 方法对比柱状图（每压缩率）
    ├── fig3_method_bar_cifar100.png
    ├── fig3_method_bar_tinyimagenet.png
    ├── fig4_pareto_frontier.png       # Pareto 前沿图
    ├── fig5_heatmap_cifar10.png       # acc_drop 热力图（p50）
    ├── fig5_heatmap_cifar100.png
    ├── fig5_heatmap_tinyimagenet.png
    ├── fig6_cross_dataset.png         # 跨数据集泛化对比
    ├── fig7_acc_vs_params_scatter.png # 精度 vs Params 散点
    ├── all_results.csv                # 120条记录全量表
    ├── pivot_acc_drop.csv             # 透视表：精度损失
    └── pivot_flops_reduction.csv      # 透视表：FLOPs 削减率
```

---

## 五、关键实验发现（论文素材）

### 5.1 CIFAR-10 核心结论

1. **Slimming（含稀疏训练）在小模型上显著优于其他方法**
   - ResNet-56 Slimming p50：精度损失仅 1.03%，FLOPs ↓45%（Magnitude 同比损失 6.44%）
   - MobileNetV2 Slimming p70：精度损失仅 0.42%（其他方法崩溃至 25%+）
   - VGG-16 Slimming 几乎无损：p50 损失仅 0.06%

2. **Magnitude/Taylor/Isomorphic 在高压缩率（p70+）下对 ResNet 系列不稳定**
   - ResNet-32/56/110 在 p70 时三种 torch-pruning 方法均损失 20%+
   - 原因：ResNet 的 shortcut 结构限制了每层可剪通道数，导致激进剪枝后结构严重不均衡

3. **VGG 结构最耐剪**：无 shortcut 约束，4种方法在 p50 均损失 < 3%

4. **MobileNetV2 的 Slimming 表现异常好**（精度损失 < 0.5% @ p70），因为实现中只剪 expand 层

### 5.2 CIFAR-100 警示

- CIFAR-100 VGG-19 Slimming p70/p85 **精度归零（1.0%）**，原因：torch-pruning 的 BNScalePruner 不经稀疏训练直接剪，BN γ 分布不够稀疏，高压缩率下模型直接崩溃
- 其他三种方法在 p70 损失 ~30%，p85 损失 ~50%，CIFAR-100 任务明显更难

### 5.3 Tiny-ImageNet 规律

| | ResNet-34 | ResNet-50 |
|--|-----------|-----------|
| p30 最优方法 | Taylor (−2.54%) | Taylor (−0.11%) |
| p50 最优方法 | Isomorphic (−5.63%) | Isomorphic (−1.45%) |
| p70 最优方法 | Isomorphic (−8.66%) | Taylor (−3.77%) |
| 最弱方法 | Slimming | Slimming |

- ResNet-50 在所有压缩率下均比 ResNet-34 鲁棒（p70 损失差约 5%）
- Slimming 在 Tiny-ImageNet 上垫底原因同 CIFAR-100：无稀疏训练，BN γ 重要性不可靠

### 5.4 跨数据集泛化（p50 均值）

| 方法 | CIFAR-10 | CIFAR-100 | Tiny-ImageNet |
|------|----------|-----------|---------------|
| Magnitude | 4.20% | 7.75% | 3.66% |
| Taylor | 4.14% | 7.84% | 3.71% |
| Isomorphic | 4.00% | 7.81% | 3.54% |
| **Slimming** | **2.27%** | **6.59%** | **4.33%** |

> Slimming 在 CIFAR 上最优，但 Tiny-ImageNet 上最差——说明稀疏训练流程的有无对 Slimming 效果至关重要。

---

## 六、核心脚本使用方法

```bash
# 生成/更新全部图表和 CSV
python analyze_all.py
python analyze_all.py --out results/figures

# 新 baseline 训练（如需）
python train_baseline.py --config configs/baseline.yaml
python train_tinyimagenet_baseline.py --config configs/tinyimagenet_resnet34_baseline.yaml

# CIFAR 四种算法剪枝（已完成，无需重跑）
python train_tp.py --config configs/tp_cifar_resnet32.yaml --method taylor --prune_ratio 0.5

# Tiny-ImageNet 剪枝（已完成，有断点跳过）
bash run_tp_tinyimagenet_resnet34.sh
bash run_tp_tinyimagenet_resnet50.sh
```

---

## 七、下一步工作

**Step 4（询问导师后执行）：Transformer 压缩**

可选方向：
- ViT-Small on CIFAR-100（使用 timm + torch-pruning 的 ViTPruner）
- DeiT 蒸馏 + 剪枝
- 结构化头剪枝（Attention Head Pruning）

技术路线参考：`torch-pruning >= 1.4.0` 内置 `VisionTransformerPruner`，支持 timm 模型。

---

## 八、数据加载说明

- CIFAR-10/100：`torchvision.datasets`，本地缓存于 `./data/`
- Tiny-ImageNet：HuggingFace `zh-plus/tiny-imagenet`，缓存于 `./data/hf_cache/`
  - 无需账号，但每次首次加载有网络请求（HF Hub 警告可忽略）

---

*最后更新：2026-04-16*
