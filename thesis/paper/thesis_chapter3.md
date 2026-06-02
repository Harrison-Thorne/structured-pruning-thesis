# 第三章 研究方法与实验设计

第一章和第二章交代了“为什么做”和“基于什么理论”,这一章交代“具体怎么做”。本研究的核心交付物之一是一个统一的剪枝评估框架,177 组实验都在这个框架内完成。本章按工程实施的逻辑展开——先讲整体架构,再讲数据、模型、剪枝实现、训练协议、微调、评估。每一个环节都直接对应到第四章的实验结果。

## 3.1 框架总览

剪枝实验涉及的环节比看起来多。以一组单次实验为例,完整流程包括:加载预训练模型、准备数据集、计算重要度或者执行稀疏化训练、按预算或阈值删除冗余通道、对剪枝后的网络做微调、评估剪枝前后的精度差和资源削减量。每一步都有若干超参数可调,每个超参数的细微变化都可能改变最终数字。

如果不在统一框架内执行,不同方法的对比会被各种“看不见的差异”污染。一个方法用了余弦学习率,另一个用了阶梯衰减;一个微调 30 epoch,另一个微调 60 epoch;一个用了标签平滑,另一个没用——这些差异都会让对比失去意义。本研究的做法是把所有可变环节固化为统一配置,五种方法在同一份配置上运行,差异只来源于剪枝准则本身。

整个框架的工作流如图 3.1 所示。

[图 3.1 在此插入: framework_flowchart.png(用户已自制)]

框架的实现基于 PyTorch,剪枝部分使用了 Fang 等人开发的 Torch-Pruning 工具<sup>[1]</sup>。Torch-Pruning 提供了 DepGraph(依赖图)机制——把网络中相互依赖的层(比如卷积层和它后面的 BN 层、跳连结构中维度需要对齐的多条路径)自动归到同一组,剪枝时整组一起处理。这个机制对 ResNet 类带跳连的网络尤其重要,手工处理依赖关系容易出错,DepGraph 自动化了这部分工作。

框架在六个层面做了模块化:

**数据模块**负责数据集加载、预处理、数据增强,并保证训练/验证集划分的随机种子可复现。

**模型模块**负责加载预定义的 11 种网络,提供统一接口用于参数统计和 FLOPs 计算。

**剪枝模块**封装了五种剪枝方法,共享同一个抽象接口——输入是一个待剪的模型和一个剪枝预算,输出是剪枝后的模型。

**训练模块**负责预训练、稀疏化训练、微调三种训练任务,共享同一套优化器和学习率调度逻辑。

**评估模块**计算精度、参数量、FLOPs、各层通道保留比例,输出标准化的 JSON 记录。

**实验调度模块**负责在(数据集 × 模型 × 方法 × 剪枝率)的笛卡尔积上批量调度实验,处理失败重试、结果聚合等工程细节。

## 3.2 数据集与预处理

研究使用三个数据集,覆盖从小规模到中等规模的视觉分类任务。

### 3.2.1 CIFAR-10 与 CIFAR-100

CIFAR-10 和 CIFAR-100<sup>[2]</sup> 是剪枝研究的经典基准。两者都是 32×32 的彩色图像,前者 10 类、后者 100 类,各有 5 万张训练图和 1 万张测试图。它们的优势是数据量小、训练快,适合在有限算力下做密集的横向对比。本研究在 CIFAR-10 上跑了大量配置(5 种模型 × 5 种方法 × 4 档剪枝率),CIFAR-100 上聚焦 VGG-19 的对比。

数据增强采用剪枝研究中的标准配方:训练阶段做 4 像素零填充后随机裁剪到 32×32,以 0.5 的概率水平翻转,然后用通道均值方差做标准化。测试阶段只做标准化。

### 3.2.2 Tiny-ImageNet

Tiny-ImageNet 由斯坦福大学 CS231n 课程发布<sup>[3]</sup>,从原始 ImageNet 数据集中抽取了 200 个类别,图像下采样到 64×64。每类 500 张训练图、50 张验证图,共 10 万张训练图、1 万张验证图。相比 CIFAR-100,Tiny-ImageNet 的图像分辨率高一倍,类别数翻倍,任务难度明显上升。它在剪枝研究中的地位介于 CIFAR 和完整 ImageNet 之间——比 CIFAR 更接近真实应用,又比完整 ImageNet 节省一个数量级的训练时间,是一个性价比很高的中等规模基准。

数据增强对 CNN 模型采用 64×64 分辨率下的随机裁剪和水平翻转,保持原图分辨率训练。对 Transformer 模型,因为预训练权重来自 ImageNet 224×224 的尺寸,需要在送入网络前把图像 resize 到 224×224——这个细节会在 3.3 节展开。

### 3.2.3 数据划分与可复现性

所有数据集的训练集和测试集划分使用各自的标准切分,不再做二次采样。训练过程中固定随机种子(种子值 2026),保证 DataLoader 的洗牌顺序、数据增强的随机裁剪位置、初始化权重的随机性都可以重现。这一点对剪枝研究尤其重要——剪枝过程本身有时会对初始化敏感,如果种子不固定,同一种方法跑两次都可能给出明显不同的数字。

## 3.3 基础模型

本研究使用 11 种基础模型,大致分成 CNN 和 Transformer 两组。模型选型遵循一个原则:既要覆盖剪枝文献中的经典对照(ResNet 系列、VGG 系列),又要包含工程上常见的轻量结构(MobileNetV2)和较新的 Transformer 架构(ViT/DeiT/Swin),让研究结论尽量有代表性。

### 3.3.1 CIFAR 类小型 CNN

针对 CIFAR-10 和 CIFAR-100,使用按 CIFAR 输入尺寸调整过的小型网络:

**ResNet-32 / ResNet-56 / ResNet-110**<sup>[4]</sup> 是 CIFAR 上的标准残差网络配置,深度依次递增,输入是 32×32,首层卷积是 3×3 而非 7×7。三个深度让我们能观察“网络深度对剪枝的影响”。

**VGG-16 / VGG-19**<sup>[5]</sup> 是经典的全卷积链式结构,无跳连。VGG-19 在 CIFAR-100 上的实验设计专门用来观察 Slimming 在深层链式结构上的极限表现。

**MobileNetV2**<sup>[6]</sup> 是轻量化网络的代表,核心是反向残差块和深度可分卷积。它的参数量本来就少,继续剪枝相当于挑战剪枝方法在“低冗余”网络上的表现。

### 3.3.2 Tiny-ImageNet 上的 CNN

针对 Tiny-ImageNet,使用面向 ImageNet 设计的标准 CNN:

**ResNet-34 / ResNet-50**<sup>[4]</sup> 是 ImageNet 上的两个常用规格,前者是 BasicBlock 结构,后者是 Bottleneck 结构。两者参数量差异约 1.1 倍,FLOPs 差异约 1.1 倍。在 Tiny-ImageNet 上同时用这两个模型,可以观察“模型容量对剪枝鲁棒性”的影响——这一点后来成为本研究最有价值的发现之一。

ResNet-34/50 在本研究中**从头训练**,不使用 ImageNet 预训练权重。这样做的考虑是 Tiny-ImageNet 的图像分辨率仅 64×64,与 ImageNet 的 224×224 差异较大,直接用预训练权重做 fine-tune 会因为感受野和特征尺度不匹配而引入额外的迁移误差,从头训练反而更能反映剪枝本身的影响。训练和推理时图像保持 64×64 分辨率,模型的首层卷积按这一分辨率配置。

### 3.3.3 Tiny-ImageNet 上的 Transformer

针对 Tiny-ImageNet,补充三个 Transformer 模型:

**ViT-Small**<sup>[7]</sup> 是原版 Vision Transformer 的小型规格,patch size 16×16,12 层,每层 6 个注意力头,嵌入维度 384。

**DeiT-Small**<sup>[8]</sup> 在 ViT-Small 的基础上引入了专门的蒸馏 token,通过教师网络监督训练,使模型在不依赖额外数据的情况下在 ImageNet 上取得有竞争力的精度,结构与 ViT-Small 高度相似。

**Swin-Tiny**<sup>[9]</sup> 是层次化窗口注意力的代表,4 个阶段,通道数从 96 逐级翻倍,引入了滑动窗口机制让注意力计算从全局变为局部。

三种 Transformer 都使用 ImageNet 预训练权重作为初始化,这是因为 Transformer 在小数据集上从头训练会严重过拟合,使用预训练权重是 Vision Transformer 的标准做法。在 Tiny-ImageNet 上做适配训练,推理时把图像放大到 224×224 再输入。

### 3.3.4 模型规模对照

各模型在原始(未剪枝)状态下的参数量和 FLOPs 如表 3.1 所示。表中 FLOPs 按 CIFAR(32×32)、Tiny-ImageNet CNN(64×64)、Transformer(224×224)的对应输入尺寸计算,所有数据从实验记录中实际测量得到。

**表 3.1 基础模型规模对照**

| 数据集 | 模型 | 输入尺寸 | 参数量(M) | FLOPs(M) |
|---|---|---|---|---|
| CIFAR-10 | ResNet-32 | 32×32 | 0.47 | 70.4 |
| CIFAR-10 | ResNet-56 | 32×32 | 0.86 | 127.3 |
| CIFAR-10 | ResNet-110 | 32×32 | 1.73 | 257.1 |
| CIFAR-10 | VGG-16 | 32×32 | 14.73 | 399.3 |
| CIFAR-10 | MobileNetV2 | 32×32 | 2.30 | 173.4 |
| CIFAR-100 | VGG-19 | 32×32 | 20.04 | 512.7 |
| Tiny-ImageNet | ResNet-34 | 64×64 | 21.46 | 296.4 |
| Tiny-ImageNet | ResNet-50 | 64×64 | 23.91 | 339.8 |
| Tiny-ImageNet | ViT-Small | 224×224 | 21.69 | 4244.0 |
| Tiny-ImageNet | DeiT-Small | 224×224 | 21.69 | 4244.0 |
| Tiny-ImageNet | Swin-Tiny | 224×224 | 27.59 | 4380.0 |

> *表中数据从实验记录的 baseline 测量值整理。*

可以注意到 Transformer 的 FLOPs 比同等参数量的 CNN 高一个数量级——这是因为注意力机制的计算复杂度随 token 数量的平方增长,224×224 输入下 token 数量远多于 CIFAR 的 32×32 或 Tiny-ImageNet CNN 的 64×64。这也是 Transformer 剪枝时 FLOPs 削减比例普遍偏低的原因之一。

## 3.4 剪枝方法的实现细节

五种剪枝方法都在 Torch-Pruning 框架内实现,共享同样的依赖图分析、通道删除、维度对齐逻辑。差异只在重要度评分或决策机制本身。

### 3.4.1 Magnitude

对每个候选通道,计算该通道对应滤波器的 L2 范数:

$$
S_i = \sqrt{\sum_{j=1}^{c_{\text{in}}} \sum_{p,q} F_{i,j,p,q}^2}
$$

按全局排序删除最小的若干通道,直到达到预设的剪枝率。这里采用全局排序而非逐层排序——逐层排序会强制每层保留固定比例的通道,可能保留下不必要的“层级配额”,全局排序让网络自己决定哪些层冗余更多。

### 3.4.2 Taylor

按一阶泰勒展开计算重要度。具体实现是先用一个 mini-batch 数据做一次前向加反向传播,获取每个权重的梯度,然后按通道累加权重和梯度的逐元素乘积:

$$
S_i = \left| \sum_{j,p,q} \frac{\partial \mathcal{L}}{\partial F_{i,j,p,q}} \cdot F_{i,j,p,q} \right|
$$

这个计算只在剪枝前做一次,不影响训练成本。Mini-batch 大小取 128,与训练阶段一致。

### 3.4.3 Isomorphic

按子结构同构性分组。在 ResNet 中,1×1 卷积和 3×3 卷积归到不同的组;在 Transformer 中,自注意力的 Q/K/V 投影、注意力输出投影、FFN 中的两个全连接层各自分组。组内按 Magnitude 或 Taylor 排序,组间通过校准系数对齐。校准的具体实现遵循 Torch-Pruning 库的 GroupNormImportance 接口<sup>[1]</sup>。

### 3.4.4 Slimming

实现遵循 Liu 等人的原文<sup>[10]</sup>,分三步:

**稀疏化训练**:在标准的训练流程中,对所有 BN 层的 γ 参数施加 L1 正则:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda \sum_{\gamma \in \Gamma} |\gamma|
$$

正则化系数 λ 取 $10^{-4}$,这是在小规模消融实验中观察 BN-γ 分布稀疏化效果后选定的值。λ 太小起不到稀疏化作用,太大会显著影响主任务精度。

**剪枝**:训练完成后,统计所有 BN-γ 的全局分布,按目标剪枝率确定阈值。低于阈值的通道整组删除(包括对应的 BN 参数、上下游卷积通道、可能的跳连维度对齐)。

**微调**:与其他方法共享同一套微调配置,见 3.6 节。

需要说明的是,Slimming 在 ResNet 类带跳连的结构上有一个工程难点——跳连两侧的特征图维度必须一致,而 γ 稀疏化可能让跳连的两端“该剪的通道不一致”。Torch-Pruning 通过依赖图机制处理了这个问题:跳连两端的对应通道被强制归到同一组,要么一起保留、要么一起删除。这种处理在维护结构合法性的同时,可能让 Slimming 损失一部分“自由选择哪些通道”的灵活性。这一限制在第四章的 ResNet-32 实验中表现得很明显。

### 3.4.5 DMC(基于 GrowingReg 的实现)

> **方法命名说明**:本研究中标记为“DMC”的方法,在实验脚本和图表中使用此命名;但具体实现并非 Gao 等人 2020 年提出的同名“Discrete Model Compression”,而是基于 Wang 等人 2021 年提出的 Growing Regularization(GrowingReg)<sup>[11]</sup> 的剪枝实现,对应 Torch-Pruning 库中的 `GrowingRegPruner` 接口。两者都试图通过训练动态识别冗余通道,但机制完全不同——前者使用离散门控变量加 FLOPs 硬约束,后者使用渐进增大的 L2 正则化诱导权重分离。论文中保留 DMC 作为方法标签是出于实验记录和图表的一致性考虑,但算法描述和性能分析完全基于实际使用的 GrowingReg 机制。

GrowingReg 的核心想法与 Slimming 有相通之处——都是通过训练阶段的正则化诱导权重稀疏化。但 GrowingReg 不绑定 BN 层,它直接对所有可剪枝通道对应的卷积权重施加 L2 正则,而且**正则化强度随训练步数线性增加**。

具体地说,记 $\lambda(t)$ 为第 $t$ 轮训练时的 L2 正则化强度,GrowingReg 让 $\lambda$ 从一个较小的初值 $\lambda_0$ 线性增长到一个较大的终值 $\lambda_{\max}$:

$$
\lambda(t) = \lambda_0 + \frac{t}{T} (\lambda_{\max} - \lambda_0)
$$

正则化项加到损失函数中:

$$
\mathcal{L}_{\text{total}}(t) = \mathcal{L}_{\text{CE}} + \lambda(t) \sum_{i \in \mathcal{P}} \| \mathbf{w}_i \|_2^2
$$

其中 $\mathcal{P}$ 是预先识别的“待剪通道”集合(由前置的重要度评分决定,通常基于 Magnitude),$\mathbf{w}_i$ 是第 $i$ 个候选通道对应的权重向量。

这个设计的关键观察是:**当正则化强度从小到大渐进增长时,网络中“真正不重要”的权重会更早地被压向零,而“暂时不重要但其实承担功能”的权重会通过反向传播补偿性地增大**。等到 $\lambda$ 足够大时,权重值的分布会形成明显的“鸿沟”,鸿沟下方的权重就是真正可以删除的部分。这一机制相比一次性剪枝(one-shot pruning)的优势在于,它给网络更长的时间窗口适应稀疏化压力。

GrowingReg 在本研究中使用的关键超参数:$\lambda_0 = 10^{-4}$,$\lambda_{\max}$ 在 CIFAR 上取 1,在 Tiny-ImageNet 上按 batch 大小线性缩放;正则化阶段持续 30 epoch(CIFAR)或 15 epoch(Tiny-ImageNet,因为有更长的预训练作为热启动);剪枝阶段结束后进入统一的微调阶段。

GrowingReg 的工程实现比基于重要度的方法明显复杂,训练时间也长。在统一框架内,DMC 一组实验的总耗时大约是 Magnitude 的 3-4 倍。

## 3.5 训练协议

为保证对比公平,所有训练阶段使用统一的优化器、学习率策略、正则化配置。

### 3.5.1 预训练

CIFAR 上的预训练使用 SGD 优化器,初始学习率 0.1,动量 0.9,权重衰减 $10^{-4}$。学习率采用 MultiStepLR 阶梯衰减策略,在第 80 和第 120 epoch 各衰减 10 倍(衰减因子 γ=0.1),训练 160 个 epoch。批量大小 128。

Tiny-ImageNet 上的 CNN 模型(ResNet-34/50)从头训练,使用 SGD 优化器,初始学习率 0.1,动量 0.9,权重衰减 $10^{-4}$。学习率采用 MultiStepLR 在第 30、60、90 epoch 各衰减 10 倍,训练 100 个 epoch。批量大小 128,输入分辨率 64×64。

Tiny-ImageNet 上的 Transformer 使用 ImageNet 预训练权重作为初始化,微调时使用 AdamW 优化器(初始学习率 $5 \times 10^{-5}$,权重衰减 0.05),输入分辨率 224×224。基线训练轮数因模型而异——ViT-Small 训练 30 epoch,DeiT-Small 和 Swin-Tiny 各训练 15 epoch。轮数差异是基于各模型预训练权重在 Tiny-ImageNet 上达到稳定精度所需训练步数的实际观察决定的。Transformer 的训练对优化器和学习率非常敏感,SGD 在 Transformer 上几乎无法收敛。

### 3.5.2 稀疏化训练(仅 Slimming)

Slimming 的稀疏化训练在标准预训练之上加入 BN-γ 的 L1 正则项。其他超参数与标准预训练一致,训练同样按各数据集对应的预训练 epoch 数。

### 3.5.3 GrowingReg 阶段(仅 DMC)

DMC 方法的渐进正则化阶段配置在 3.4.5 节已经说明。这个阶段在预训练完成之后、剪枝之前执行,目的是让网络的权重分布在删除通道前先做适应性调整。

## 3.6 微调

剪枝完成后的所有方法都进入统一的微调阶段。

**学习率**:CIFAR 实验中初始微调学习率为 $10^{-3}$(预训练初始学习率 0.1 的 1/100),余弦退火到 0。Tiny-ImageNet CNN 实验中为 $10^{-3}$,Transformer 为 $10^{-4}$。

**训练轮数**:CIFAR 上 40 epoch,Tiny-ImageNet 上 20 epoch。

**优化器**:CIFAR 上的 CNN 用 SGD,Tiny-ImageNet 上的 Transformer 用 AdamW,与对应的预训练设置保持一致。

**数据增强**:与预训练阶段完全一致。

**正则化**:与预训练阶段一致(权重衰减保留)。

需要强调的是,**微调配置对所有 5 种剪枝方法严格一致**。这是公平对比的前提——如果不同方法用了不同的微调轮数或学习率,后续比较的就不再是剪枝本身,而是“剪枝+微调”的整体效果。

## 3.7 评估指标

每组实验产出一条标准化记录,包含以下字段。

**精度指标**

- baseline_acc:剪枝前模型在测试集上的 Top-1 精度。
- pruned_acc:剪枝后(经过微调)模型的 Top-1 精度。
- acc_drop:`baseline_acc - pruned_acc`,精度损失,正数表示精度下降,负数表示精度反升。

**资源指标**

- baseline_params / pruned_params:剪枝前后的参数量(M)。
- baseline_flops / pruned_flops:剪枝前后的 FLOPs(M)。按输入尺寸计算 multiply-add 操作数。
- params_reduction:`(baseline_params - pruned_params) / baseline_params`,参数削减率。
- flops_reduction:同上,FLOPs 削减率。

**结构指标**

- per_layer_kept_ratio:每一层剪枝后保留的通道比例,用于绘制层级结构演变图(对应第四章的热力图)。

**记录格式**

每条记录序列化为一行 CSV(对应附件中的 `all_results.csv`),关键字段还会单独抽出形成透视表(`pivot_acc_drop.csv`、`pivot_flops_reduction.csv`),便于后续可视化和论文中表格直接引用。

## 3.8 实验矩阵与执行规模

最终的实验矩阵是数据集 × 模型 × 方法 × 剪枝率的笛卡尔积,但并非所有组合都有意义。比如 ViT/DeiT/Swin 不含 BN 层,Slimming 和 Isomorphic 不适用;CIFAR-100 集中观察 VGG-19 的极限表现,不再覆盖其他模型。最终有效的实验配置共 177 组,具体分布如表 3.2 所示。

**表 3.2 实验配置分布**

| 数据集 | 模型类型 | 模型 | 方法 | 剪枝率 | 子组数 |
|---|---|---|---|---|---|
| CIFAR-10 | CNN | ResNet-32, 56, 110, VGG-16, MobileNetV2 | 5 种 | 30/50/70/85% | 100 |
| CIFAR-100 | CNN | VGG-19 | 5 种 | 30/50/70/85% | 20 |
| Tiny-ImageNet | CNN | ResNet-34, 50 | 5 种 | 30/50/70% | 30 |
| Tiny-ImageNet | Transformer | ViT-Small, DeiT-Small, Swin-Tiny | 3 种(Magnitude, Taylor, DMC) | 30/50/70% | 27 |
| **合计** | | | | | **177** |

> *Transformer 不适用 Slimming(无 BN)和 Isomorphic 中的 BN-Scale 变体,故仅评估三种通用方法。*

所有实验在配备 NVIDIA RTX 3060 Laptop GPU(6 GB 显存,WSL2 环境)的开发机上完成。CIFAR 单组实验耗时约 0.5 至 2 小时(因方法和模型而异),Tiny-ImageNet 单组耗时 1 至 4 小时,Transformer 实验单组 2 至 6 小时。

## 3.9 本章小结

本章交代了统一剪枝评估框架的设计与实现细节。框架基于 PyTorch 和 Torch-Pruning,在数据、模型、剪枝、训练、微调、评估六个层面做了模块化设计,确保五种剪枝方法在完全一致的训练协议、相同的微调配置、相同的评估指标下完成对比。研究使用 CIFAR-10、CIFAR-100、Tiny-ImageNet 三个数据集和 11 种基础模型,在 30%/50%/70%/85% 四档剪枝率下交叉运行,共生成 177 条实验记录。所有实验的随机种子固定为 2026,保证结果可复现。

下一章进入实验结果与分析,这 177 组数据将从精度-效率权衡、层级结构演变、跨剪枝率行为、跨数据集泛化、Transformer vs CNN 对比五个角度展开,产出本研究的核心发现。

---

## 第三章参考文献

[1] FANG G, MA X, SONG M, et al. DepGraph: Towards Any Structural Pruning[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 16091-16101.

[2] KRIZHEVSKY A. Learning Multiple Layers of Features from Tiny Images[R]. University of Toronto, Technical Report, 2009.

[3] LE Y, YANG X. Tiny ImageNet Visual Recognition Challenge[EB/OL]. Stanford University CS231n Course Project, 2015.

[4] HE K, ZHANG X, REN S, et al. Deep Residual Learning for Image Recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.

[5] SIMONYAN K, ZISSERMAN A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]//International Conference on Learning Representations (ICLR). 2015.

[6] SANDLER M, HOWARD A, ZHU M, et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2018: 4510-4520.

[7] DOSOVITSKIY A, BEYER L, KOLESNIKOV A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale[C]//International Conference on Learning Representations (ICLR). 2021.

[8] TOUVRON H, CORD M, DOUZE M, et al. Training Data-Efficient Image Transformers & Distillation through Attention[C]//Proceedings of the International Conference on Machine Learning (ICML). PMLR 139, 2021: 10347-10357.

[9] LIU Z, LIN Y, CAO Y, et al. Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2021: 10012-10022.

[10] LIU Z, LI J, SHEN Z, et al. Learning Efficient Convolutional Networks through Network Slimming[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV). 2017: 2755-2763.

[11] WANG H, QIN C, ZHANG Y, FU Y. Neural Pruning via Growing Regularization[C]//International Conference on Learning Representations (ICLR). 2021.

> **说明**:本章参考文献相比上一版**移除了 Gao et al. 2020 (DMC) 和 Bengio et al. 2013 (STE) 两条**——因为 3.4.5 节实际描述的算法是 Wang et al. 2021 GrowingReg,与 DMC 无关。最终整合时全部参考文献会汇总到论文末尾统一编号。

