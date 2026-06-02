# 摘要

深度神经网络在视觉识别任务上的表现持续走高,代价是参数量和计算量的不断膨胀。把一个动辄上千万参数的模型塞进手机或者嵌入式设备,几乎是不现实的。剪枝是缓解这一矛盾最直接的手段之一——把冗余的通道或权重去掉,留下一个更瘦、跑得更快、精度尽量不掉的网络。

围绕剪枝已经有大量的算法被提出,但它们的对比往往不在一个公平的起点上:数据集不同、骨干网络不同、训练超参数不同,论文之间的数字很难直接比较。一个工程师如果想知道“我的场景下到底该用哪种剪枝方法”,从现有文献里很难找到清晰的答案。本文要做的就是把这件事说清楚。

研究构建了一个统一的剪枝评估框架,在 CIFAR-10、CIFAR-100、Tiny-ImageNet 三个数据集上,选取 ResNet-32/56/110、VGG-16/19、MobileNetV2、ResNet-34/50,以及 ViT-Small、DeiT-Small、Swin-Tiny 共 11 种结构,对 5 种代表性剪枝方法(Magnitude、Taylor、Isomorphic、Slimming、DMC)在 30%、50%、70%、85% 四档剪枝率下进行了完整的复现、对比与分析,共生成 177 组实验记录。

实验给出了几个值得关注的发现。第一,通用型重要度方法(Magnitude、Taylor、Isomorphic)在 CNN 上的表现高度相似,差距通常不到 1 个百分点,实际选型时方法本身的影响远小于剪枝率和模型本身的影响。第二,Slimming 在带 BN 层的简单 CNN(VGG-16、MobileNetV2)上表现优异,但一旦面对深层或带跳连的结构(ResNet-32、VGG-19/CIFAR-100),其依赖 BN 缩放因子的机制会出现失稳——在 VGG-19/CIFAR-100 上 50% 剪枝率精度损失仅 6.59%,但 70% 剪枝率精度损失直接飙升至 71.8 个百分点,模型几乎退化为随机分类器。第三,Transformer 上的方法优劣与 CNN 完全相反——Magnitude 和 Taylor 在 ViT-Small、DeiT-Small、Swin-Tiny 上 30% 至 50% 剪枝率下出现精度反升的反常现象(Taylor 在 DeiT-Small 上 30% 剪枝率精度提升 5.22 个百分点,为所有实验中最显著的提升),而 DMC 在 30% 至 70% 剪枝率下精度均出现下降，降幅在 0.67 至 2.78 个百分点之间。这一现象提示 Transformer 的 FFN 层存在大量结构性冗余,可以被简单的重要度评分有效识别;而 DMC 实际采用的渐进 L2 正则化机制与 AdamW + LayerNorm 的训练动态并不匹配。第四,模型容量比方法选择更能决定剪枝鲁棒性——在 Tiny-ImageNet 上,ResNet-50 在 50% 剪枝率下五种方法的平均精度损失仅 1.7 个百分点,而同数据集上 ResNet-34 的平均损失约 5.8 个百分点,差距是数倍。

基于上述发现,论文最后给出了一份面向工程实践的剪枝方法选型表,把“用哪个方法”的判断条件落到具体场景:压缩目标、模型类型、可接受的精度损失。这份表的意义不在于推出一个新算法,而在于把已有方法的适用边界划清楚。

**关键词**:模型压缩;通道剪枝;深度学习;Vision Transformer;选型分析

---

# Abstract

Deep neural networks keep raising the bar on visual recognition tasks, but the cost—parameter count and FLOPs—has grown faster than what most edge devices can handle. Pruning addresses this directly: remove redundant channels or weights, keep a slimmer model that runs faster and loses as little accuracy as possible.

A great many pruning algorithms have been proposed, yet their comparisons rarely sit on equal ground. Datasets differ, backbones differ, training schedules differ, and the numbers across papers cannot be lined up cleanly. An engineer trying to pick the right pruning method for a real deployment will struggle to find a clear answer in the literature. This thesis aims to provide one.

We build a unified pruning evaluation framework. Across CIFAR-10, CIFAR-100, and Tiny-ImageNet, on 11 backbones spanning ResNet-32/56/110, VGG-16/19, MobileNetV2, ResNet-34/50, ViT-Small, DeiT-Small, and Swin-Tiny, we re-implement and benchmark five representative pruning methods—Magnitude, Taylor, Isomorphic, Slimming, and DMC—at four pruning ratios (30%, 50%, 70%, 85%), producing 177 experimental records in total.

Several findings stand out. First, the three importance-based generalist methods (Magnitude, Taylor, Isomorphic) behave near-identically on CNNs; their gaps are typically below one percentage point, and pruning ratio matters more than method choice. Second, Slimming excels on plain BN-equipped CNNs such as VGG-16 and MobileNetV2 but breaks down on deeper or residual-heavy architectures—on VGG-19/CIFAR-100, accuracy drop stays at 6.59 pp under 50% pruning yet collapses to a 71.8-pp drop at 70%, leaving the model close to random guessing. Third, the ranking of methods on Transformers is the opposite of that on CNNs: Magnitude and Taylor produce accuracy *gains* on ViT-Small, DeiT-Small, and Swin-Tiny under 30%–50% pruning (Taylor lifts DeiT-Small accuracy by 5.22 pp at 30%, the largest gain across all experiments), while DMC shows accuracy drops of 0.67–2.78 pp across the 30%–70% pruning range. This suggests Transformer FFN layers carry substantial structural redundancy that simple importance scores can exploit, whereas DMC's actual implementation—a growing L2 regularization scheme—does not align well with the AdamW + LayerNorm training dynamics. Fourth, model capacity matters more than method choice for pruning robustness—ResNet-50 on Tiny-ImageNet loses on average 1.7 pp at 50% pruning, whereas ResNet-34 on the same dataset loses about 5.8 pp, several times larger.

Based on these findings, this thesis closes with a practical selection table that maps deployment scenarios—compression goal, model family, acceptable accuracy loss—to recommended pruning methods. The contribution lies less in inventing a new algorithm than in drawing the boundaries of when each existing method actually works.

**Key Words**: Model Compression; Channel Pruning; Deep Learning; Vision Transformer; Method Selection

---

# 第一章 绪论

## 1.1 研究背景与意义

### 1.1.1 研究背景

把一个 ResNet-50 部署到云端的 GPU 上几乎不需要考虑成本,2500 万参数、40 亿次浮点运算,对一块 V100 来说毫无压力。但同一个模型如果要跑在一台边缘设备上——比如一台用 ARM Cortex-A 处理器的工业摄像头——情况完全不一样。内存只有几百 MB,算力只有几个 GFLOPS,功耗有严格预算。模型不动,部署就无从谈起。

类似的处境在过去几年变得越来越普遍。视觉识别从云端走向终端,从服务器走向手机、走向自动驾驶感知模块、走向各类嵌入式系统。模型本身的尺寸却朝着相反的方向发展。AlexNet 在 2012 年用 6000 万参数拿下 ImageNet 冠军<sup>[1]</sup>,VGGNet 把这个数字推到 1.4 亿<sup>[2]</sup>,后来 ResNet-152 接近 6000 万但 FLOPs 飙到 110 亿<sup>[3]</sup>,再后来 Vision Transformer 系列动辄数亿参数。每一次精度的提升都对应着部署成本的上涨。

针对这一矛盾,研究界给出了若干压缩思路。量化通过降低数值精度换取存储和计算的节省。知识蒸馏让小模型去模仿大模型的行为。架构搜索直接构造高效结构。剪枝则采取另一条路径——保留原有架构,把其中冗余的部分删掉<sup>[4]</sup>。

剪枝有几个特点让它在工程上比较受用。一是直接,它不改变网络的基本算子,删掉的就是删掉的,推理流程几乎不需要修改。二是和其他压缩方法可以叠加,剪枝后的模型再做量化、再做蒸馏都没有冲突。三是结构化剪枝(也就是按通道或按层删除)产生的网络仍然是规则结构,可以直接被现有的深度学习框架和硬件加速,无需额外的稀疏计算支持。这一点对实际部署非常关键。

围绕剪枝,文献中已经积累了大量方法,大体可以分为两类。一类是基于重要度评估的“打分驱动”思路,先给每个通道(或滤波器、权重)打一个重要度分数,然后按阈值或百分位删除分数最低的部分。代表方法包括 L1/L2 范数剪枝、基于一阶泰勒展开的重要度估计、Isomorphic 同构子结构对齐等。另一类是基于正则化诱导的“训练驱动”思路,在训练阶段通过正则化项让网络自主学出稀疏结构,再按阈值删除——Network Slimming 通过 BN 缩放因子的 L1 正则属于这一思路,渐进 L2 正则的 GrowingReg 是另一种典型代表。两类方法的机制和适用场景并不相同,但在实际选用时,工程师需要的不是机制说明,而是在自己的具体场景下应该用哪个、为什么用、效果会怎样。

这恰恰是当前研究最缺的部分。

### 1.1.2 研究意义

现有剪枝研究存在三个比较突出的问题,直接影响了方法在实际工程中的可用性。

第一个问题是对比口径不统一。不同论文报告的数字看起来都很漂亮,但训练 epoch 数不同、学习率策略不同、数据增强不同、预训练权重不同,这些细节都会显著影响最终精度。两篇论文都说自己在 ResNet-50 上把 FLOPs 砍掉了 50%、精度只掉了 1%,可能用的根本不是同一个起点。同行评审能挑出明显的不公平,但工程师拿到这些数字想做选型决策,基本无从下手。

第二个问题是分析维度单一。绝大多数论文报告的是“压缩率 vs 精度”曲线,这固然是核心指标,但远不是全部。同样的方法在浅层网络和深层网络上表现是否一致?在 BN 多的结构和跳连多的结构上是否稳定?在 CNN 上有效的方法搬到 Transformer 上还能不能用?这些问题的答案散落在不同论文中,没有一个统一的视角能把它们串起来。

第三个问题是缺乏面向选型的总结。文献中的“对比表”通常以方法为行、以数据集为列,告诉你哪个方法在哪个数据集上更好,但工程师面对的真实问题是反过来的——给定一个部署目标(比如“在 Tiny-ImageNet 上把 ResNet-50 压到原模型一半的算力,精度损失不超过 2%”),应该选哪个方法、设置什么超参数。这种“从场景反推方法”的视角在现有文献中几乎缺席。

本研究的意义,就是把这三个问题尽可能补上。

工程层面,统一的实验框架本身就是一个交付物。所有方法在相同的训练配置、相同的微调策略、相同的评估口径下完成对比,产出的 177 条实验记录构成了一个可信的横向对比基准。后续如果有新方法出现,可以直接接入这个框架做扩展,而不必从头重复所有基线。

理论层面,在统一框架下能观察到一些单一论文难以发现的现象。比如 Slimming 在带 BN 的简单 CNN 上是几乎最好的方法之一,但在 VGG-19/CIFAR-100 上 70% 剪枝率会发生灾难性失稳;比如 Transformer 在 30%-50% 中等剪枝率下,Magnitude 和 Taylor 居然能让精度反升,而基于渐进正则化的 GrowingReg 反而表现最弱——这与 CNN 上得到的结论方向完全相反;比如 ResNet-50 比 ResNet-34 在剪枝下更鲁棒——这些现象单看哪一组实验都很难下结论,只有在足够多模型、足够多数据集、足够多剪枝率的交叉对比中才能浮现出来。这些现象背后反映的是网络冗余分布、归一化机制、模型容量等更深层的问题,值得后续研究深入。

实践层面,本研究最终给出的剪枝方法选型表,直接以“部署场景”为入口,告诉工程师在不同的目标下应该如何取舍。这份表本身不复杂,但它是建立在 177 组实验之上的,有数据支撑而不是经验直觉。对于希望把剪枝技术真正落地的人来说,这种“场景—方法”映射是最实用的。

## 1.2 国内外研究现状

剪枝并不是新课题。从上世纪 90 年代 Optimal Brain Damage<sup>[5]</sup> 提出基于二阶导数的权重重要度评估开始,这个方向就在持续发展。深度学习兴起后,剪枝的研究密度明显提升。这一节梳理与本研究最相关的几条线索。

### 1.2.1 基于重要度的剪枝方法

最直观的剪枝思路是给每个参数(或通道、滤波器)打一个重要度分数,然后删掉分数最低的部分。差异主要在于“重要度”怎么定义。

Han 等人在 2015 年提出的 Magnitude Pruning<sup>[6]</sup> 用权重的绝对值大小来衡量重要度,理由很朴素——一个权重的绝对值越接近零,它对网络输出的影响越小,删掉它的代价越小。这个方法简单到近乎平凡,但在大量场景下都很有效,直到今天仍然是剪枝研究中最常被对比的基线之一。Li 等人将这一思路推广到滤波器级别<sup>[7]</sup>,以一整个滤波器的 L1 范数作为重要度,直接删除整个通道,得到结构化稀疏的网络,使剪枝结果可以直接被现有硬件加速。

Molchanov 等人提出基于一阶泰勒展开的重要度估计<sup>[8]</sup>,核心思想是用“删除某个通道后,损失函数会变化多少”作为重要度。具体实现上,泰勒重要度近似为权重与梯度的乘积。这个方法比纯粹的范数剪枝多考虑了一个维度——不仅看权重本身大不大,还看它在当前任务下被网络“用得多不多”。在多个基准上,Taylor 剪枝比 Magnitude 略优。

Fang 等人在 2024 年提出的 Isomorphic Pruning<sup>[9]</sup> 是较新的代表性工作,从子结构同构性的角度处理多分支、混合算子(自注意力、深度可分卷积、残差连接)等异构网络在重要度比较时的尺度不一致问题。它的实现复杂度高于 Magnitude 和 Taylor,但提供了一种针对现代网络架构差异更友好的重要度评估视角。

这三种方法是本研究中“通用型重要度方法”的代表。它们都有一个共同特点:不针对特定网络结构,可以套用在 ResNet、VGG、MobileNet 甚至 Vision Transformer 上,通用性强。但通用性也意味着它们没有针对性优化,在某些特殊结构上未必是最优选择。

### 1.2.2 Network Slimming:基于 BN 缩放因子的稀疏化诱导

Liu 等人在 2017 年提出的 Network Slimming<sup>[10]</sup> 是基于正则化诱导稀疏的代表性早期工作。它的核心机制是利用 Batch Normalization 层的缩放因子(γ)。在标准的 BN 计算中,γ 起到对每个通道做仿射变换的作用,如果某个通道的 γ 接近零,意味着这个通道的输出在 BN 之后被压成接近零的值,对后续层的贡献微乎其微。

基于这个观察,Slimming 在训练阶段对所有 BN 层的 γ 施加 L1 正则化,诱导网络自己学出一个稀疏的 γ 分布。训练结束后,按全局阈值删除 γ 最小的通道,再做微调恢复精度。整个流程的优雅之处在于——它不需要事后定义复杂的重要度函数,稀疏性是训练过程中自动浮现出来的。

Slimming 在 VGGNet 上的效果非常突出,原论文报告在 VGGNet 上实现了 20 倍的模型尺寸压缩和 5 倍的 FLOPs 削减。但它的局限性也很明显——它绑定 BN 层。对于不含 BN 的网络(比如某些 Transformer 变体),它直接不适用;对于 BN 之外还有跳连、bottleneck 等复杂结构的深层网络,γ 的稀疏化可能影响残差路径的稳定性。这一点本研究的实验中会有清晰的体现。

### 1.2.3 GrowingReg:基于渐进正则化的稀疏化(本文标记为 DMC)

> **方法命名说明**:本研究中标记为“DMC”的方法,在实验记录、CSV 表格和图表中均使用此命名,但具体实现并非 Gao 等人 2020 年提出的同名“Discrete Model Compression”(基于离散门控变量与 FLOPs 硬约束),而是 Wang 等人 2021 年提出的 Neural Pruning via Growing Regularization(GrowingReg)<sup>[11]</sup>,对应 Torch-Pruning 库中的 `GrowingRegPruner` 接口。两者都属于训练阶段识别冗余通道的范式,但具体机制完全不同。本文为保持实验图表与数据记录的一致性沿用 DMC 这一标签,所有算法描述与机制分析按 GrowingReg 的实际实现进行。

Wang 等人 2021 年提出的 GrowingReg 与 Slimming 在思路上相通——都通过训练阶段的正则化诱导稀疏——但作用对象和正则化强度策略都不同。Slimming 对 BN-γ 施加恒定强度的 L1 正则,GrowingReg 直接对一批“候选可剪通道”对应的卷积权重施加 L2 正则,且**正则化强度随训练步数线性增大**。

渐进增强正则化的关键好处是给网络更长的适应窗口。当 λ 从小到大平稳增长时,真正不重要的权重会更早被压向零,而暂时不重要但其实承担功能的权重会通过反向传播补偿性地增大,最终权重分布形成明显的“鸿沟”,鸿沟下方的权重就是真正可以删除的部分。相比一次性大力剪枝再微调,这种渐进过程对网络的扰动更平滑。

GrowingReg 的设计本身没有绑定特定的归一化层,通用性比 Slimming 更强。但它的渐进正则化机制最初是为 SGD 优化器设计的,在 AdamW 这类把权重衰减解耦的优化器下,渐进 L2 正则与 AdamW 自带的权重衰减可能产生相互干扰;再叠加 Transformer 的 LayerNorm 在通道维度上不像 BN 那样直接缩放每个通道的输出,GrowingReg 的稀疏化信号在 Transformer 上不容易稳定建立。本研究的 Transformer 实验会进一步呈现这一点——结果与“通用方法应当能直接迁移”的常规预期出现了明显出入。

### 1.2.4 综述与近期进展

Cheng 等人在 2024 年发表于 IEEE TPAMI 的剪枝综述<sup>[4]</sup> 梳理了从早期方法到最新进展的整个谱系,把剪枝研究分为通用/专用加速、剪枝时机(训练前、训练中、训练后)、剪枝准则、学习剪枝策略等多个维度,统计了 2020 至 2024 年间发表的剪枝相关论文超过三千篇。这一统计本身就说明剪枝是一个仍在快速演进的研究方向。

近年的一些新进展包括 Lottery Ticket Hypothesis 引发的“先剪后训”思路、基于强化学习的自动剪枝、以及面向 Transformer 的专门剪枝方法等。这些新方向尚未在工程实践中形成标准做法。本研究的对比对象选择 Magnitude、Taylor、Isomorphic、Slimming 和基于 GrowingReg 的 DMC 这五种,理由是它们覆盖了“通用 vs 专用”、“重要度评分 vs 正则化诱导”、“经典 vs 较新”几个关键维度,能在合理的实验规模下提供一个有代表性的横向视图。

## 1.3 主要工作

围绕“剪枝方法的系统对比与场景化选型”这一核心目标,本研究完成的主要工作如下。

**统一剪枝评估框架的构建**。框架在数据加载、模型训练、剪枝执行、微调恢复、性能评估各个环节都做了模块化设计,所有方法共享同一套训练超参数、相同的微调策略、相同的评估指标。框架支持 CIFAR-10、CIFAR-100、Tiny-ImageNet 三个数据集,接入 11 种基础模型,统一执行 5 种剪枝方法,在 4 档剪枝率下交叉运行,最终得到 177 条完整的实验记录。

**Network Slimming 与 DMC(GrowingReg)的复现**。这两种方法是任务书明确要求复现的重点。Slimming 的实现包括稀疏化训练阶段对所有 BN 缩放因子施加 L1 正则、剪枝阶段按全局阈值删除小 γ 通道、微调阶段恢复精度三个步骤,全过程在统一框架内完成。DMC 在本研究中对应 Torch-Pruning 库中的 GrowingRegPruner,基于 Wang 等人 2021 年提出的渐进 L2 正则化机制实现,关键环节包括候选通道识别、正则化强度的线性增长调度、稀疏化训练后的阈值剪枝等。两种方法在多个数据集上的复现结果与原论文报告的趋势一致,验证了框架的可靠性。

**多维度的对比与机制分析**。研究不止报告“哪个方法精度更高”,而是从精度-效率帕累托前沿、层级通道保留分布、跨剪枝率敏感性、跨数据集泛化性等多个维度展开分析。一些与直觉不符的现象——比如 Slimming 在 VGG-19/CIFAR-100 上 70% 剪枝率突然崩盘、Transformer 在中低剪枝率下精度反升、ResNet-50 比 ResNet-34 更鲁棒——都通过这种多维分析得到了清晰的呈现。

**Transformer 与 CNN 的对比实验**。这部分是任务书要求之外的补充工作。考虑到 Vision Transformer 在视觉任务中的快速兴起,把剪枝方法的对比延伸到 Transformer 上有明显的实用价值。研究在 Tiny-ImageNet 上对 ViT-Small、DeiT-Small、Swin-Tiny 三种 Transformer 结构进行了 Magnitude、Taylor、DMC 三种方法的剪枝对比,得到了与 CNN 上完全不同的结论。

**工程导向的剪枝方法选型表**。这是本研究最终交付的核心成果之一。选型表以部署场景(压缩目标、模型类型、可接受的精度损失)为入口,把“应该用哪种剪枝方法”的判断条件落到具体可查的表格中。这份表的依据完全来自本研究的 177 组实验,有据可查,不依赖经验直觉。

## 1.4 论文组织结构

本论文共五章。

**第一章绪论**介绍研究背景、剪枝技术的国内外研究现状,明确本研究的目标与主要工作。

**第二章相关技术与理论基础**介绍深度学习模型压缩的基本概念,展开介绍剪枝方法的分类体系、重要度评估机制、稀疏化诱导原理、渐进正则化机制等核心理论。

**第三章研究方法与实验设计**详细描述统一剪枝评估框架的设计与实现,包括数据流水线、训练协议、剪枝实现、微调策略、评估指标等关键环节。

**第四章实验与结果分析**呈现 177 组实验的核心发现。从精度-效率权衡、层级结构演变、跨剪枝率行为、跨数据集泛化、Transformer vs CNN 对比等多个角度展开分析。本章是论文的核心,也是后续选型建议的依据。

**第五章总结与展望**汇总本研究的主要贡献,给出面向工程实践的剪枝方法选型表,并讨论本研究的局限性和未来可能的扩展方向。

---

## 第一章参考文献

[1] KRIZHEVSKY A, SUTSKEVER I, HINTON G E. ImageNet Classification with Deep Convolutional Neural Networks[C]//Advances in Neural Information Processing Systems (NIPS). 2012: 1097-1105.

[2] SIMONYAN K, ZISSERMAN A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]//International Conference on Learning Representations (ICLR). 2015.

[3] HE K, ZHANG X, REN S, et al. Deep Residual Learning for Image Recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.

[4] CHENG H, ZHANG M, SHI J Q. A Survey on Deep Neural Network Pruning: Taxonomy, Comparison, Analysis, and Recommendations[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024, 46(12): 10558-10578.

[5] LECUN Y, DENKER J S, SOLLA S A. Optimal Brain Damage[C]//Advances in Neural Information Processing Systems (NIPS). 1990: 598-605.

[6] HAN S, POOL J, TRAN J, et al. Learning both Weights and Connections for Efficient Neural Networks[C]//Advances in Neural Information Processing Systems (NIPS). 2015: 1135-1143.

[7] LI H, KADAV A, DURDANOVIC I, et al. Pruning Filters for Efficient ConvNets[C]//International Conference on Learning Representations (ICLR). 2017.

[8] MOLCHANOV P, TYREE S, KARRAS T, et al. Pruning Convolutional Neural Networks for Resource Efficient Inference[C]//International Conference on Learning Representations (ICLR). 2017.

[9] FANG G, MA X, MI M B, et al. Isomorphic Pruning for Vision Models[C]//Proceedings of the European Conference on Computer Vision (ECCV). 2024.

[10] LIU Z, LI J, SHEN Z, et al. Learning Efficient Convolutional Networks through Network Slimming[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV). 2017: 2755-2763.

[11] WANG H, QIN C, ZHANG Y, et al. Neural Pruning via Growing Regularization[C]//International Conference on Learning Representations (ICLR). 2021.

> **说明**:本章参考文献相比上一版**移除了 Gao et al. 2020 (DMC)**,改为引用 **Wang et al. 2021 (GrowingReg)**,与第二、第三章的修正保持一致,反映 DMC 标签下实际使用的算法。最终整合 Word 时,所有章节的参考文献会汇总到正文末尾的“参考文献”统一编号。

