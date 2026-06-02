# 第五章 总结与展望

第四章用 177 组实验数据回答了“五种剪枝方法在不同模型、不同剪枝率、不同数据集下表现如何”。这一章把所有讨论收回到第一章提出的问题——工程师面对一个真实的部署场景,应该用哪种剪枝方法、设置什么参数、能预期什么结果。这一章不再做实验分析,而是把整个研究的产出整理为可直接查阅的工程参考。

## 5.1 研究工作总结

本研究围绕“剪枝方法的系统对比与场景化选型”这一目标,完成的主要工作可以归并为四件事。

**一是构建了一个统一的剪枝评估框架**。这个框架基于 PyTorch 与 Torch-Pruning 实现,支持三个数据集(CIFAR-10、CIFAR-100、Tiny-ImageNet)、十一种基础模型(覆盖 ResNet 系列、VGG 系列、MobileNetV2、ViT-Small、DeiT-Small、Swin-Tiny)、五种剪枝方法(Magnitude、Taylor、Isomorphic、Slimming、DMC)在四档剪枝率下的交叉对比。框架在数据流水线、训练协议、剪枝实现、微调策略、评估指标六个层面做了模块化设计,所有方法共享完全相同的训练超参数与微调配置,最终生成 177 组带完整记录的实验数据。这套框架本身是后续研究可以继续扩展的基础设施——新方法接入只需要实现一个剪枝接口,无需重跑所有基线。

**二是完成了 Network Slimming 与 DMC 两种方法的复现**。这两种方法是任务书明确要求的复现对象。Slimming 的实现严格遵循 Liu 等人 2017 年原文,在所有 BN 层的缩放因子上施加 L1 正则,稀疏化训练后按全局阈值删除小 γ 通道。本研究中标记为 DMC 的方法实际采用 Wang 等人 2021 年提出的 GrowingReg(Neural Pruning via Growing Regularization)实现——基于渐进 L2 正则化诱导权重分离,候选通道由 Magnitude 排序识别,正则化强度从 $10^{-4}$ 线性增长到 1。两种方法在统一框架内的复现结果与各自原论文报告的趋势一致,验证了实验结果的可信度。

**三是从多维度展开了系统性对比**。研究不限于报告“哪种方法精度更高”这种单一指标,而是从精度-效率帕累托前沿、跨剪枝率敏感性、各方法在不同模型上的稳定性、50% 剪枝率横向对比、跨数据集泛化、Transformer vs CNN 反差六个角度展开。这种多维视角让一些单一论文难以观察到的现象浮现出来——Slimming 在 VGG-19/CIFAR-100 上 70% 剪枝率的灾难性失稳、Transformer 上 Magnitude 与 Taylor 的精度反升、ResNet-50 比 ResNet-34 显著更鲁棒,这三个现象都不是某一组实验能给出的结论,而是横向交叉对比的产物。

**四是把对比结果落地为工程可用的选型表**。这是本研究区别于纯方法论文的核心交付物,在 5.3 节展开。

## 5.2 核心发现的工程含义

第四章 4.7 节已经把四个核心发现呈现过一次。这里重新审视一遍,但角度从“现象描述”切换到“工程含义”——也就是说,如果一个工程师把这四个发现作为决策依据,他实际上能省下哪些试错成本。

**通用型重要度方法在 CNN 上的趋同**意味着在大多数 CNN 部署场景下,选用 Magnitude、Taylor 还是 Isomorphic 三者中的任何一种,精度损失差异通常不到 1pp。考虑到 Magnitude 的实现成本最低(无需梯度计算、无需子结构对齐),工程上没有特别理由选用更复杂的方法——除非目标架构是 ResNet 这一类带跳连和异构卷积的网络,Isomorphic 的同构分组机制能带来 1-2pp 的额外收益。

**Slimming 在简单 BN-CNN 上的优势与在深层链式网络上的脆弱性**直接划出了它的适用边界。在 VGG-16、MobileNetV2 这类带 BN 的简单结构上,Slimming 在 50% 剪枝率下精度损失分别仅 0.06pp 和 0.05pp,几乎无损,即使在 70% 重度剪枝下也保持在 0.42-1.99pp(虽然此时 FLOPs 削减率略低于其他方法);但在 VGG-19/CIFAR-100 这种深层链式网络上 70% 剪枝率会从 6.59pp 跳到 71.81pp 这种灾难。工程上的启示是——Slimming 是个“在边界内极优、在边界外极差”的方法,不能凭中等剪枝率的好结果推广到任意深度的链式网络,但它在浅层链式 BN-CNN 上的优势在中重度剪枝下都是稳定存在的,这一点之前的剪枝研究通常因为只关注 50% 剪枝率而被忽略。工程上的启示是——Slimming 是个“在边界内极优、在边界外极差”的方法,不能凭中等剪枝率的好结果推广到高剪枝率,也不能凭一种 BN-CNN 上的成功推广到所有 BN-CNN。

**Transformer 上的反转现象**改变了“剪枝必然损失精度”这一常规预期。在 ViT/DeiT/Swin 上 30%-50% 剪枝率做基于重要度的剪枝(尤其是 Taylor),精度反而有大概率提升,Taylor 在 DeiT-Small 上 30% 剪枝率甚至能让精度提升 5.22pp。工程上,这意味着对 Transformer 部署场景应该主动尝试中等剪枝率,而不是出于“保险”考虑只做轻度剪枝——后者对 Transformer 来说是反向操作。

**模型容量主导剪枝鲁棒性**给出了一条“先选模型再选方法”的优先级。Tiny-ImageNet 上 ResNet-50 在 50% 剪枝率下五方法平均损失 1.7pp,ResNet-34 是 5.84pp,差距数倍。如果一个项目的精度损失预算紧张,应该先考虑用更大容量的基础模型,再在该模型上选剪枝方法,而不是反过来——后者在很多情况下是无效的优化路径。

## 5.3 面向工程实践的剪枝方法选型表

把上述四个发现合并起来,可以为常见部署场景给出具体的方法推荐。选型表按“模型类型 × 压缩目标”做二维划分,如表 5.1 所示。

**表 5.1 剪枝方法工程选型表**

| 模型类型 | 压缩强度 | 推荐方法 | 预期精度损失 | 备注与依据 |
|---|---|---|---|---|
| 简单 BN-CNN(VGG-16、MobileNetV2 等链式或浅层结构) | 中度(30%-50%) | **Slimming** | 0-1pp | VGG-16 50% 剪枝率精度损失 0.06pp;MobileNetV2 50% 剪枝率损失 0.05pp,均近乎无损 |
| 简单 BN-CNN | 重度(70%-85%) | **Slimming(若可接受较低 FLOPs 削减率)否则用 Isomorphic** | Slimming 0.4-2pp / Iso 8-26pp | VGG-16 70% 剪枝率下 Slimming 损失仅 1.99pp(FLOPs 削减 58.61%),Iso 损失 8.20pp(削减 91.30%);MobileNetV2 70% Slimming 损失 0.42pp(削减 57.69%),Iso 损失 11.63pp(削减 89.59%)。Slimming 在该档实际压缩程度低于其他方法,精度优势部分源自此 |
| 带跳连的小型 CNN(ResNet-32 等) | 中度(30%-50%) | **Isomorphic 优先,避免 Slimming** | 7-8pp(50%) | ResNet-32 50% 剪枝率 Isomorphic 损失 7.43pp,Magnitude 8.90pp,Taylor 10.22pp,Slimming 13.40pp |
| 带跳连的小型 CNN | 重度(70%-85%) | **Slimming(若可接受较低 FLOPs 削减)否则 Isomorphic** | Slimming 21-30pp / Iso 23-43pp | ResNet-32 70% 剪枝率 Slimming 损失 21.78pp(FLOPs 削减 79.21%),Iso 23.14pp(削减 91.25%);该档剪枝整体损失已显著,需综合权衡 |
| 大容量 CNN(ResNet-50 及以上) | 中度(30%-50%) | **任意通用方法**(Magnitude 兜底) | 0.5-2pp | 五方法在 ResNet-50 50% 剪枝率下平均损失 1.7pp,各方法间差异不到 0.5pp,选最简单的 Magnitude 即可 |
| 深层链式 CNN(VGG-19 类) | 高于 50% | **避免 Slimming** | — | VGG-19 70% 剪枝率 Slimming 精度损失 71.81pp,模型彻底失效;改用任意通用方法损失约 30pp,虽高但仍是可分类模型 |
| MobileNet 类深度可分卷积网络 | 重度(70%-85%) | **Isomorphic** | 11-26pp | MobileNetV2 70% Iso 损失 11.63pp,Magnitude 24.82pp,Taylor 26.23pp;同构分组机制能有效处理深度可分卷积的尺度差异 |
| Vision Transformer(ViT、DeiT、Swin) | 中度(30%-50%) | **Taylor 首选,Magnitude 次选** | **可能为负**(精度提升) | 12 个数据点中 11 个为精度提升;Taylor 6 个数据点平均提升 4.07pp,Magnitude 平均 2.04pp;Taylor 在 DeiT-Small 30% 剪枝率提升 5.22pp,为本研究全部 177 组实验中最显著的提升 |
| Vision Transformer | 重度(70%) | **Taylor**(且需配合微调) | -1 至 +5pp | 70% 剪枝率下 Taylor 在 DeiT/Swin 上仍能维持基线水平甚至略有提升,Magnitude 此时已开始下降(2.43-5.62pp) |
| 任意架构 | 任意剪枝率 | **避免使用 DMC(GrowingReg)** | — | 训练成本约为 Magnitude 的 3-4 倍;CNN 上结果与 Magnitude 高度重合,精度损失差不超过 0.2pp;Transformer 上反而是三种方法中表现最差的(0.67-2.78pp 损失) |

把这张表的核心规律显式化:
第一,Slimming 在重度剪枝下并非如直觉所认为的那样失稳——除了 VGG-19 这一个深层链式特例,Slimming 在 VGG-16、MobileNetV2、ResNet-32 等多个架构的 70% 剪枝率下都能保持低于其他方法的精度损失。但需要特别注意的是,Slimming 在重度剪枝下的“低损失”伴随着“低 FLOPs 削减率”——它倾向于在 BN-γ 阈值确定时保留更多通道,实际压缩程度低于按预算严格削减的其他方法。在工程选型时,如果目标是“精度优先”,Slimming 是正确选择;如果目标是“必须达到某个 FLOPs 预算”,Magnitude/Taylor/Isomorphic 在该档剪枝率下更能保证压缩到位。
第二,MobileNetV2 这种深度可分卷积主导的结构在重度剪枝下应优先选 Isomorphic。50% 剪枝率以下三种通用方法差距不大,但 70% 以上 Isomorphic 比 Magnitude/Taylor 好出 13pp 以上——同构分组机制对深度可分卷积尺度不一致问题的处理价值,在重度剪枝下才显现出来。
第三,默认从 Magnitude 起步。Magnitude 实现成本与训练成本均最低,且在大容量 CNN 中等剪枝率下与更复杂方法的差距小于 1pp。先用 Magnitude 跑一遍,如果精度损失在预算内即可收工,不需要迁移到更复杂的方法。
第四,架构选择优先于方法选择。如果项目允许调整基础模型,应该先评估能否用更大容量的模型——容量带来的剪枝鲁棒性提升通常大于换一种剪枝方法。
第五,Transformer 是单独的策略空间。CNN 上“剪枝率越低越保险”的直觉在 Transformer 上不成立。对 ViT/DeiT/Swin,中等剪枝率(30%-50%)是免费的精度提升机会,Taylor 在三种 Transformer 上 30% 剪枝率三个数据点全部为正提升(平均 4.92pp),工程上应主动尝试而非回避。Taylor 在 6 个 Transformer 中等剪枝率数据点上的平均提升幅度(4.07pp)接近 Magnitude(2.04pp)的两倍,且方差更小,这就是表中“Taylor 首选”的具体依据。


## 5.4 研究局限性

诚恳地说,本研究有三点比较明显的局限。

**第一,实验硬件规模决定了模型与数据集选择**。所有实验在一块 NVIDIA RTX 3060 Laptop(6GB 显存)的 WSL2 环境下完成,这意味着研究只能覆盖到 Tiny-ImageNet 这一档数据集规模和 ResNet-50 这一档模型规模。完整 ImageNet 上的 ResNet-101、ResNet-152 这种主流工业部署对象,以及更大的 Vision Transformer(如 ViT-Base、ViT-Large),都未能纳入对比。本研究的结论在中等规模任务上是可靠的,但推广到大规模任务时需要谨慎——尤其是“模型容量主导剪枝鲁棒性”这一发现,在更大模型上的具体形态可能不同。

**第二,DMC 的实现策略需要在此明确说明**。任务书原文要求复现的 DMC 是 Gao 等人 2020 年在 CVPR 发表的 Discrete Model Compression(基于离散门控变量与 FLOPs 硬约束的方法)。在实际实现阶段考察主流结构化剪枝工具链后,本研究采取了一个工程上的折中——使用 Wang 等人 2021 年在 ICLR 发表的 GrowingReg(Neural Pruning via Growing Regularization)作为 DMC 的替代实现。这一选择基于三点考虑:其一,Gao 2020 原版 DMC 的离散门控变量设计需要修改深度学习框架底层算子,在 PyTorch 主流剪枝工具(包括 Torch-Pruning)中并无直接可用的开源实现,从头复现需要在 6GB 显存的开发环境下做大量底层重构,工程风险较高;其二,GrowingReg 与 Gao 2020 同属“训练阶段识别冗余通道”的研究范式,机制上同源,作为对比对象能有效代表这一类方法在统一框架下的行为;其三,Torch-Pruning 库对 GrowingReg 的官方支持(`GrowingRegPruner` 接口)使其能够与本研究框架内的其他四种方法在完全一致的工程实现下做公平对比,这一点对于“统一对比框架”的核心目标至关重要。

实验记录、CSV 与可视化图表中沿用 DMC 这一标签是为保持实验追溯一致性,但本论文对该方法的所有机制描述、性能分析、工程建议均按 GrowingReg 实际机制进行,前述章节已多处明确说明。需要承认的是,本研究关于“DMC”的所有结论严格地讲只对 GrowingReg 成立,与 Gao 2020 原版 DMC 是否表现一致仍是开放问题——5.5 节将该问题列为未来工作的明确方向之一。

**第三,Transformer 上“精度反升”现象的因果机制是基于已有结果的合理推断,而非通过对照实验严格验证**。4.6.2 节解释 DMC 在 Transformer 上失效时,提出了“AdamW 解耦权重衰减与 GrowingReg 渐进 L2 不一致 + LayerNorm 削弱通道独立性”两条机制路径。这两条解释与现有结果一致,但本研究没有专门设计对照实验(比如把 Transformer 的优化器换成 SGD 重跑 DMC、或在保持 AdamW 的前提下把 LayerNorm 替换为 GroupNorm),无法严格区分两种机制各自的贡献。这是一个明确的未尽工作。

## 5.5 未来工作展望

针对上述局限,未来可以从几个方向继续推进。

**扩展实验规模到完整 ImageNet 与更大模型**。如果有更充足的算力,把 ResNet-101/152、ViT-Base、Swin-Base 纳入对比,可以验证“模型容量主导”这一发现在工业级任务上的具体形态。特别是 ResNet-101 vs ResNet-50 vs ResNet-34 在同一数据集下三档容量的对比,能给出更精细的“容量-鲁棒性”曲线。

**针对 Transformer 反升现象做对照实验**。围绕 4.6.2 节提出的两条机制假设设计专门实验:把 ViT 的优化器从 AdamW 换为 SGD 并保持其他设置不变,观察 DMC 表现是否改善;把 LayerNorm 替换为 GroupNorm 或 BatchNorm,观察简单重要度方法的精度反升是否消失。这两组对照实验可以分离 AdamW 和 LayerNorm 各自的贡献,进一步收敛机制解释。

**复现真正的 DMC(Gao 2020)并与 GrowingReg 横向对比**。基于离散门控变量与 FLOPs 硬约束的原版 DMC 在 Transformer 上的表现是开放问题。如果原版 DMC 也表现出与 GrowingReg 类似的失效,那本研究中关于“训练阶段稀疏化诱导方法在 Transformer 上不友好”的判断可以推广到一类方法;如果原版 DMC 反而有效,那本研究的结论需要被局限到 GrowingReg 这一具体实现。

**把“模型容量 vs 方法选择”的相对重要性形式化**。本研究观察到 Tiny-ImageNet 上“容量差异 ≈ 3 倍方法差异”,但这只是一个数据集上的观察。如果能在更多数据集和更宽容量范围下做系统性测量,可以建立一个量化的“剪枝鲁棒性预算分配”模型,告诉工程师在什么情况下应该投入资源升级模型、什么情况下应该投入资源调优方法。这是把本研究的工程启示进一步形式化的方向。

剪枝技术发展到今天,新方法的边际收益已经在缩小,真正欠缺的是把已有方法的适用边界划清楚。本研究是这条路径上的一次尝试。

---

## 第五章参考文献

[1] LIU Z, LI J, SHEN Z, et al. Learning Efficient Convolutional Networks through Network Slimming[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV). 2017: 2755-2763.

[2] WANG H, QIN C, ZHANG Y, et al. Neural Pruning via Growing Regularization[C]//International Conference on Learning Representations (ICLR). 2021.

[3] FANG G, MA X, SONG M, et al. DepGraph: Towards Any Structural Pruning[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2023: 16091-16101.

> **说明**:本章引用文献均与前述章节重复,无新增。最终整合 Word 时,所有章节的参考文献会汇总到正文末尾的“参考文献”统一编号。