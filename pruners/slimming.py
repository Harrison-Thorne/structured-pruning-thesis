"""
Network Slimming 剪枝实现
参考：Liu et al., "Learning Efficient Convolutional Networks through Network Slimming", ICCV 2017

核心流程：
  1. 稀疏化训练（在 train_slimming.py 中通过 sparse_lambda 参数完成）
  2. 全局阈值剪枝：收集所有 BN 层 γ，按百分位确定阈值，删除小于阈值的通道
  3. 构建新模型并迁移权重
"""

import torch
import torch.nn as nn
import numpy as np

from models.resnet_cifar import ResNet_CIFAR, BasicBlock


def get_bn_weights(model, prunable_bn_ids=None):
    """
    收集模型中 BN 层的 γ（weight）绝对值

    Args:
        prunable_bn_ids: 允许收集的 BN 模块 id 集合（set of int）。
                         为 None 时收集所有 BN2d（ResNet / VGG 场景）。
                         传入集合时只收集指定 BN（MobileNetV2 场景）。

    Returns:
        all_weights (Tensor): 拼接后的一维张量
        bn_modules (list): BN 模块列表（顺序与 all_weights 对应）
    """
    all_weights = []
    bn_modules = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if prunable_bn_ids is None or id(m) in prunable_bn_ids:
                all_weights.append(m.weight.data.abs().clone().cpu())
                bn_modules.append(m)
    return torch.cat(all_weights), bn_modules


def get_prune_threshold(model, prune_ratio, prunable_bn_ids=None):
    """
    按全局百分位确定剪枝阈值

    Args:
        model: 稀疏化训练后的模型
        prune_ratio: 剪枝比例，如 0.5 表示删除 γ 最小的 50% 通道
        prunable_bn_ids: 同 get_bn_weights（None = 所有 BN）

    Returns:
        threshold (float): 剪枝阈值
        all_weights (Tensor): 所有可剪 BN γ 绝对值（用于可视化）
    """
    all_weights, _ = get_bn_weights(model, prunable_bn_ids)
    threshold = float(torch.quantile(all_weights, prune_ratio))
    return threshold, all_weights


def get_channel_mask(bn_module, threshold):
    """
    根据阈值生成单个 BN 层的通道保留掩码

    Returns:
        mask (BoolTensor): True 表示保留
    """
    return bn_module.weight.data.abs() > threshold


def prune_resnet_cifar(model, prune_ratio, min_channels=2):
    """
    对 CIFAR ResNet 执行结构化通道剪枝

    处理细节：
    - 每个 BasicBlock 的 bn2 输出通道需与 shortcut 对齐
    - 当 shortcut 是 conv+bn 时（stride≠1 的第一个 block），shortcut 的通道数跟随 bn2
    - 当 shortcut 是 identity 时，同一 stage 内所有 block 的输出通道数必须一致
      → 对 identity shortcut 的 block，使用 stage 级联合掩码（取 OR）保证维度一致

    Args:
        model: 稀疏化训练后的模型
        prune_ratio: 全局剪枝比例（0~1）
        min_channels: 每层最少保留的通道数，防止通道数归零

    Returns:
        new_model: 剪枝后的新模型（参数已迁移）
        channel_info: dict，记录每层剪枝前后通道数
    """
    threshold, all_weights = get_prune_threshold(model, prune_ratio)
    print(f'剪枝阈值：{threshold:.6f}，剪枝比例：{prune_ratio}')

    # ---------- 第一步：收集每层的掩码 ----------
    # 我们逐 layer 逐 block 处理，处理 identity shortcut 的维度一致性问题

    def _make_mask(bn, threshold, min_ch):
        """生成掩码，保证至少保留 min_ch 个通道"""
        mask = bn.weight.data.abs() > threshold
        if mask.sum() < min_ch:
            # 保留 γ 最大的 min_ch 个通道
            topk_idx = bn.weight.data.abs().topk(min_ch).indices
            mask = torch.zeros_like(mask, dtype=torch.bool)
            mask[topk_idx] = True
        return mask

    # 收集初始卷积层（conv1+bn1）的掩码
    init_bn = model.bn1
    init_mask = _make_mask(init_bn, threshold, min_channels)

    # 逐 stage 处理
    # layer1：identity shortcut，输出通道数必须全 stage 一致
    # layer2/3：第一个 block 有 conv shortcut，后续 block identity shortcut
    layer_masks = {}  # key: (stage_idx, block_idx, 'bn1'|'bn2'), value: mask

    for stage_idx, layer in enumerate([model.layer1, model.layer2, model.layer3]):
        n_blocks = len(layer)

        # 先收集每个 block bn2 的独立掩码
        bn2_masks = []
        for blk_idx, block in enumerate(layer):
            mask2 = _make_mask(block.bn2, threshold, min_channels)
            bn2_masks.append(mask2)

        # identity shortcut 的 block（包括第一个 block 在 layer1 中）：
        # 同一 stage 的所有 block 输出通道数必须相同
        # 策略：取 OR（保留任意一个 block 希望保留的通道），保证不破坏维度
        has_conv_shortcut = (stage_idx > 0)  # layer2/3 第一个 block 有 conv shortcut

        if has_conv_shortcut:
            # block 0 有 conv shortcut，可独立剪枝
            # block 1..n-1 是 identity shortcut，输出通道须一致 → 取 OR
            identity_union = bn2_masks[1].clone()
            for i in range(2, n_blocks):
                identity_union = identity_union | bn2_masks[i]
            # 对 identity block 统一用 union 掩码
            for i in range(1, n_blocks):
                bn2_masks[i] = identity_union
        else:
            # layer1：所有 block 都是 identity shortcut，全部取 OR
            union_mask = bn2_masks[0].clone()
            for i in range(1, n_blocks):
                union_mask = union_mask | bn2_masks[i]
            bn2_masks = [union_mask] * n_blocks

        # bn1 掩码：独立，不受 shortcut 约束
        for blk_idx, block in enumerate(layer):
            mask1 = _make_mask(block.bn1, threshold, min_channels)
            layer_masks[(stage_idx, blk_idx, 'bn1')] = mask1
            layer_masks[(stage_idx, blk_idx, 'bn2')] = bn2_masks[blk_idx]

    # ---------- 第二步：统计通道信息 ----------
    channel_info = {}
    channel_info['conv1'] = {
        'before': model.bn1.num_features,
        'after': int(init_mask.sum())
    }
    for stage_idx, layer in enumerate([model.layer1, model.layer2, model.layer3]):
        for blk_idx in range(len(layer)):
            for pos in ['bn1', 'bn2']:
                mask = layer_masks[(stage_idx, blk_idx, pos)]
                key = f'layer{stage_idx+1}.{blk_idx}.{pos}'
                orig_ch = mask.shape[0]
                channel_info[key] = {'before': orig_ch, 'after': int(mask.sum())}

    # ---------- 第三步：构建新模型并迁移权重 ----------
    new_model = _build_pruned_model(model, init_mask, layer_masks)
    return new_model, channel_info, threshold, all_weights


def _copy_conv_bn(src_conv, src_bn, mask_in, mask_out,
                  dst_conv, dst_bn):
    """
    迁移一对 conv+bn 的权重

    Args:
        src_conv, src_bn: 原始层
        mask_in:  输入通道掩码（对应 src_conv 的 in_channels 维度）
        mask_out: 输出通道掩码（对应 src_conv 的 out_channels 维度）
        dst_conv, dst_bn: 目标层（已按新通道数创建）
    """
    # conv 权重：[out, in, kH, kW]
    w = src_conv.weight.data
    w = w[mask_out][:, mask_in]  # 先筛输出通道，再筛输入通道
    dst_conv.weight.data.copy_(w)

    # BN 参数
    dst_bn.weight.data.copy_(src_bn.weight.data[mask_out])
    dst_bn.bias.data.copy_(src_bn.bias.data[mask_out])
    dst_bn.running_mean.copy_(src_bn.running_mean[mask_out])
    dst_bn.running_var.copy_(src_bn.running_var[mask_out])


def _build_pruned_model(old_model, init_mask, layer_masks):
    """
    根据掩码构建通道裁减后的新 ResNet 模型，并迁移权重

    Returns:
        new_model: ResNet_CIFAR 实例，通道数已更新
    """
    num_classes = old_model.fc.out_features

    # 确定新的通道数配置
    def n_ch(mask):
        return int(mask.sum())

    # 计算每个 stage 的输出通道数（由 bn2 掩码决定）
    # 对于 layer1，所有 block 的 bn2 掩码相同（union）
    stage_out_ch = []
    for stage_idx in range(3):
        last_blk = len([m for k, m in layer_masks.items()
                        if k[0] == stage_idx and k[2] == 'bn2']) - 1
        mask = layer_masks[(stage_idx, last_blk, 'bn2')]
        stage_out_ch.append(n_ch(mask))

    # 动态构建新模型
    # 为了简洁，直接操作 old_model 的参数迁移到 new_model
    # new_model 使用与 old_model 相同的 block 数
    n_blocks = [len(old_model.layer1), len(old_model.layer2), len(old_model.layer3)]
    new_model = _create_resnet_pruned(n_blocks, init_mask, layer_masks, num_classes)

    # 迁移 conv1 + bn1
    mask_all_in = torch.ones(3, dtype=torch.bool)  # 输入 RGB 3 通道全保留
    _copy_conv_bn(old_model.conv1, old_model.bn1,
                  mask_all_in, init_mask,
                  new_model.conv1, new_model.bn1)

    # 迁移各 stage
    prev_out_mask = init_mask
    for stage_idx, (old_layer, new_layer) in enumerate(
            zip([old_model.layer1, old_model.layer2, old_model.layer3],
                [new_model.layer1, new_model.layer2, new_model.layer3])):
        for blk_idx, (old_blk, new_blk) in enumerate(zip(old_layer, new_layer)):
            mask_bn1 = layer_masks[(stage_idx, blk_idx, 'bn1')]
            mask_bn2 = layer_masks[(stage_idx, blk_idx, 'bn2')]

            # conv1 + bn1
            _copy_conv_bn(old_blk.conv1, old_blk.bn1,
                          prev_out_mask, mask_bn1,
                          new_blk.conv1, new_blk.bn1)
            # conv2 + bn2
            _copy_conv_bn(old_blk.conv2, old_blk.bn2,
                          mask_bn1, mask_bn2,
                          new_blk.conv2, new_blk.bn2)

            # shortcut（conv+bn）
            if len(old_blk.shortcut) > 0:
                _copy_conv_bn(old_blk.shortcut[0], old_blk.shortcut[1],
                              prev_out_mask, mask_bn2,
                              new_blk.shortcut[0], new_blk.shortcut[1])

            prev_out_mask = mask_bn2

    # 迁移 fc
    new_model.fc.weight.data.copy_(old_model.fc.weight.data[:, prev_out_mask])
    new_model.fc.bias.data.copy_(old_model.fc.bias.data)

    return new_model


def _create_resnet_pruned(n_blocks, init_mask, layer_masks, num_classes):
    """
    根据剪枝后的通道数动态构建新 ResNet 实例

    不复用 ResNet_CIFAR.__init__ 的 _make_layer（因为通道数不再规则），
    而是手动逐 block 构建。
    """

    def n_ch(mask):
        return int(mask.sum())

    model = nn.Module()

    # conv1 + bn1
    out_ch = n_ch(init_mask)
    model.conv1 = nn.Conv2d(3, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
    model.bn1 = nn.BatchNorm2d(out_ch)
    model.avgpool = nn.AdaptiveAvgPool2d(1)

    # 构建各 stage
    prev_out_ch = out_ch
    for stage_idx in range(3):
        blocks = []
        stride = 1 if stage_idx == 0 else 2
        n_blk = n_blocks[stage_idx]
        for blk_idx in range(n_blk):
            mask_bn1 = layer_masks[(stage_idx, blk_idx, 'bn1')]
            mask_bn2 = layer_masks[(stage_idx, blk_idx, 'bn2')]
            ch1 = n_ch(mask_bn1)
            ch2 = n_ch(mask_bn2)
            s = stride if blk_idx == 0 else 1

            blk = _make_basic_block(prev_out_ch, ch1, ch2, stride=s)
            blocks.append(blk)
            prev_out_ch = ch2

        setattr(model, f'layer{stage_idx+1}', nn.Sequential(*blocks))

    # fc
    model.fc = nn.Linear(prev_out_ch, num_classes)

    # 注册 forward 方法
    model.forward = _make_forward(model)

    return model


def _make_basic_block(in_ch, mid_ch, out_ch, stride):
    """构建一个通道数可变的 BasicBlock"""
    blk = nn.Module()
    blk.conv1 = nn.Conv2d(in_ch, mid_ch, 3, stride=stride, padding=1, bias=False)
    blk.bn1 = nn.BatchNorm2d(mid_ch)
    blk.conv2 = nn.Conv2d(mid_ch, out_ch, 3, stride=1, padding=1, bias=False)
    blk.bn2 = nn.BatchNorm2d(out_ch)

    if stride != 1 or in_ch != out_ch:
        blk.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch)
        )
    else:
        blk.shortcut = nn.Sequential()

    def _forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)

    import types
    blk.forward = types.MethodType(_forward, blk)
    return blk


def _make_forward(model):
    """为剪枝后的模型绑定 forward 方法"""
    import types
    import torch.nn.functional as F

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

    return types.MethodType(forward, model)
