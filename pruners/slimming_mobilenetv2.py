"""
MobileNet-V2 CIFAR 的 Network Slimming 剪枝实现

可剪通道：仅 InvertedResidual 中 expand_ratio > 1 的 expand pointwise BN
不可剪：
  - depthwise BN（groups > 1，通道数必须与 DW conv 的 groups 一致）
  - project BN（输出通道受残差连接约束）
  - 第一层和最后层的 BN

剪枝效果：
  pruned_expand_ch / original_expand_ch 决定 FLOPs 削减比例
  由于 expand_ratio=6，expand_ch 占大头，即使只剪 expand 仍有显著压缩
"""

import torch
import torch.nn as nn
import types

from models.mobilenetv2_cifar import MobileNetV2_CIFAR, InvertedResidual
from pruners.slimming import get_prune_threshold


def prune_mobilenetv2_cifar(model, prune_ratio, min_channels=2):
    """
    对 CIFAR MobileNet-V2 执行结构化通道剪枝

    只剪 expand pointwise BN（expand_ratio > 1 的块）。
    对每个可剪块：
      - expand conv out_ch 减少
      - dw conv groups 随之减少
      - project conv in_ch 减少
      - project out_ch 不变（保证残差连接维度一致）

    Args:
        model:       稀疏化训练后的 MobileNetV2_CIFAR 实例
        prune_ratio: 全局剪枝比例（0~1），基于 expand BN γ 计算
        min_channels:每层最少保留通道数

    Returns:
        pruned_model: 剪枝后的新模型（参数已迁移）
        channel_info: dict，记录每个可剪块剪枝前后 expand 通道数
        threshold:    本次使用的剪枝阈值
        all_weights:  所有可剪 BN γ 绝对值（用于可视化）
    """
    prunable_bns = model.get_prunable_bns()
    prunable_bn_ids = {id(bn) for bn in prunable_bns}

    threshold, all_weights = get_prune_threshold(model, prune_ratio, prunable_bn_ids)
    print(f'剪枝阈值：{threshold:.6f}，剪枝比例：{prune_ratio}')

    def make_mask(bn, thr, min_ch):
        mask = bn.weight.data.abs() > thr
        if mask.sum() < min_ch:
            topk_idx = bn.weight.data.abs().topk(min_ch).indices
            mask = torch.zeros_like(mask, dtype=torch.bool)
            mask[topk_idx] = True
        return mask

    # 为每个可剪 expand BN 生成 mask
    expand_masks = {}   # id(bn) → mask
    for bn in prunable_bns:
        expand_masks[id(bn)] = make_mask(bn, threshold, min_channels)

    # channel_info
    channel_info = {}
    for i, bn in enumerate(prunable_bns):
        mask = expand_masks[id(bn)]
        channel_info[f'inverted_residual_{i}.expand_bn'] = {
            'before': bn.num_features,
            'after': int(mask.sum())
        }

    # ---- 重建 features ----
    # features = [Conv-BN-ReLU, InvertedResidual×n, Conv-BN-ReLU]
    feature_children = list(model.features.children())
    new_feature_layers = []
    expand_bn_iter = iter(prunable_bns)
    next_prunable_bn = next(expand_bn_iter, None)

    for module in feature_children:
        if not isinstance(module, InvertedResidual):
            # 第一层 conv-bn-relu 和最后层 conv-bn-relu：直接复用（不剪）
            new_feature_layers.append(module)
            continue

        blk = module
        blk_expand_bn = blk.expand_bn  # None if expand_ratio==1

        if blk_expand_bn is None or id(blk_expand_bn) not in expand_masks:
            # expand_ratio==1 或该 BN 不在可剪集合（理论上不会出现）
            new_feature_layers.append(blk)
            continue

        mask_expand = expand_masks[id(blk_expand_bn)]
        new_blk = _rebuild_inverted_residual(blk, mask_expand)
        new_feature_layers.append(new_blk)

    # ---- 组装剪枝后模型 ----
    pruned = nn.Module()
    pruned.features   = nn.Sequential(*new_feature_layers)
    pruned.avgpool    = nn.AdaptiveAvgPool2d(1)

    # classifier：in_features = 最后一层 conv BN 的通道数（未剪，保持原样）
    orig_last_ch = model.classifier.in_features
    num_classes  = model.classifier.out_features
    pruned.classifier = nn.Linear(orig_last_ch, num_classes)
    pruned.classifier.weight.data.copy_(model.classifier.weight.data)
    pruned.classifier.bias.data.copy_(model.classifier.bias.data)

    def _forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    pruned.forward = types.MethodType(_forward, pruned)

    return pruned, channel_info, threshold, all_weights


def _rebuild_inverted_residual(blk, mask_expand):
    """
    根据 expand mask 重建一个 InvertedResidual 块，迁移权重

    修改内容：
      - expand conv: out_ch = pruned_expand_ch
      - dw conv: in_ch = out_ch = groups = pruned_expand_ch
      - project conv: in_ch = pruned_expand_ch，out_ch 不变
    """
    orig_layers = list(blk.conv.children())
    # 结构：[PW_expand, BN_expand, ReLU, DW, BN_dw, ReLU, PW_proj, BN_proj]
    # 索引:    0           1        2     3    4      5     6         7

    assert len(orig_layers) == 8, f"展开比>1时应有8层，实际{len(orig_layers)}"
    pw_expand, bn_expand, relu_e, dw, bn_dw, relu_d, pw_proj, bn_proj = orig_layers

    out_idx   = mask_expand.nonzero(as_tuple=False).squeeze(1)
    pruned_ch = int(mask_expand.sum())
    orig_in   = pw_expand.in_channels   # 原始输入通道（不变）
    orig_out  = pw_proj.out_channels    # 原始输出通道（不变）

    # 新的各层
    new_pw_expand = nn.Conv2d(orig_in, pruned_ch, 1, bias=False)
    new_pw_expand.weight.data = pw_expand.weight.data[out_idx]

    new_bn_expand = nn.BatchNorm2d(pruned_ch)
    new_bn_expand.weight.data.copy_(bn_expand.weight.data[out_idx])
    new_bn_expand.bias.data.copy_(bn_expand.bias.data[out_idx])
    new_bn_expand.running_mean.copy_(bn_expand.running_mean[out_idx])
    new_bn_expand.running_var.copy_(bn_expand.running_var[out_idx])

    new_dw = nn.Conv2d(pruned_ch, pruned_ch, 3,
                        stride=dw.stride[0], padding=1,
                        groups=pruned_ch, bias=False)
    new_dw.weight.data = dw.weight.data[out_idx]

    new_bn_dw = nn.BatchNorm2d(pruned_ch)
    new_bn_dw.weight.data.copy_(bn_dw.weight.data[out_idx])
    new_bn_dw.bias.data.copy_(bn_dw.bias.data[out_idx])
    new_bn_dw.running_mean.copy_(bn_dw.running_mean[out_idx])
    new_bn_dw.running_var.copy_(bn_dw.running_var[out_idx])

    new_pw_proj = nn.Conv2d(pruned_ch, orig_out, 1, bias=False)
    new_pw_proj.weight.data = pw_proj.weight.data[:, out_idx]

    # bn_proj 和 out_ch 不变
    new_bn_proj = nn.BatchNorm2d(orig_out)
    new_bn_proj.weight.data.copy_(bn_proj.weight.data)
    new_bn_proj.bias.data.copy_(bn_proj.bias.data)
    new_bn_proj.running_mean.copy_(bn_proj.running_mean)
    new_bn_proj.running_var.copy_(bn_proj.running_var)

    new_conv = nn.Sequential(
        new_pw_expand, new_bn_expand, relu_e,
        new_dw, new_bn_dw, relu_d,
        new_pw_proj, new_bn_proj,
    )

    new_blk = nn.Module()
    new_blk.use_res_connect = blk.use_res_connect
    new_blk.conv = new_conv

    def _fwd(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

    new_blk.forward = types.MethodType(_fwd, new_blk)
    return new_blk
