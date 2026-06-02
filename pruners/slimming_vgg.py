"""
VGG CIFAR 的 Network Slimming 剪枝实现
VGG 无残差连接，剪枝比 ResNet 简单：
  - 每个 Conv-BN-ReLU 组独立生成 mask
  - 每层 conv 的 in_channels = 上一 BN 保留的通道数
  - classifier 的 in_features = 最后一 BN 保留的通道数
"""

import torch
import torch.nn as nn
import types

from pruners.slimming import get_prune_threshold


def prune_vgg_cifar(model, prune_ratio, min_channels=2):
    """
    对 CIFAR VGG（带 BN）执行结构化通道剪枝

    Args:
        model:       稀疏化训练后的 VGG_CIFAR 实例
        prune_ratio: 全局剪枝比例（0~1）
        min_channels:每层最少保留通道数

    Returns:
        pruned_model: 剪枝后的新模型（参数已迁移）
        channel_info: dict，记录每层剪枝前后通道数
        threshold:    本次使用的剪枝阈值
        all_weights:  所有 BN γ 绝对值（用于可视化）
    """
    threshold, all_weights = get_prune_threshold(model, prune_ratio)
    print(f'剪枝阈值：{threshold:.6f}，剪枝比例：{prune_ratio}')

    def make_mask(bn, thr, min_ch):
        mask = bn.weight.data.abs() > thr
        if mask.sum() < min_ch:
            topk_idx = bn.weight.data.abs().topk(min_ch).indices
            mask = torch.zeros_like(mask, dtype=torch.bool)
            mask[topk_idx] = True
        return mask

    # 收集 features 中所有 BN 层及其 mask
    feature_layers = list(model.features.children())
    bn_positions = [i for i, m in enumerate(feature_layers) if isinstance(m, nn.BatchNorm2d)]
    masks = [make_mask(feature_layers[i], threshold, min_channels) for i in bn_positions]

    # channel_info
    channel_info = {}
    for seq_no, (bn_pos, mask) in enumerate(zip(bn_positions, masks)):
        orig_bn = feature_layers[bn_pos]
        channel_info[f'features.bn{seq_no}'] = {
            'before': orig_bn.num_features,
            'after': int(mask.sum())
        }

    # ---------- 重建 features ----------
    new_feature_layers = []
    mask_iter = iter(masks)
    prev_mask = None   # None 表示初始 RGB 3 通道

    i = 0
    while i < len(feature_layers):
        layer = feature_layers[i]

        if isinstance(layer, nn.Conv2d):
            # 下一层必是 BN
            bn = feature_layers[i + 1]
            mask_out = next(mask_iter)

            in_ch  = 3 if prev_mask is None else int(prev_mask.sum())
            out_ch = int(mask_out.sum())

            new_conv = nn.Conv2d(in_ch, out_ch,
                                 kernel_size=layer.kernel_size,
                                 padding=layer.padding, bias=False)

            in_idx  = (torch.arange(3) if prev_mask is None
                       else prev_mask.nonzero(as_tuple=False).squeeze(1))
            out_idx = mask_out.nonzero(as_tuple=False).squeeze(1)
            new_conv.weight.data = layer.weight.data[out_idx][:, in_idx]

            new_bn = nn.BatchNorm2d(out_ch)
            new_bn.weight.data.copy_(bn.weight.data[out_idx])
            new_bn.bias.data.copy_(bn.bias.data[out_idx])
            new_bn.running_mean.copy_(bn.running_mean[out_idx])
            new_bn.running_var.copy_(bn.running_var[out_idx])

            new_feature_layers.extend([new_conv, new_bn])
            prev_mask = mask_out
            i += 2   # conv + bn 一起处理
        else:
            # ReLU / MaxPool2d：无参数，直接复用
            new_feature_layers.append(layer)
            i += 1

    # ---------- 重建分类头 ----------
    last_out_ch = int(masks[-1].sum())
    num_classes  = model.classifier.out_features
    out_idx_fc   = masks[-1].nonzero(as_tuple=False).squeeze(1)

    new_classifier = nn.Linear(last_out_ch, num_classes)
    new_classifier.weight.data = model.classifier.weight.data[:, out_idx_fc]
    new_classifier.bias.data   = model.classifier.bias.data.clone()

    # ---------- 组装剪枝后模型 ----------
    pruned = nn.Module()
    pruned.features   = nn.Sequential(*new_feature_layers)
    pruned.avgpool    = nn.AdaptiveAvgPool2d(1)
    pruned.classifier = new_classifier

    def _forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    pruned.forward = types.MethodType(_forward, pruned)

    return pruned, channel_info, threshold, all_weights
