"""
CIFAR 专用 MobileNet-V2 实现（输入 32×32）
参考：Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018

与原版 ImageNet MobileNet-V2 的区别：
  - 第一层 conv stride 改为 1（原版 stride=2，32×32 输入不能再缩小）
  - 去掉开头第一个 stride=2 的 InvertedResidual block（原版针对 224×224 设计）
  - 整体保留 inverted residual 结构，适配小分辨率

Slimming 注意：
  - depthwise conv（groups=in_ch）后的 BN 不参与稀疏化，只剪 pointwise BN
  - get_bn_weights 在 slimming.py 中已做 groups>1 过滤（若未过滤需在 train_slimming.py 处理）
"""

import torch
import torch.nn as nn


def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class InvertedResidual(nn.Module):
    """
    MobileNet-V2 倒残差块

    结构：
      - 若 expand_ratio > 1：pointwise expand → BN → ReLU6
      - depthwise 3×3 conv → BN → ReLU6
      - pointwise project → BN（无激活，线性瓶颈）
      - 若 stride==1 且 in_ch==out_ch：加残差连接

    可剪通道：只有 expand pointwise BN（当 expand_ratio > 1 时）
    不可剪：depthwise BN（groups > 1），project BN（维度受残差连接约束）
    """

    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = (stride == 1 and in_channels == out_channels)

        layers = []
        if expand_ratio != 1:
            # pointwise expand
            layers += [
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            # depthwise conv（groups=hidden_dim，不参与通道剪枝）
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=stride,
                      padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pointwise project
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.conv = nn.Sequential(*layers)

    @property
    def expand_bn(self):
        """返回 expand BN 模块（仅 expand_ratio > 1 时存在，否则返回 None）"""
        if self.expand_ratio == 1:
            return None
        layers = list(self.conv.children())
        # 结构：[Conv2d(expand), BN, ReLU, Conv2d(dw), BN, ReLU, Conv2d(proj), BN]
        assert isinstance(layers[1], nn.BatchNorm2d)
        return layers[1]

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2_CIFAR(nn.Module):
    """
    CIFAR 专用 MobileNet-V2

    通道配置参考原版，但去掉开头两个 stride=2 的下采样（输入已是 32×32）：
      t=expand_ratio, c=out_channels, n=重复次数, s=stride
    """

    # [expand_ratio, out_channels, num_blocks, stride]
    # stride=1 保持空间分辨率，stride=2 下采样
    # CIFAR 版只允许两次下采样（32→16→8），去掉原版第一段 stride=2
    _cfg = [
        [1,  16, 1, 1],   # 32×32 → 32×32
        [6,  24, 2, 1],   # 32×32 → 32×32  (原版 stride=2 改为 1)
        [6,  32, 3, 2],   # 32×32 → 16×16
        [6,  64, 4, 2],   # 16×16 → 8×8
        [6,  96, 3, 1],   # 8×8   → 8×8
        [6, 160, 3, 1],   # 8×8   → 8×8    (原版 stride=2 改为 1)
        [6, 320, 1, 1],   # 8×8   → 8×8
    ]

    def __init__(self, num_classes=10, width_mult=1.0):
        super().__init__()
        input_channel = _make_divisible(32 * width_mult)
        last_channel  = _make_divisible(1280 * max(1.0, width_mult))

        # 第一层：stride=1（CIFAR 适配）
        features = [
            nn.Conv2d(3, input_channel, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
        ]

        for t, c, n, s in self._cfg:
            out_channel = _make_divisible(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, out_channel,
                                                  stride=stride, expand_ratio=t))
                input_channel = out_channel

        # 最后的 pointwise conv
        features += [
            nn.Conv2d(input_channel, last_channel, 1, bias=False),
            nn.BatchNorm2d(last_channel),
            nn.ReLU6(inplace=True),
        ]

        self.features = nn.Sequential(*features)
        self.avgpool  = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(last_channel, num_classes)

        self._initialize_weights()

    def get_prunable_bns(self):
        """
        返回可参与稀疏化和剪枝的 BN 模块列表。
        仅包含 InvertedResidual 中的 expand pointwise BN（expand_ratio > 1 的块）。
        跳过：depthwise BN、project BN、第一层/最后层 BN。
        """
        prunable = []
        for m in self.modules():
            if isinstance(m, InvertedResidual):
                bn = m.expand_bn
                if bn is not None:
                    prunable.append(bn)
        return prunable

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def mobilenetv2_cifar(num_classes=10):
    """MobileNet-V2 CIFAR 版，适用于 CIFAR-10（num_classes=10）"""
    return MobileNetV2_CIFAR(num_classes=num_classes)


if __name__ == '__main__':
    model = mobilenetv2_cifar(num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    print(f'MobileNetV2 CIFAR 输出形状：{y.shape}')  # 期望 [2, 10]

    # 统计 depthwise BN（不可剪）与 pointwise BN（可剪）数量
    dw_bn, pw_bn = 0, 0
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            # 找对应的 conv：通过 Sequential 索引向前查找
            pass
    # 简单统计：有 groups>1 的 conv 后面的 BN 不可剪
    prev_is_dw = False
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            prev_is_dw = (m.groups > 1)
        elif isinstance(m, nn.BatchNorm2d):
            if prev_is_dw:
                dw_bn += 1
            else:
                pw_bn += 1
            prev_is_dw = False
    print(f'depthwise BN（不可剪）: {dw_bn}，pointwise BN（可剪）: {pw_bn}')
