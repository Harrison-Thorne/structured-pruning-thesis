"""
CIFAR 专用 VGG 实现（输入 32×32）
支持 VGG-16-BN（CIFAR-10）和 VGG-19-BN（CIFAR-100）

与原版 ImageNet VGG 的区别：
  - 只用 3 次 maxpool（32→16→8→4），原版 5 次会把特征图压到 1×1
  - 分类头改为单层 FC（不用原版三层 FC + Dropout）
  - 必须带 BN，否则 Network Slimming 无法工作
  - 最后用 AdaptiveAvgPool2d(1) 把 4×4 压到 1×1
"""

import torch
import torch.nn as nn


# 通道配置，'M' 表示 maxpool
# VGG-16：3 个 maxpool，保留 13 个卷积层
cfgs = {
    'vgg16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 512, 512, 512],
    'vgg19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 512, 512, 512, 512],
}


class VGG_CIFAR(nn.Module):
    """
    CIFAR 专用 VGG（带 BN）

    特征提取部分：按 cfg 堆叠 Conv-BN-ReLU，遇 'M' 插入 MaxPool2d
    分类头：AdaptiveAvgPool2d(1) + 单层 Linear
    """

    def __init__(self, cfg_name, num_classes=10):
        super().__init__()
        self.features = self._make_layers(cfgs[cfg_name])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)
        self._initialize_weights()

    def _make_layers(self, cfg):
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [
                    nn.Conv2d(in_channels, v, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(v),
                    nn.ReLU(inplace=True),
                ]
                in_channels = v
        return nn.Sequential(*layers)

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


def vgg16_bn_cifar(num_classes=10):
    """VGG-16-BN CIFAR 版，适用于 CIFAR-10（num_classes=10）"""
    return VGG_CIFAR('vgg16', num_classes=num_classes)


def vgg19_bn_cifar(num_classes=100):
    """VGG-19-BN CIFAR 版，适用于 CIFAR-100（num_classes=100）"""
    return VGG_CIFAR('vgg19', num_classes=num_classes)


if __name__ == '__main__':
    x = torch.randn(2, 3, 32, 32)

    model16 = vgg16_bn_cifar(num_classes=10)
    y16 = model16(x)
    print(f'VGG-16-BN 输出形状：{y16.shape}')  # 期望 [2, 10]

    model19 = vgg19_bn_cifar(num_classes=100)
    y19 = model19(x)
    print(f'VGG-19-BN 输出形状：{y19.shape}')  # 期望 [2, 100]
