"""
CIFAR 专用 ResNet 实现（输入 32×32，初始通道数 16）
支持 ResNet-56 和 ResNet-110

参考：He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
CIFAR 版与 ImageNet 版的区别：
  - 第一层是 3×3 conv（不是 7×7）
  - 没有最大池化
  - 3 个 stage，每 stage 通道数为 16/32/64
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """CIFAR ResNet 基础块（两层 3×3 conv + BN + ReLU + shortcut）"""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut：当输入输出维度不一致时用 1×1 conv 对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet_CIFAR(nn.Module):
    """
    CIFAR 专用 ResNet

    层数计算：1 + 3*(2n) + 1 = 6n+2
      - ResNet-56：n=9，每 stage 9 个 BasicBlock
      - ResNet-110：n=18，每 stage 18 个 BasicBlock
    """

    def __init__(self, block, num_blocks, num_classes=10):
        """
        Args:
            block: 基础块类（BasicBlock）
            num_blocks: 每个 stage 的块数，列表长度为 3
            num_classes: 分类数，CIFAR-10 为 10，CIFAR-100 为 100
        """
        super().__init__()
        self.in_channels = 16

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 3 个 stage，通道数依次为 16 → 32 → 64
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)

        # 全局平均池化 + 全连接分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64 * block.expansion, num_classes)

        # 权重初始化
        self._initialize_weights()

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """构建一个 stage"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """kaiming 初始化卷积层，BN 初始化为 weight=1, bias=0"""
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
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


def resnet32(num_classes=10):
    """ResNet-32：每 stage 5 个 BasicBlock，共 6×5+2=32 层"""
    return ResNet_CIFAR(BasicBlock, [5, 5, 5], num_classes=num_classes)


def resnet56(num_classes=10):
    """ResNet-56：每 stage 9 个 BasicBlock，共 6×9+2=56 层"""
    return ResNet_CIFAR(BasicBlock, [9, 9, 9], num_classes=num_classes)


def resnet110(num_classes=10):
    """ResNet-110：每 stage 18 个 BasicBlock，共 6×18+2=110 层"""
    return ResNet_CIFAR(BasicBlock, [18, 18, 18], num_classes=num_classes)


if __name__ == '__main__':
    # 快速验证模型结构
    model = resnet56()
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    print(f'ResNet-56 输出形状：{y.shape}')  # 期望 [2, 10]

    model110 = resnet110()
    y110 = model110(x)
    print(f'ResNet-110 输出形状：{y110.shape}')  # 期望 [2, 10]
