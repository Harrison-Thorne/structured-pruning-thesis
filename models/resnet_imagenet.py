"""
ResNet-34 / ResNet-50 for Tiny-ImageNet-200 (64x64, 200 classes)
直接使用 torchvision 标准实现，修改 num_classes=200。
首层 7x7 conv + maxpool 保留（64x64 输入仍适用）。
"""

from torchvision.models import resnet34, resnet50, ResNet34_Weights, ResNet50_Weights
import torch.nn as nn


def resnet34_tinyimagenet(num_classes=200, pretrained=False):
    if pretrained:
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    else:
        model = resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def resnet50_tinyimagenet(num_classes=200, pretrained=False):
    if pretrained:
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
