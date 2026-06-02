"""
统一训练/评估逻辑
提供 train_one_epoch、evaluate、build_optimizer、build_scheduler 函数
"""

import time
import json
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR


def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    sparse_lambda=0.0, prunable_bn_ids=None):
    """
    训练一个 epoch

    Args:
        model: 模型
        loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 计算设备
        epoch: 当前 epoch 编号（用于日志）
        sparse_lambda: BN 稀疏正则化系数，0 表示不加（baseline 用 0）
        prunable_bn_ids: 允许正则化的 BN 模块 id 集合（None = 所有 BN）
                         MobileNetV2 只正则化 expand BN，传入对应 id set

    Returns:
        avg_loss (float), accuracy (float, 0~100)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Network Slimming：对指定 BN 层的 γ 加 L1 正则
        if sparse_lambda > 0:
            bn_l1 = 0.0
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    if prunable_bn_ids is None or id(m) in prunable_bn_ids:
                        bn_l1 += m.weight.abs().sum()
            loss = loss + sparse_lambda * bn_l1

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += inputs.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """
    在验证/测试集上评估模型

    Returns:
        avg_loss (float), accuracy (float, 0~100)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += inputs.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def build_optimizer(model, cfg):
    """
    根据配置构建 SGD 优化器

    Args:
        cfg: 包含 optimizer 相关字段的配置字典
    """
    return torch.optim.SGD(
        model.parameters(),
        lr=cfg['lr'],
        momentum=cfg.get('momentum', 0.9),
        weight_decay=cfg.get('weight_decay', 1e-4),
        nesterov=cfg.get('nesterov', False)
    )


def build_scheduler(optimizer, cfg):
    """
    构建 MultiStepLR 学习率调度器

    Args:
        cfg: 包含 lr_milestones、lr_gamma 字段
    """
    return MultiStepLR(
        optimizer,
        milestones=cfg.get('lr_milestones', [80, 120]),
        gamma=cfg.get('lr_gamma', 0.1)
    )


def log_epoch(epoch, total_epochs, loss, train_acc, test_acc, lr, log_interval=10):
    """每 log_interval 个 epoch 打印一次日志"""
    if epoch % log_interval == 0 or epoch == total_epochs:
        print(f'Epoch {epoch:3d}/{total_epochs} | '
              f'Loss: {loss:.4f} | '
              f'Train: {train_acc:.2f}% | '
              f'Test: {test_acc:.2f}% | '
              f'LR: {lr:.6f}')


def save_log(log_path, records):
    """将训练日志列表写入 JSON 文件"""
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
