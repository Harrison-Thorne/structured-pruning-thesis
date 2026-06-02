"""
Baseline 训练入口
用法：python train_baseline.py --config configs/baseline.yaml [--epochs N]
  --epochs N 可临时覆盖配置文件中的 epochs（用于冒烟测试，如 --epochs 5）
"""

import os
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.resnet_cifar import resnet32, resnet56, resnet110
from models.vgg_cifar import vgg16_bn_cifar, vgg19_bn_cifar
from models.mobilenetv2_cifar import mobilenetv2_cifar
from utils.trainer import (train_one_epoch, evaluate,
                            build_optimizer, build_scheduler,
                            log_epoch, save_log)
from utils.metrics import print_model_stats


def set_seed(seed):
    """固定随机种子，保证可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cifar10_loaders(data_dir, batch_size, num_workers):
    """构建 CIFAR-10 训练/测试 DataLoader"""
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_dataset = datasets.CIFAR10(data_dir, train=True,
                                     download=True, transform=train_transform)
    test_dataset  = datasets.CIFAR10(data_dir, train=False,
                                     download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, test_loader


def get_cifar100_loaders(data_dir, batch_size, num_workers):
    """构建 CIFAR-100 训练/测试 DataLoader"""
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_dataset = datasets.CIFAR100(data_dir, train=True,
                                      download=True, transform=train_transform)
    test_dataset  = datasets.CIFAR100(data_dir, train=False,
                                      download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, test_loader


def get_data_loaders(cfg):
    dataset = cfg.get('dataset', 'cifar10').lower()
    if dataset == 'cifar100':
        return get_cifar100_loaders(cfg['data_dir'], cfg['batch_size'], cfg['num_workers'])
    return get_cifar10_loaders(cfg['data_dir'], cfg['batch_size'], cfg['num_workers'])


def build_model(cfg):
    """根据配置名称实例化模型"""
    model_map = {
        'resnet32':    resnet32,
        'resnet56':    resnet56,
        'resnet110':   resnet110,
        'vgg16_bn':    vgg16_bn_cifar,
        'vgg19_bn':    vgg19_bn_cifar,
        'mobilenetv2': mobilenetv2_cifar,
    }
    name = cfg['model'].lower()
    if name not in model_map:
        raise ValueError(f'未知模型：{name}，可选：{list(model_map.keys())}')
    return model_map[name](num_classes=cfg['num_classes'])


def main():
    parser = argparse.ArgumentParser(description='Baseline 训练')
    parser.add_argument('--config', default='configs/baseline.yaml',
                        help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=None,
                        help='临时覆盖 epoch 数（冒烟测试用）')
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 临时覆盖 epochs（冒烟测试）
    if args.epochs is not None:
        print(f'[覆盖] epochs: {cfg["epochs"]} → {args.epochs}')
        cfg['epochs'] = args.epochs

    # 固定随机种子
    set_seed(cfg['seed'])

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备：{device}')

    # 创建保存目录
    save_dir = cfg['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    # 数据
    train_loader, test_loader = get_data_loaders(cfg)

    # 模型
    model = build_model(cfg).to(device)
    print_model_stats(model, label=cfg['model'], device=str(device))

    # 损失函数、优化器、调度器
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    # 训练循环
    best_acc = 0.0
    records = []

    dataset_name = cfg.get('dataset', 'cifar10').upper()
    print(f'\n开始训练 {cfg["model"]} on {dataset_name}，共 {cfg["epochs"]} epoch\n')

    for epoch in range(1, cfg['epochs'] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        log_epoch(epoch, cfg['epochs'], train_loss, train_acc, test_acc,
                  current_lr, cfg['log_interval'])

        # 记录日志
        records.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4),
            'test_acc': round(test_acc, 4),
            'lr': current_lr
        })

        # 保存最优模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'cfg': cfg,
            }, os.path.join(save_dir, 'checkpoint_best.pth'))

    # 保存最终模型
    torch.save({
        'epoch': cfg['epochs'],
        'model_state_dict': model.state_dict(),
        'best_acc': best_acc,
        'cfg': cfg,
    }, os.path.join(save_dir, 'checkpoint_last.pth'))

    # 保存日志
    save_log(os.path.join(save_dir, 'log.json'), records)

    print(f'\n训练完成！最优 Test Acc: {best_acc:.2f}%')
    print(f'结果保存至：{save_dir}')


if __name__ == '__main__':
    main()
