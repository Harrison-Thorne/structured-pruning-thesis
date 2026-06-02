"""
Network Slimming 训练入口
流程：加载 baseline → 稀疏化训练 → 剪枝 → 微调 → 保存结果

用法：
  python train_slimming.py --config configs/slimming.yaml
  python train_slimming.py --config configs/slimming.yaml --sparse_epochs 5 --finetune_epochs 3  # 冒烟测试
  python train_slimming.py --config configs/slimming.yaml --finetune_only   # 跳过稀疏化，直接从 sparse_best.pth 剪枝+微调
"""

import os
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.resnet_cifar import resnet32, resnet56, resnet110
from models.vgg_cifar import vgg16_bn_cifar, vgg19_bn_cifar
from models.mobilenetv2_cifar import mobilenetv2_cifar
from pruners.slimming import prune_resnet_cifar, get_bn_weights
from pruners.slimming_vgg import prune_vgg_cifar
from pruners.slimming_mobilenetv2 import prune_mobilenetv2_cifar
from utils.trainer import train_one_epoch, evaluate, log_epoch, save_log
from utils.metrics import compute_flops_params, format_flops_params, compute_reduction


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cifar10_loaders(data_dir, batch_size, num_workers):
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
    train_dataset = datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_transform)
    test_dataset  = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_transform)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def get_cifar100_loaders(data_dir, batch_size, num_workers):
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
    train_dataset = datasets.CIFAR100(data_dir, train=True,  download=True, transform=train_transform)
    test_dataset  = datasets.CIFAR100(data_dir, train=False, download=True, transform=test_transform)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def get_data_loaders(cfg):
    dataset = cfg.get('dataset', 'cifar10').lower()
    if dataset == 'cifar100':
        return get_cifar100_loaders(cfg['data_dir'], cfg['batch_size'], cfg['num_workers'])
    return get_cifar10_loaders(cfg['data_dir'], cfg['batch_size'], cfg['num_workers'])


def build_model(cfg):
    model_map = {
        'resnet32':      resnet32,
        'resnet56':      resnet56,
        'resnet110':     resnet110,
        'vgg16_bn':      vgg16_bn_cifar,
        'vgg19_bn':      vgg19_bn_cifar,
        'mobilenetv2':   mobilenetv2_cifar,
    }
    name = cfg['model'].lower()
    if name not in model_map:
        raise ValueError(f'未知模型：{name}，可选：{list(model_map.keys())}')
    return model_map[name](num_classes=cfg['num_classes'])


def get_prunable_bn_ids(model, cfg):
    """
    返回可参与稀疏化的 BN 模块 id 集合。
    MobileNetV2 只对 expand BN 做 L1 正则；其他模型用全部 BN（None）。
    """
    if cfg['model'].lower() == 'mobilenetv2':
        return {id(bn) for bn in model.get_prunable_bns()}
    return None


def prune_model(model, cfg):
    """根据模型类型分发到对应的剪枝函数"""
    model_name = cfg['model'].lower()
    if 'vgg' in model_name:
        return prune_vgg_cifar(model, cfg['prune_ratio'], cfg['min_channels'])
    elif model_name == 'mobilenetv2':
        return prune_mobilenetv2_cifar(model, cfg['prune_ratio'], cfg['min_channels'])
    else:
        return prune_resnet_cifar(model, cfg['prune_ratio'], cfg['min_channels'])


def main():
    parser = argparse.ArgumentParser(description='Network Slimming')
    parser.add_argument('--config', default='configs/slimming.yaml')
    parser.add_argument('--finetune_only', action='store_true',
                        help='跳过稀疏化训练，直接从已有 sparse_best.pth 开始剪枝+微调')
    parser.add_argument('--sparse_dir', type=str, default=None,
                        help='稀疏化权重目录（含 sparse_best.pth），默认与 save_dir 相同')
    parser.add_argument('--sparse_epochs',   type=int,   default=None, help='覆盖稀疏化 epoch 数')
    parser.add_argument('--finetune_epochs', type=int,   default=None, help='覆盖微调 epoch 数')
    parser.add_argument('--prune_ratio',     type=float, default=None, help='覆盖全局剪枝比例，如 0.3 / 0.5 / 0.7')
    parser.add_argument('--save_dir',        type=str,   default=None, help='覆盖结果保存目录')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if args.sparse_epochs is not None:
        print(f'[覆盖] sparse_epochs: {cfg["sparse_epochs"]} → {args.sparse_epochs}')
        cfg['sparse_epochs'] = args.sparse_epochs
    if args.finetune_epochs is not None:
        print(f'[覆盖] finetune_epochs: {cfg["finetune_epochs"]} → {args.finetune_epochs}')
        cfg['finetune_epochs'] = args.finetune_epochs
    if args.prune_ratio is not None:
        print(f'[覆盖] prune_ratio: {cfg["prune_ratio"]} → {args.prune_ratio}')
        cfg['prune_ratio'] = args.prune_ratio
    if args.save_dir is not None:
        print(f'[覆盖] save_dir: {cfg["save_dir"]} → {args.save_dir}')
        cfg['save_dir'] = args.save_dir

    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备：{device}')

    os.makedirs(cfg['save_dir'], exist_ok=True)
    train_loader, test_loader = get_data_loaders(cfg)
    criterion = nn.CrossEntropyLoss()

    # 读取 baseline 精度（无论是否跳过稀疏化阶段都需要）
    ckpt_base = torch.load(cfg['baseline_checkpoint'], map_location=device, weights_only=False)
    baseline_acc = ckpt_base.get('best_acc', 0)

    # ================================================================
    # 阶段一：稀疏化训练（--finetune_only 时跳过）
    # ================================================================
    model = build_model(cfg).to(device)

    if args.finetune_only:
        # sparse_best.pth 优先从 --sparse_dir 读取（多压缩率实验共享同一份稀疏化权重）
        sparse_source = args.sparse_dir if args.sparse_dir else cfg['save_dir']
        sparse_best_path = os.path.join(sparse_source, 'sparse_best.pth')
        print(f'\n[--finetune_only] 跳过稀疏化训练，加载：{sparse_best_path}')
        model.load_state_dict(torch.load(sparse_best_path, map_location=device, weights_only=True))
        best_sparse_acc = baseline_acc  # 占位，汇总时显示上次的值
    else:
        print('\n' + '='*60)
        print('阶段一：稀疏化训练')
        print('='*60)

        # 加载 baseline checkpoint
        # strict=False：兼容旧 checkpoint 中 thop 注入的 total_ops/total_params key
        model.load_state_dict(ckpt_base['model_state_dict'], strict=False)
        print(f'已加载 baseline checkpoint，baseline 最优精度：{baseline_acc:.2f}%')

        # 保存稀疏化前的 BN γ 分布（用于可视化对比）
        prunable_ids = get_prunable_bn_ids(model, cfg)
        bn_weights_before, _ = get_bn_weights(model, prunable_ids)
        torch.save(bn_weights_before, os.path.join(cfg['save_dir'], 'bn_weights_before.pt'))

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg['sparse_lr'],
            momentum=cfg['sparse_momentum'],
            weight_decay=cfg['sparse_weight_decay']
        )
        scheduler = MultiStepLR(optimizer, milestones=cfg['sparse_lr_milestones'],
                                gamma=cfg['sparse_lr_gamma'])

        sparse_records = []
        best_sparse_acc = 0.0

        for epoch in range(1, cfg['sparse_epochs'] + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device, epoch,
                sparse_lambda=cfg['sparse_lambda'],
                prunable_bn_ids=prunable_ids,
            )
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)
            scheduler.step()

            lr = optimizer.param_groups[0]['lr']
            log_epoch(epoch, cfg['sparse_epochs'], train_loss, train_acc, test_acc,
                      lr, cfg['log_interval'])

            sparse_records.append({
                'epoch': epoch, 'train_loss': round(train_loss, 6),
                'train_acc': round(train_acc, 4), 'test_acc': round(test_acc, 4), 'lr': lr
            })

            if test_acc > best_sparse_acc:
                best_sparse_acc = test_acc
                torch.save(model.state_dict(),
                           os.path.join(cfg['save_dir'], 'sparse_best.pth'))

        save_log(os.path.join(cfg['save_dir'], 'sparse_log.json'), sparse_records)
        print(f'\n稀疏化训练完成！最优精度：{best_sparse_acc:.2f}%')

        # 保存稀疏化后的 BN γ 分布
        bn_weights_after, _ = get_bn_weights(model, prunable_ids)
        torch.save(bn_weights_after, os.path.join(cfg['save_dir'], 'bn_weights_after.pt'))

        # 重新加载最优稀疏化权重用于剪枝
        model.load_state_dict(torch.load(os.path.join(cfg['save_dir'], 'sparse_best.pth'),
                                         map_location=device, weights_only=True))

    # ================================================================
    # 阶段二：剪枝
    # ================================================================
    print('\n' + '='*60)
    print('阶段二：剪枝')
    print('='*60)

    # 计算剪枝前的 FLOPs/参数量
    flops_before, params_before = compute_flops_params(model, device=str(device))
    flops_str, params_str = format_flops_params(flops_before, params_before)
    print(f'剪枝前 → FLOPs: {flops_str}  Params: {params_str}')

    # 执行剪枝（根据模型类型自动选择剪枝函数）
    pruned_model, channel_info, threshold, _ = prune_model(model, cfg)
    pruned_model = pruned_model.to(device)

    # 计算剪枝后的 FLOPs/参数量
    flops_after, params_after = compute_flops_params(pruned_model, device=str(device))
    flops_str2, params_str2 = format_flops_params(flops_after, params_after)
    flops_red = compute_reduction(flops_before, flops_after)
    params_red = compute_reduction(params_before, params_after)
    print(f'剪枝后 → FLOPs: {flops_str2} (↓{flops_red:.1f}%)  '
          f'Params: {params_str2} (↓{params_red:.1f}%)')

    # 验证剪枝后精度（迁移权重后，微调前）
    _, pruned_acc_before_ft = evaluate(pruned_model, test_loader, criterion, device)
    print(f'剪枝后精度（微调前）：{pruned_acc_before_ft:.2f}%')

    # 保存剪枝统计信息
    prune_stats = {
        'model': cfg['model'],
        'dataset': cfg.get('dataset', 'cifar10'),
        'prune_ratio': cfg['prune_ratio'],
        'threshold': float(threshold),
        'flops_before': flops_before,
        'flops_after': flops_after,
        'flops_reduction_pct': round(flops_red, 2),
        'params_before': params_before,
        'params_after': params_after,
        'params_reduction_pct': round(params_red, 2),
        'acc_before_finetune': round(pruned_acc_before_ft, 4),
        'channel_info': channel_info
    }
    with open(os.path.join(cfg['save_dir'], 'prune_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(prune_stats, f, indent=2, ensure_ascii=False)

    # ================================================================
    # 阶段三：微调
    # ================================================================
    print('\n' + '='*60)
    print('阶段三：微调')
    print('='*60)

    ft_optimizer = torch.optim.SGD(
        pruned_model.parameters(),
        lr=cfg['finetune_lr'],
        momentum=cfg['finetune_momentum'],
        weight_decay=cfg['finetune_weight_decay']
    )
    ft_scheduler = MultiStepLR(
        ft_optimizer,
        milestones=cfg.get('finetune_lr_milestones', [60, 80]),
        gamma=cfg.get('finetune_lr_gamma', 0.1)
    )

    ft_records = []
    best_ft_acc = pruned_acc_before_ft

    for epoch in range(1, cfg['finetune_epochs'] + 1):
        train_loss, train_acc = train_one_epoch(
            pruned_model, train_loader, ft_optimizer, criterion, device, epoch
        )
        test_loss, test_acc = evaluate(pruned_model, test_loader, criterion, device)

        ft_scheduler.step()
        lr = ft_optimizer.param_groups[0]['lr']
        log_epoch(epoch, cfg['finetune_epochs'], train_loss, train_acc, test_acc,
                  lr, cfg['log_interval'])

        ft_records.append({
            'epoch': epoch, 'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4), 'test_acc': round(test_acc, 4), 'lr': lr
        })

        if test_acc > best_ft_acc:
            best_ft_acc = test_acc
            torch.save(pruned_model.state_dict(),
                       os.path.join(cfg['save_dir'], 'pruned_best.pth'))

    save_log(os.path.join(cfg['save_dir'], 'finetune_log.json'), ft_records)

    # 更新最终统计
    prune_stats['acc_after_finetune'] = round(best_ft_acc, 4)
    prune_stats['acc_drop'] = round(baseline_acc - best_ft_acc, 4)
    with open(os.path.join(cfg['save_dir'], 'prune_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(prune_stats, f, indent=2, ensure_ascii=False)

    # ================================================================
    # 汇总输出
    # ================================================================
    print('\n' + '='*60)
    print('实验结果汇总')
    print('='*60)
    print(f'Baseline 精度：      {baseline_acc:.2f}%')
    print(f'稀疏化后精度：        {best_sparse_acc:.2f}%')
    print(f'剪枝后精度（微调前）：{pruned_acc_before_ft:.2f}%')
    print(f'微调后精度：          {best_ft_acc:.2f}%')
    print(f'精度损失：            {baseline_acc - best_ft_acc:.2f}%')
    print(f'FLOPs 削减：          {flops_red:.1f}%')
    print(f'参数量削减：          {params_red:.1f}%')
    print(f'\n结果保存至：{cfg["save_dir"]}')


if __name__ == '__main__':
    main()
