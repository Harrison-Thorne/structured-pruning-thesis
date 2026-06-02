"""
三种 torch-pruning 算法训练入口（magnitude / taylor / isomorphic）
流程：加载 baseline → 剪枝 → 微调 → 保存结果

用法：
  python train_tp.py --config configs/tp_cifar10_resnet56.yaml --method magnitude --prune_ratio 0.5
  python train_tp.py --config configs/tp_cifar10_resnet56.yaml --method taylor   --prune_ratio 0.5
  python train_tp.py --config configs/tp_cifar10_resnet56.yaml --method isomorphic --prune_ratio 0.5
  # 冒烟测试
  python train_tp.py --config configs/tp_cifar10_resnet56.yaml --method magnitude --prune_ratio 0.5 --finetune_epochs 5
"""

import os
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import yaml

from models.resnet_cifar import resnet32, resnet56, resnet110
from models.vgg_cifar import vgg16_bn_cifar, vgg19_bn_cifar
from models.mobilenetv2_cifar import mobilenetv2_cifar
from pruners.torch_pruning_runner import prune
from utils.trainer import evaluate, train_one_epoch, log_epoch, save_log, build_scheduler
from utils.metrics import compute_flops_params, format_flops_params, compute_reduction
from train_baseline import get_cifar10_loaders, get_cifar100_loaders, get_data_loaders


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


MODEL_MAP = {
    'resnet32':    resnet32,
    'resnet56':    resnet56,
    'resnet110':   resnet110,
    'vgg16_bn':    vgg16_bn_cifar,
    'vgg19_bn':    vgg19_bn_cifar,
    'mobilenetv2': mobilenetv2_cifar,
}


def build_model(cfg):
    name = cfg['model'].lower()
    if name not in MODEL_MAP:
        raise ValueError(f'未知模型：{name}')
    return MODEL_MAP[name](num_classes=cfg['num_classes'])


def build_finetune_optimizer(model, cfg):
    return torch.optim.SGD(
        model.parameters(),
        lr=cfg['finetune_lr'],
        momentum=cfg['finetune_momentum'],
        weight_decay=cfg['finetune_weight_decay'],
        nesterov=True,
    )


def main():
    parser = argparse.ArgumentParser(description='torch-pruning 三算法剪枝')
    parser.add_argument('--config',          required=True,  help='配置文件路径')
    parser.add_argument('--method',          required=True,
                        choices=['magnitude', 'taylor', 'isomorphic', 'slimming', 'dmc'],
                        help='剪枝算法')
    parser.add_argument('--prune_ratio',       type=float, default=None, help='覆盖剪枝比例')
    parser.add_argument('--save_dir',          type=str,   default=None, help='覆盖结果保存目录')
    parser.add_argument('--finetune_epochs',   type=int,   default=None, help='覆盖微调 epoch 数')
    parser.add_argument('--taylor_batches',    type=int,   default=10,   help='Taylor 梯度积累 batch 数')
    parser.add_argument('--dmc_warmup_epochs', type=int,   default=10,   help='DMC 稀疏预训练 epoch 数')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # CLI 覆盖
    if args.prune_ratio is not None:
        cfg['prune_ratio'] = args.prune_ratio
    if args.finetune_epochs is not None:
        cfg['finetune_epochs'] = args.finetune_epochs

    method = args.method
    # save_dir 优先级：CLI > config 中 save_dir_prefix + method + ratio
    if args.save_dir is not None:
        save_dir = args.save_dir
    else:
        ratio_tag = f"p{int(cfg['prune_ratio'] * 100)}"
        save_dir = os.path.join(cfg['base_save_dir'], f'{method}_{ratio_tag}')

    # 断点跳过：已有完整结果则直接返回
    if os.path.exists(os.path.join(save_dir, 'prune_stats.json')):
        print(f'[跳过] 已完成：{save_dir}')
        return

    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备：{device}  方法：{method}  剪枝率：{cfg["prune_ratio"]}')

    os.makedirs(save_dir, exist_ok=True)

    # 数据
    train_loader, test_loader = get_data_loaders(cfg)

    # 加载 baseline
    model = build_model(cfg).to(device)
    ckpt = torch.load(cfg['baseline_checkpoint'], map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    baseline_acc = ckpt.get('best_acc', 0.0)
    print(f'Baseline 已加载，best_acc={baseline_acc:.2f}%')

    criterion = nn.CrossEntropyLoss()
    example_inputs = torch.randn(1, 3, 32, 32).to(device)

    # ─── 剪枝 ────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('阶段一：剪枝')
    print('='*60)

    flops_b, params_b = compute_flops_params(model, device=str(device))
    f_str, p_str = format_flops_params(flops_b, params_b)
    print(f'剪枝前 → FLOPs: {f_str}  Params: {p_str}')

    model, stats = prune(
        model, method=method,
        prune_ratio=cfg['prune_ratio'],
        example_inputs=example_inputs,
        train_loader=train_loader if method in ('taylor', 'dmc') else None,
        criterion=criterion       if method in ('taylor', 'dmc') else None,
        device=device,
        taylor_batches=args.taylor_batches,
        min_channels=cfg.get('min_channels', 2),
        dmc_warmup_epochs=args.dmc_warmup_epochs,
    )

    flops_a, params_a = compute_flops_params(model, device=str(device))
    f_str2, p_str2 = format_flops_params(flops_a, params_a)
    print(f'剪枝后 → FLOPs: {f_str2}  Params: {p_str2}')
    print(f'FLOPs ↓{compute_reduction(flops_b, flops_a):.1f}%  '
          f'Params ↓{compute_reduction(params_b, params_a):.1f}%')

    # 剪枝后精度（微调前）
    acc_before_ft = evaluate(model, test_loader, criterion, device)[1]
    print(f'剪枝后精度（微调前）：{acc_before_ft:.2f}%')
    stats['acc_before_finetune'] = round(acc_before_ft, 4)
    stats['model']   = cfg['model']
    stats['dataset'] = cfg.get('dataset', 'cifar10')

    # ─── 微调 ────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('阶段二：微调')
    print('='*60)

    optimizer = build_finetune_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg['finetune_lr_milestones'],
        gamma=cfg['finetune_lr_gamma'],
    )

    best_acc = 0.0
    records = []

    for epoch in range(1, cfg['finetune_epochs'] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        _, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]['lr']
        log_epoch(epoch, cfg['finetune_epochs'], train_loss, train_acc, test_acc,
                  lr, cfg.get('log_interval', 10))

        records.append({
            'epoch': epoch, 'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 4), 'test_acc': round(test_acc, 4),
            'lr': lr,
        })

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_acc': best_acc,
                'cfg': cfg,
                'method': method,
            }, os.path.join(save_dir, 'pruned_best.pth'))

    # ─── 保存结果 ─────────────────────────────────────────────
    stats['acc_after_finetune'] = round(best_acc, 4)
    stats['acc_drop'] = round(baseline_acc - best_acc, 4)

    with open(os.path.join(save_dir, 'prune_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    save_log(os.path.join(save_dir, 'finetune_log.json'), records)

    print(f'\n{"="*60}')
    print(f'方法：{method}  剪枝率：{cfg["prune_ratio"]}')
    print(f'Baseline 精度：      {baseline_acc:.2f}%')
    print(f'微调后最优精度：     {best_acc:.2f}%')
    print(f'精度损失：           {baseline_acc - best_acc:.2f}%')
    print(f'FLOPs 削减：         {stats["flops_reduction_pct"]}%')
    print(f'参数量削减：         {stats["params_reduction_pct"]}%')
    print(f'结果保存至：{save_dir}')
    print('='*60)


if __name__ == '__main__':
    main()
