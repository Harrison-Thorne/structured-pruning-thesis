"""
Transformer 剪枝 + 微调训练入口
支持：ViT-Small / DeiT-Small / Swin-Tiny × magnitude / taylor × p30 / p50 / p70

用法：
  python train_tp_transformer.py --config configs/tp_tinyimagenet_vit.yaml --method magnitude --prune_ratio 0.3
  python train_tp_transformer.py --config configs/tp_tinyimagenet_deit.yaml --method taylor --prune_ratio 0.5
  # 冒烟测试
  python train_tp_transformer.py --config configs/tp_tinyimagenet_vit.yaml --method magnitude --prune_ratio 0.3 --finetune_epochs 2
"""

import os
import json
import math
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
import yaml

from models.transformer_tinyimagenet import create_transformer
from pruners.transformer_pruner import prune_transformer
from train_transformer_baseline import get_loaders, evaluate
from utils.metrics import compute_flops_params, format_flops_params, compute_reduction
from utils.trainer import save_log


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        with autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def build_finetune_optimizer(model, cfg):
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg['finetune_lr'],
        weight_decay=cfg['finetune_weight_decay'],
    )


def build_finetune_scheduler(optimizer, cfg):
    total = cfg['finetune_epochs']
    def lr_lambda(epoch):
        progress = epoch / max(total, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',          required=True)
    parser.add_argument('--method',            required=True, choices=['magnitude', 'taylor', 'dmc'])
    parser.add_argument('--prune_ratio',       type=float, default=None)
    parser.add_argument('--save_dir',          type=str,   default=None)
    parser.add_argument('--finetune_epochs',   type=int,   default=None)
    parser.add_argument('--taylor_batches',    type=int,   default=10)
    parser.add_argument('--dmc_warmup_epochs', type=int,   default=5,  help='DMC 稀疏预训练 epoch 数')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if args.prune_ratio     is not None: cfg['prune_ratio']     = args.prune_ratio
    if args.finetune_epochs is not None: cfg['finetune_epochs'] = args.finetune_epochs

    method = args.method
    if args.save_dir is not None:
        save_dir = args.save_dir
    else:
        ratio_tag = f"p{int(cfg['prune_ratio'] * 100)}"
        save_dir = os.path.join(cfg['base_save_dir'], f'{method}_{ratio_tag}')

    # 断点跳过
    done_flag = os.path.join(save_dir, 'prune_stats.json')
    if os.path.exists(done_flag):
        print(f'[跳过] 已完成：{save_dir}')
        return

    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备：{device}  模型：{cfg["model"]}  方法：{method}  剪枝率：{cfg["prune_ratio"]}')

    os.makedirs(save_dir, exist_ok=True)

    train_loader, val_loader = get_loaders(cfg)

    # 加载 baseline
    model = create_transformer(cfg['model'], num_classes=cfg['num_classes'], pretrained=False).to(device)
    ckpt = torch.load(cfg['baseline_checkpoint'], map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    baseline_acc = ckpt.get('best_acc', 0.0)
    print(f'Baseline 已加载，best_acc={baseline_acc:.2f}%')

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    img_size  = cfg.get('img_size', 224)
    example_inputs = torch.randn(1, 3, img_size, img_size).to(device)

    # ─── 剪枝 ────────────────────────────────────────────────
    print(f'\n{"="*60}\n阶段一：剪枝\n{"="*60}')
    flops_b, params_b = compute_flops_params(model, input_size=(1, 3, img_size, img_size), device=str(device))
    print(f'剪枝前 → FLOPs: {format_flops_params(flops_b, params_b)[0]}  '
          f'Params: {format_flops_params(flops_b, params_b)[1]}')

    model, stats = prune_transformer(
        model, method=method,
        prune_ratio=cfg['prune_ratio'],
        example_inputs=example_inputs,
        train_loader=train_loader if method in ('taylor', 'dmc') else None,
        criterion=criterion       if method in ('taylor', 'dmc') else None,
        device=device,
        taylor_batches=args.taylor_batches,
        min_channels=cfg.get('min_channels', 8),
        dmc_warmup_epochs=args.dmc_warmup_epochs,
    )

    f2, p2 = compute_flops_params(model, input_size=(1, 3, img_size, img_size), device=str(device))
    f_s, p_s = format_flops_params(f2, p2)
    print(f'剪枝后 → FLOPs: {f_s}  Params: {p_s}')
    print(f'FLOPs ↓{compute_reduction(flops_b, f2):.1f}%  Params ↓{compute_reduction(params_b, p2):.1f}%')

    acc_before_ft = evaluate(model, val_loader, criterion, device)[1]
    print(f'剪枝后精度（微调前）：{acc_before_ft:.2f}%')
    stats['acc_before_finetune'] = round(acc_before_ft, 4)
    stats['model']   = cfg['model']
    stats['dataset'] = 'tinyimagenet'

    # ─── 微调 ────────────────────────────────────────────────
    print(f'\n{"="*60}\n阶段二：微调\n{"="*60}')
    optimizer = build_finetune_optimizer(model, cfg)
    scheduler = build_finetune_scheduler(optimizer, cfg)
    scaler    = GradScaler('cuda')

    best_acc = 0.0
    records  = []
    log_interval = cfg.get('log_interval', 5)

    for epoch in range(1, cfg['finetune_epochs'] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        _, test_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]['lr']
        if epoch % log_interval == 0 or epoch == cfg['finetune_epochs']:
            print(f'Epoch {epoch:3d}/{cfg["finetune_epochs"]} | Loss: {train_loss:.4f} | '
                  f'Train: {train_acc:.2f}% | Val: {test_acc:.2f}% | LR: {lr:.6f}')

        records.append({'epoch': epoch, 'train_loss': round(train_loss, 6),
                        'train_acc': round(train_acc, 4), 'test_acc': round(test_acc, 4), 'lr': lr})

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(save_dir, exist_ok=True)
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'best_acc': best_acc, 'cfg': cfg, 'method': method,
            }, os.path.join(save_dir, 'pruned_best.pth'))

    # ─── 保存 ────────────────────────────────────────────────
    stats['acc_after_finetune'] = round(best_acc, 4)
    stats['acc_drop']           = round(baseline_acc - best_acc, 4)

    with open(os.path.join(save_dir, 'prune_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    save_log(os.path.join(save_dir, 'finetune_log.json'), records)

    print(f'\n{"="*60}')
    print(f'方法：{method}  剪枝率：{cfg["prune_ratio"]}')
    print(f'Baseline 精度：      {baseline_acc:.2f}%')
    print(f'微调后最优精度：     {best_acc:.2f}%')
    print(f'精度损失：           {baseline_acc - best_acc:.2f}%')
    print(f'FLOPs 削减：         {stats["flops_reduction_pct"]}%')
    print(f'结果保存至：{save_dir}')
    print('='*60)


if __name__ == '__main__':
    main()
