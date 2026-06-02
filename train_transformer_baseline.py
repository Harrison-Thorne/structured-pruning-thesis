"""
Transformer Baseline 训练：ViT-Small / DeiT-Small / Swin-Tiny on Tiny-ImageNet-200
流程：加载 timm 预训练权重 → 微调 30 epoch → 保存最优 checkpoint

用法：
  python train_transformer_baseline.py --config configs/tinyimagenet_vit_baseline.yaml
  python train_transformer_baseline.py --config configs/tinyimagenet_swin_baseline.yaml --epochs 5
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import yaml
from PIL import Image

from models.transformer_tinyimagenet import create_transformer
from utils.metrics import compute_flops_params, format_flops_params
from utils.trainer import save_log


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ImageNet 标准化（与预训练权重一致）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_loaders(cfg):
    """返回 (train_loader, val_loader)，图像 resize 到 224×224"""
    img_size = cfg.get('img_size', 224)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    folder_path = os.path.join(cfg['data_dir'], 'tiny-imagenet-200', 'val')
    if os.path.isdir(folder_path):
        from torchvision import datasets
        print('使用 ImageFolder 加载 Tiny-ImageNet')
        train_dir = os.path.join(cfg['data_dir'], 'tiny-imagenet-200', 'train')
        val_dir   = folder_path
        train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
        val_ds   = datasets.ImageFolder(val_dir,   transform=val_transform)
    else:
        print('使用 HuggingFace datasets 加载 Tiny-ImageNet')
        from datasets import load_dataset

        class HFDataset(Dataset):
            def __init__(self, hf_split, transform):
                self.data = hf_split
                self.transform = transform
            def __len__(self):
                return len(self.data)
            def __getitem__(self, idx):
                item = self.data[idx]
                img = item['image']
                if not isinstance(img, Image.Image):
                    img = Image.fromarray(img)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                return self.transform(img), item['label']

        ds = load_dataset('zh-plus/tiny-imagenet',
                          cache_dir=cfg.get('hf_cache_dir', './data/hf_cache'))
        train_ds = HFDataset(ds['train'], train_transform)
        val_ds   = HFDataset(ds['valid'], val_transform)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              shuffle=True,  num_workers=cfg['num_workers'],
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'],
                              shuffle=False, num_workers=cfg['num_workers'],
                              pin_memory=True)
    return train_loader, val_loader


def build_optimizer(model, cfg):
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg['lr'],
        weight_decay=cfg['weight_decay'],
    )


def build_scheduler(optimizer, cfg, total_epochs):
    warmup_epochs = cfg.get('warmup_epochs', 5)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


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


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['epochs'] = args.epochs

    set_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备：{device}  模型：{cfg["model"]}  Tiny-ImageNet-200')

    os.makedirs(cfg['save_dir'], exist_ok=True)

    train_loader, val_loader = get_loaders(cfg)

    model = create_transformer(cfg['model'], num_classes=cfg['num_classes'],
                               pretrained=cfg.get('pretrained', True)).to(device)

    img_size = cfg.get('img_size', 224)
    flops, params = compute_flops_params(model, input_size=(1, 3, img_size, img_size), device=str(device))
    f_str, p_str = format_flops_params(flops, params)
    print(f'FLOPs: {f_str}  Params: {p_str}')

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get('label_smoothing', 0.1))
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, cfg['epochs'])
    scaler    = GradScaler('cuda')

    best_acc = 0.0
    records  = []

    print(f'\n开始训练，共 {cfg["epochs"]} epoch\n')
    for epoch in range(1, cfg['epochs'] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        _, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]['lr']
        log_interval = cfg.get('log_interval', 5)
        if epoch % log_interval == 0 or epoch == cfg['epochs']:
            print(f'Epoch {epoch:3d}/{cfg["epochs"]} | Loss: {train_loss:.4f} | '
                  f'Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | LR: {lr:.6f}')

        records.append({'epoch': epoch, 'train_loss': round(train_loss, 6),
                        'train_acc': round(train_acc, 4), 'test_acc': round(val_acc, 4),
                        'lr': lr})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'cfg': cfg,
            }, os.path.join(cfg['save_dir'], 'checkpoint_best.pth'))

    torch.save({'epoch': cfg['epochs'], 'model_state_dict': model.state_dict(),
                'best_acc': best_acc, 'cfg': cfg},
               os.path.join(cfg['save_dir'], 'checkpoint_last.pth'))
    save_log(os.path.join(cfg['save_dir'], 'log.json'), records)

    print(f'\n训练完成！最优 Val Acc: {best_acc:.2f}%')
    print(f'结果保存至：{cfg["save_dir"]}')


if __name__ == '__main__':
    main()
