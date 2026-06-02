"""
Tiny-ImageNet-200 Baseline 训练入口
支持两种数据加载方式：
  1. ImageFolder（解压后的目录结构）
  2. HuggingFace datasets（自动下载）

用法：
  python train_tinyimagenet_baseline.py --config configs/tinyimagenet_resnet34_baseline.yaml
  python train_tinyimagenet_baseline.py --config configs/tinyimagenet_resnet34_baseline.yaml --epochs 5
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
from torchvision import transforms, datasets

from models.resnet_imagenet import resnet34_tinyimagenet, resnet50_tinyimagenet
from utils.trainer import train_one_epoch, evaluate, build_scheduler, log_epoch, save_log
from utils.metrics import print_model_stats


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Tiny-ImageNet 统计值（64×64）
MEAN = (0.4802, 0.4481, 0.3975)
STD  = (0.2770, 0.2691, 0.2821)


def get_tinyimagenet_loaders_folder(data_dir, batch_size, num_workers):
    """从解压后的目录结构加载"""
    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_dir = os.path.join(data_dir, 'train')
    val_dir   = os.path.join(data_dir, 'val')

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset   = datasets.ImageFolder(val_dir,   transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def get_tinyimagenet_loaders_hf(batch_size, num_workers, cache_dir='./data/hf_cache'):
    """从 HuggingFace datasets 加载"""
    from datasets import load_dataset
    from torch.utils.data import Dataset
    from PIL import Image

    train_transform = transforms.Compose([
        transforms.RandomCrop(64, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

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

    ds = load_dataset('zh-plus/tiny-imagenet', cache_dir=cache_dir)
    train_dataset = HFDataset(ds['train'], train_transform)
    val_dataset   = HFDataset(ds['valid'], val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def get_loaders(cfg):
    folder_path = os.path.join(cfg['data_dir'], 'tiny-imagenet-200', 'val')
    if os.path.isdir(folder_path):
        print('使用 ImageFolder 加载 Tiny-ImageNet')
        return get_tinyimagenet_loaders_folder(
            os.path.join(cfg['data_dir'], 'tiny-imagenet-200'),
            cfg['batch_size'], cfg['num_workers']
        )
    else:
        print('使用 HuggingFace datasets 加载 Tiny-ImageNet')
        return get_tinyimagenet_loaders_hf(
            cfg['batch_size'], cfg['num_workers'],
            cache_dir=cfg.get('hf_cache_dir', './data/hf_cache')
        )


MODEL_MAP = {
    'resnet34': resnet34_tinyimagenet,
    'resnet50': resnet50_tinyimagenet,
}


def build_model(cfg):
    name = cfg['model'].lower()
    if name not in MODEL_MAP:
        raise ValueError(f'未知模型：{name}')
    return MODEL_MAP[name](num_classes=cfg['num_classes'],
                           pretrained=cfg.get('pretrained', False))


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
    print(f'设备：{device}  模型：{cfg["model"]}  数据集：Tiny-ImageNet-200')

    save_dir = cfg['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    train_loader, val_loader = get_loaders(cfg)
    model = build_model(cfg).to(device)
    print_model_stats(model, label=cfg['model'], input_size=(1, 3, 64, 64), device=str(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['lr'],
                                momentum=cfg['momentum'],
                                weight_decay=cfg['weight_decay'],
                                nesterov=cfg.get('nesterov', True))
    scheduler = build_scheduler(optimizer, cfg)

    best_acc = 0.0
    records = []

    print(f'\n开始训练，共 {cfg["epochs"]} epoch\n')
    for epoch in range(1, cfg['epochs'] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch)
        _, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]['lr']
        log_epoch(epoch, cfg['epochs'], train_loss, train_acc, val_acc,
                  lr, cfg.get('log_interval', 10))
        records.append({'epoch': epoch, 'train_loss': round(train_loss, 6),
                        'train_acc': round(train_acc, 4), 'test_acc': round(val_acc, 4),
                        'lr': lr})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_acc': best_acc, 'cfg': cfg},
                       os.path.join(save_dir, 'checkpoint_best.pth'))

    torch.save({'epoch': cfg['epochs'], 'model_state_dict': model.state_dict(),
                'best_acc': best_acc, 'cfg': cfg},
               os.path.join(save_dir, 'checkpoint_last.pth'))
    save_log(os.path.join(save_dir, 'log.json'), records)

    print(f'\n训练完成！最优 Val Acc: {best_acc:.2f}%')
    print(f'结果保存至：{save_dir}')


if __name__ == '__main__':
    main()
