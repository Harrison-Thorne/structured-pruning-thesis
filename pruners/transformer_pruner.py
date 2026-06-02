"""
Transformer 结构化剪枝接口（ViT-Small / DeiT-Small / Swin-Tiny on Tiny-ImageNet）
支持三种算法：
  - magnitude : GroupMagnitudeImportance (L2 范数，无需梯度)
  - taylor    : GroupTaylorImportance (一阶泰勒，需少量 forward/backward)
  - dmc       : GrowingRegPruner (Growing Regularization, ICLR 2021，需稀疏预训练)

剪枝策略：FFN 宽度剪枝（Feed-Forward Network hidden-dim pruning）
  - 仅剪枝 MLP 层的 fc1 输出维度（即 fc1.out = fc2.in = hidden_dim）
  - 保持 Attention 层（QKV、proj）不变，避免多头注意力维度约束冲突
  - Swin 的 PatchMerging 也跳过（4C→2C 的比例约束与全局剪枝不兼容）

不适用说明：
  - isomorphic 因多头维度约束导致推理失败
  - slimming 依赖 BN γ，Transformer 无 BN 层
  - dmc 使用 Linear 层 L2 重要性 + growing regularization，适用于 FFN Linear 层
"""

import torch
import torch_pruning as tp
from torch.amp import GradScaler, autocast


def _build_ignored_layers(model):
    """
    跳过以下层，仅剪枝 MLP 隐藏层维度：
    1. 分类头 Linear
    2. Attention 投影层：QKV、proj（维度与 num_heads/head_dim 强耦合）
    3. Swin PatchMerging 中的 Linear 和 LayerNorm（4C→2C 比例约束）
    """
    ignored = []
    for name, m in model.named_modules():
        # 分类头
        if isinstance(m, torch.nn.Linear) and 'head' in name:
            ignored.append(m)
        # Attention 层（注意 .proj 不含 downsample，要精确匹配）
        if isinstance(m, torch.nn.Linear) and (
            name.endswith('.qkv') or
            (name.endswith('.proj') and 'attn' in name) or
            ('.attn.proj' in name)
        ):
            ignored.append(m)
        # Swin PatchMerging
        if 'downsample' in name and isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm)):
            ignored.append(m)
    return ignored


def _accumulate_gradients(model, train_loader, criterion, device, n_batches=10):
    model.train()
    model.zero_grad()
    for i, (inputs, targets) in enumerate(train_loader):
        if i >= n_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()


def prune_transformer(model, method, prune_ratio, example_inputs,
                      train_loader=None, criterion=None, device='cpu',
                      taylor_batches=10, min_channels=8, dmc_warmup_epochs=5):
    """
    统一 Transformer FFN 剪枝入口

    Args:
        model              : 加载了 baseline 权重的 timm 模型
        method             : 'magnitude' | 'taylor' | 'dmc'
        prune_ratio        : 全局 MLP hidden-dim 剪枝比例
        example_inputs     : 示例输入 tensor（1, 3, H, W）
        train_loader       : Taylor / DMC 模式下的 DataLoader
        criterion          : Taylor / DMC 模式下的损失函数
        device             : 计算设备
        taylor_batches     : Taylor 梯度积累 batch 数
        min_channels       : 每层保留最少通道数
        dmc_warmup_epochs  : DMC 模式下稀疏预训练的 epoch 数

    Returns:
        model  : 剪枝后模型
        stats  : dict，含剪枝前后 FLOPs/Params
    """
    from utils.metrics import compute_flops_params

    model = model.to(device)
    example_inputs = example_inputs.to(device)
    input_size = tuple(example_inputs.shape)

    flops_before, params_before = compute_flops_params(model, input_size=input_size, device=str(device))
    ignored_layers = _build_ignored_layers(model)

    if method == 'magnitude':
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner = tp.pruner.MagnitudePruner(
            model, example_inputs,
            importance=imp,
            pruning_ratio=prune_ratio,
            global_pruning=True,
            ignored_layers=ignored_layers,
            round_to=min_channels,
        )
        pruner.step()

    elif method == 'taylor':
        if train_loader is None or criterion is None:
            raise ValueError('Taylor 模式需要提供 train_loader 和 criterion')
        imp = tp.importance.GroupTaylorImportance()
        pruner = tp.pruner.MagnitudePruner(
            model, example_inputs,
            importance=imp,
            pruning_ratio=prune_ratio,
            global_pruning=True,
            ignored_layers=ignored_layers,
            round_to=min_channels,
        )
        print(f'  [Taylor] 积累 {taylor_batches} batch 梯度...')
        _accumulate_gradients(model, train_loader, criterion, device, taylor_batches)
        pruner.step()
        model.zero_grad()
        # 清除 Taylor importance 遗留的 backward hooks，避免微调时 10x 速度损失
        for p in model.parameters():
            if hasattr(p, '_backward_hooks') and p._backward_hooks:
                p._backward_hooks.clear()
        for m in model.modules():
            if hasattr(m, '_backward_hooks') and m._backward_hooks:
                m._backward_hooks.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elif method == 'dmc':
        # Neural Pruning via Growing Regularization (ICLR 2021)
        # GrowingRegPruner 对 Linear 层同样有效，适用于 Transformer FFN hidden-dim 剪枝
        if train_loader is None or criterion is None:
            raise ValueError('DMC 模式需要提供 train_loader 和 criterion')
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner = tp.pruner.GrowingRegPruner(
            model, example_inputs,
            importance=imp,
            pruning_ratio=prune_ratio,
            global_pruning=True,
            ignored_layers=ignored_layers,
            round_to=min_channels,
            reg=1e-4,
            delta_reg=1e-4,
        )
        # 稀疏预训练：growing regularization 驱动低重要性 FFN 通道趋近于零
        # 使用 AMP 加速，与 baseline 训练保持一致
        warmup_optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
        warmup_scaler = GradScaler('cuda') if torch.cuda.is_available() else None
        print(f'  [DMC] 稀疏预训练 {dmc_warmup_epochs} epoch（growing regularization）...')
        model.train()
        for ep in range(dmc_warmup_epochs):
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                warmup_optim.zero_grad()
                if warmup_scaler is not None:
                    with autocast('cuda'):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                    warmup_scaler.scale(loss).backward()
                    warmup_scaler.unscale_(warmup_optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    pruner.regularize(model)
                    warmup_scaler.step(warmup_optim)
                    warmup_scaler.update()
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    pruner.regularize(model)
                    warmup_optim.step()
            pruner.update_reg()
            print(f'    warmup [{ep+1}/{dmc_warmup_epochs}]')
        pruner.step()
        model.zero_grad()

    else:
        raise ValueError(f'未知方法：{method}，可选：magnitude / taylor / dmc')

    flops_after, params_after = compute_flops_params(model, input_size=input_size, device=str(device))

    def safe_pct(a, b):
        return round((b - a) / b * 100, 2) if b > 0 else 0.0

    stats = {
        'method':               method,
        'prune_ratio':          prune_ratio,
        'flops_before':         flops_before,
        'flops_after':          flops_after,
        'flops_reduction_pct':  safe_pct(flops_after, flops_before),
        'params_before':        params_before,
        'params_after':         params_after,
        'params_reduction_pct': safe_pct(params_after, params_before),
    }
    return model, stats
