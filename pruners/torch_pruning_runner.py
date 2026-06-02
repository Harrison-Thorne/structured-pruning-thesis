"""
torch-pruning 统一接口
支持五种剪枝算法：
  - magnitude  : GroupMagnitudeImportance (L2 norm, one-shot, 无需梯度)
  - taylor     : GroupTaylorImportance (一阶泰勒, 需要少量 forward/backward)
  - isomorphic : MagnitudePruner(isomorphic=True) — ECCV 2024 同构剪枝
  - slimming   : BNScalePruner (Network Slimming, BN γ 重要性, 通用版本)
  - dmc        : GrowingRegPruner (Neural Pruning via Growing Regularization, ICLR 2021)
                 通过递增正则化驱动低重要性通道权重趋近于零，然后一次性剪枝

所有算法共用同一个 prune() 入口，返回剪枝后的 model 和统计信息。
"""

import torch
import torch_pruning as tp


def _get_ignored_layers(model):
    """跳过最后一层 FC（分类头不剪）"""
    ignored = []
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            ignored.append(m)
    return ignored  # 只返回最后的 linear；torch-pruning 会自动处理 shortcut


def _accumulate_taylor_gradients(model, train_loader, criterion, device, n_batches=10):
    """为 Taylor importance 积累梯度，只需少量 batch"""
    model.train()
    model.zero_grad()
    for i, (inputs, targets) in enumerate(train_loader):
        if i >= n_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()


def prune(model, method, prune_ratio, example_inputs,
          train_loader=None, criterion=None, device='cpu',
          taylor_batches=10, min_channels=2, dmc_warmup_epochs=10):
    """
    统一剪枝入口

    Args:
        model              : 要剪枝的模型（已加载 baseline 权重）
        method             : 'magnitude' | 'taylor' | 'isomorphic' | 'slimming' | 'dmc'
        prune_ratio        : 全局通道剪枝比例，如 0.5
        example_inputs     : 一个示例输入 tensor，用于 DepGraph 追踪计算图
        train_loader       : DataLoader，Taylor / DMC 模式下需要
        criterion          : 损失函数，Taylor / DMC 模式下需要
        device             : 'cuda' 或 'cpu'
        taylor_batches     : Taylor 模式下用于积累梯度的 batch 数
        min_channels       : 每层保留的最少通道数
        dmc_warmup_epochs  : DMC 模式下稀疏预训练的 epoch 数

    Returns:
        model         : 剪枝后的模型（原地修改）
        stats         : dict，包含剪枝前后 FLOPs/Params 信息
    """
    from utils.metrics import compute_flops_params

    model = model.to(device)
    example_inputs = example_inputs.to(device)

    input_size = tuple(example_inputs.shape)
    flops_before, params_before = compute_flops_params(model, input_size=input_size, device=str(device))
    acc_before_prune = None  # 由调用方评估，这里不做

    ignored_layers = _get_ignored_layers(model)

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
        # 积累梯度
        print(f'  [Taylor] 积累 {taylor_batches} batch 梯度...')
        _accumulate_taylor_gradients(model, train_loader, criterion, device, taylor_batches)
        pruner.step()
        model.zero_grad()

    elif method == 'isomorphic':
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner = tp.pruner.MagnitudePruner(
            model, example_inputs,
            importance=imp,
            pruning_ratio=prune_ratio,
            global_pruning=True,
            isomorphic=True,          # ECCV 2024 同构剪枝模式
            ignored_layers=ignored_layers,
            round_to=min_channels,
        )
        pruner.step()

    elif method == 'slimming':
        # Network Slimming via BNScalePruner (通用版，支持 torchvision ResNet)
        # BNScaleImportance 使用 BN γ 值作为重要性指标，等价于 Slimming
        imp = tp.importance.BNScaleImportance()
        pruner = tp.pruner.BNScalePruner(
            model, example_inputs,
            importance=imp,
            pruning_ratio=prune_ratio,
            global_pruning=True,
            ignored_layers=ignored_layers,
            round_to=min_channels,
        )
        pruner.step()

    elif method == 'dmc':
        # Neural Pruning via Growing Regularization (ICLR 2021, arxiv:2012.09243)
        # 通过递增 L2 正则化使低重要性通道权重趋近于零，然后基于 magnitude 一次性剪枝
        # 与 Magnitude 一次性剪枝不同：DMC 会在剪枝前修改权重分布，使剪枝决策更稳定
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
        # 稀疏预训练：用 growing regularization 驱动低重要性通道趋近于零
        warmup_optim = torch.optim.SGD(
            model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4
        )
        print(f'  [DMC] 稀疏预训练 {dmc_warmup_epochs} epoch（growing regularization）...')
        model.train()
        for ep in range(dmc_warmup_epochs):
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                warmup_optim.zero_grad()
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
        raise ValueError(f'未知剪枝方法：{method}，可选：magnitude / taylor / isomorphic / slimming / dmc')

    flops_after, params_after = compute_flops_params(model, input_size=input_size, device=str(device))

    def safe_pct(a, b):
        return round((b - a) / b * 100, 2) if b > 0 else 0.0

    stats = {
        'method':              method,
        'prune_ratio':         prune_ratio,
        'flops_before':        flops_before,
        'flops_after':         flops_after,
        'flops_reduction_pct': safe_pct(flops_after, flops_before),
        'params_before':       params_before,
        'params_after':        params_after,
        'params_reduction_pct': safe_pct(params_after, params_before),
    }

    return model, stats
