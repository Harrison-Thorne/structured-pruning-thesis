"""
FLOPs 和参数量计算工具
依赖 thop 库：pip install thop
"""

import copy
import torch
from thop import profile, clever_format


def compute_flops_params(model, input_size=(1, 3, 32, 32), device='cpu'):
    """
    计算模型的 FLOPs 和参数量

    Args:
        model: PyTorch 模型
        input_size: 输入张量形状，CIFAR 默认 (1, 3, 32, 32)
        device: 计算设备

    Returns:
        flops (int): 浮点运算次数
        params (int): 参数量

    注意：thop.profile 会向模型注入 total_ops/total_params buffer，
    此处对副本操作，避免污染原模型的 state_dict。
    """
    model_copy = copy.deepcopy(model).to(device)
    model_copy.eval()
    dummy_input = torch.randn(*input_size).to(device)

    flops, params = profile(model_copy, inputs=(dummy_input,), verbose=False)
    del model_copy
    return int(flops), int(params)


def format_flops_params(flops, params):
    """
    将 FLOPs 和参数量格式化为可读字符串

    Returns:
        flops_str (str), params_str (str)
    """
    flops_str, params_str = clever_format([flops, params], '%.3f')
    return flops_str, params_str


def compute_reduction(original, pruned):
    """
    计算削减比例

    Args:
        original (int): 剪枝前的值
        pruned (int): 剪枝后的值

    Returns:
        reduction_pct (float): 削减百分比，如 40.5 表示减少了 40.5%
    """
    return 100.0 * (original - pruned) / original


def print_model_stats(model, label='模型', input_size=(1, 3, 32, 32), device='cpu'):
    """打印模型的 FLOPs 和参数量摘要"""
    flops, params = compute_flops_params(model, input_size, device)
    flops_str, params_str = format_flops_params(flops, params)
    print(f'[{label}] FLOPs: {flops_str}  Params: {params_str}')
    return flops, params
