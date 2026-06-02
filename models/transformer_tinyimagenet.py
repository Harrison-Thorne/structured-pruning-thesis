"""
Tiny-ImageNet-200 Transformer 模型工厂
使用 timm 预训练权重，支持 vit_small / deit_small / swin_tiny
"""

import timm


_MODEL_MAP = {
    'vit_small':  'vit_small_patch16_224',
    'deit_small': 'deit_small_patch16_224',
    'swin_tiny':  'swin_tiny_patch4_window7_224',
}

_DISPLAY_MAP = {
    'vit_small':  'ViT-Small',
    'deit_small': 'DeiT-Small',
    'swin_tiny':  'Swin-Tiny',
}


def create_transformer(model_name: str, num_classes: int = 200, pretrained: bool = True):
    key = model_name.lower()
    if key not in _MODEL_MAP:
        raise ValueError(f'未知模型：{model_name}，可选：{list(_MODEL_MAP)}')
    model = timm.create_model(_MODEL_MAP[key], pretrained=pretrained, num_classes=num_classes)
    return model


def get_timm_name(model_name: str) -> str:
    return _MODEL_MAP[model_name.lower()]


def get_display_name(model_name: str) -> str:
    return _DISPLAY_MAP.get(model_name.lower(), model_name)
