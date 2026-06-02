#!/bin/bash
# DMC 补充实验全量运行脚本
# 用法：bash run_dmc_experiments.sh
# 预计总时间：60-80 小时（RTX 3060）
# 每个实验会检查 prune_stats.json 是否存在（Transformer 脚本自带跳过逻辑）

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# 单次实验失败容错包装
run_exp() {
    local cmd="$*"
    echo "  CMD: $cmd"
    if ! eval "$cmd"; then
        echo "  [WARNING] 实验失败，继续下一组：$cmd" >&2
    fi
}

echo "===== DMC 补充实验 ====="
echo "开始时间：$(date)"

# ── CIFAR-10 ──────────────────────────────────────────────────
echo ""
echo "--- CIFAR-10 ---"
for model_cfg in tp_cifar10_resnet56 tp_cifar10_resnet32 tp_cifar10_resnet110 tp_cifar10_vgg16 tp_cifar10_mobilenetv2; do
    for ratio in 0.3 0.5 0.7 0.85; do
        echo "  [CIFAR-10] $model_cfg  ratio=$ratio"
        run_exp python train_tp.py \
            --config configs/${model_cfg}.yaml \
            --method dmc \
            --prune_ratio ${ratio} \
            --dmc_warmup_epochs 10
    done
done

# ── CIFAR-100 ─────────────────────────────────────────────────
echo ""
echo "--- CIFAR-100 ---"
for ratio in 0.3 0.5 0.7 0.85; do
    echo "  [CIFAR-100] tp_cifar100_vgg19  ratio=$ratio"
    run_exp python train_tp.py \
        --config configs/tp_cifar100_vgg19.yaml \
        --method dmc \
        --prune_ratio ${ratio} \
        --dmc_warmup_epochs 10
done

# ── Tiny-ImageNet CNN ─────────────────────────────────────────
echo ""
echo "--- Tiny-ImageNet CNN ---"
for model_cfg in tp_tinyimagenet_resnet34 tp_tinyimagenet_resnet50; do
    for ratio in 0.3 0.5 0.7; do
        echo "  [TinyImageNet CNN] $model_cfg  ratio=$ratio"
        run_exp python train_tp_tinyimagenet.py \
            --config configs/${model_cfg}.yaml \
            --method dmc \
            --prune_ratio ${ratio} \
            --dmc_warmup_epochs 10
    done
done

# ── Tiny-ImageNet Transformer ─────────────────────────────────
echo ""
echo "--- Tiny-ImageNet Transformer ---"
for model_cfg in tp_tinyimagenet_vit tp_tinyimagenet_deit tp_tinyimagenet_swin; do
    for ratio in 0.3 0.5 0.7; do
        echo "  [TinyImageNet Transformer] $model_cfg  ratio=$ratio"
        run_exp python train_tp_transformer.py \
            --config configs/${model_cfg}.yaml \
            --method dmc \
            --prune_ratio ${ratio} \
            --dmc_warmup_epochs 5
    done
done

# ── 重新生成图表 ──────────────────────────────────────────────
echo ""
echo "--- 重新生成图表 ---"
python analyze_all.py --out results/figures
cp results/figures/*.png thesis/figures/

echo ""
echo "===== 全部完成！====="
echo "结束时间：$(date)"
