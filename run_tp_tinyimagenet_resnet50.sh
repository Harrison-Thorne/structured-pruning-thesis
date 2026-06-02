#!/bin/bash
set -e
source .venv/bin/activate
CONFIG=configs/tp_tinyimagenet_resnet50.yaml
BASE_DIR=./results/tinyimagenet/resnet50

echo "=== ResNet-50 Tiny-ImageNet Pruning Experiments ==="
for method in magnitude taylor isomorphic slimming; do
    for ratio in 0.3 0.5 0.7; do
        ratio_tag="p$(echo "$ratio * 100" | bc | cut -d. -f1)"
        save_dir="${BASE_DIR}/${method}_${ratio_tag}"
        echo ""
        echo ">>> Method: $method  Ratio: $ratio"
        if [ -f "${save_dir}/prune_stats.json" ]; then
            echo "    [SKIP] 已完成，跳过"
            continue
        fi
        # 清理残留的不完整目录
        if [ -d "$save_dir" ]; then
            echo "    [CLEAN] 清理残留目录 $save_dir"
            rm -rf "$save_dir"
        fi
        python3 train_tp_tinyimagenet.py \
            --config $CONFIG \
            --method $method \
            --prune_ratio $ratio \
            --finetune_epochs 60
    done
done
echo ""
echo "=== All ResNet-50 pruning experiments done ==="
