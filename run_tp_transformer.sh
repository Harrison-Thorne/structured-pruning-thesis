#!/bin/bash
# Transformer 全量剪枝扫描：3 模型 × 2 方法 × 3 压缩率 = 18 实验
# 含断点跳过（prune_stats.json 存在则跳过）
set -e

METHODS=("magnitude" "taylor")
RATIOS=("0.3" "0.5" "0.7")

# 模型名 → baseline config 映射（config 文件名中的模型段）
declare -A BASELINE_CFG
BASELINE_CFG["vit_small"]="vit"
BASELINE_CFG["deit_small"]="deit"
BASELINE_CFG["swin_tiny"]="swin"

# ─── 阶段一：Baseline 训练 ────────────────────────────────────────
echo "========================================"
echo "阶段一：Baseline 训练（共 3 个模型）"
echo "========================================"

for MODEL in vit_small deit_small swin_tiny; do
    CFG_KEY="${BASELINE_CFG[$MODEL]}"
    CKPT="./results/tinyimagenet/${MODEL}/baseline/checkpoint_best.pth"
    if [ -f "$CKPT" ]; then
        echo "[跳过] ${MODEL} baseline 已完成"
    else
        echo ">>> 训练 ${MODEL} baseline..."
        python train_transformer_baseline.py \
            --config "configs/tinyimagenet_${CFG_KEY}_baseline.yaml"
    fi
done

# ─── 阶段二：剪枝 + 微调 ─────────────────────────────────────────
echo ""
echo "========================================"
echo "阶段二：剪枝实验（3 模型 × 2 方法 × 3 比例 = 18 个）"
echo "========================================"

for MODEL in vit_small deit_small swin_tiny; do
    CFG_KEY="${BASELINE_CFG[$MODEL]}"
    for METHOD in "${METHODS[@]}"; do
        for RATIO in "${RATIOS[@]}"; do
            RATIO_INT=$(echo "$RATIO * 100" | bc | cut -d. -f1)
            RATIO_TAG="p${RATIO_INT}"
            OUT_DIR="./results/tinyimagenet/${MODEL}/${METHOD}_${RATIO_TAG}"

            if [ -f "${OUT_DIR}/prune_stats.json" ]; then
                echo "[跳过] ${MODEL} ${METHOD} ${RATIO_TAG}"
                continue
            fi

            echo ">>> ${MODEL}  ${METHOD}  ratio=${RATIO}  →  ${OUT_DIR}"
            python train_tp_transformer.py \
                --config "configs/tp_tinyimagenet_${CFG_KEY}.yaml" \
                --method "${METHOD}" \
                --prune_ratio "${RATIO}" \
                --taylor_batches 10
        done
    done
done

# ─── 阶段三：汇总分析 ────────────────────────────────────────────
echo ""
echo "========================================"
echo "阶段三：生成图表"
echo "========================================"
python analyze_all.py --out results/figures

echo ""
echo "全部完成！结果位于 results/tinyimagenet/{vit_small,deit_small,swin_tiny}/"
