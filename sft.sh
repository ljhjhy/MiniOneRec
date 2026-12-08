#!/usr/bin/env bash
# =============================================================================
# SFT 启动说明
#
# 本脚本启动全量 SFT：--sample -1 表示使用全部训练数据。
# 请先进入 Conda 环境，然后填写“实际存在”的模型、输出目录和 GPU 编号。
#
# 基线实验（原版 MiniOneRec，不启用历史适配器）：
#   conda activate MiniOneRec
#   export BASE_MODEL="/实际路径/Qwen2.5-7B"
#   export OUTPUT_DIR="/实际路径/outputs/baseline_sft"
#   export CUDA_VISIBLE_DEVICES="0,1,2,3"   # 改成你被分配到的 GPU 编号
#   export HISTORY_ADAPTER=False
#   bash sft.sh
#
# 改进实验（启用历史适配器）：
#   conda activate MiniOneRec
#   export BASE_MODEL="/实际路径/Qwen2.5-7B"
#   export OUTPUT_DIR="/实际路径/outputs/history_adapter_sft"
#   export CUDA_VISIBLE_DEVICES="0,1,2,3"   # 基线与改进应使用相同 GPU 数量
#   export HISTORY_ADAPTER=True
#   export HISTORY_RANK=32                  # 历史适配器的低秩维度，默认也是 32
#   bash sft.sh
#
# 可选参数（未设置时使用脚本中的默认值）：
#   export CATEGORY=Industrial_and_Scientific  # 或 Office_Products
#   export NUM_EPOCHS=10
#   export BATCH_SIZE=1024
#   export MICRO_BATCH_SIZE=16
#   export LEARNING_RATE=0.0003
#   export CUTOFF_LEN=512
#   export SEED=42
#
# 基线与改进实验必须使用不同 OUTPUT_DIR，避免 checkpoint 和日志互相覆盖。
# SFT 完成后需另外运行 evaluate.sh，才能生成推荐列表并计算 HR、NDCG。
# =============================================================================
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${BASE_MODEL:?Set BASE_MODEL to the original Qwen model directory}"
: "${OUTPUT_DIR:?Set a separate OUTPUT_DIR for this experiment}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPU IDs}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain comma-separated GPU IDs" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES
IFS=',' read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
history_adapter="${HISTORY_ADAPTER:-False}"
case "$history_adapter" in
    True|true|1) history_adapter=True ;;
    False|false|0) history_adapter=False ;;
    *) echo "HISTORY_ADAPTER must be True or False" >&2; exit 1 ;;
esac
# Office_Products, Industrial_and_Scientific
for category in "${CATEGORY:-Industrial_and_Scientific}"; do
    train_file=$(ls -f ./data/Amazon/train/${category}*11.csv)
    eval_file=$(ls -f ./data/Amazon/valid/${category}*11.csv)
    test_file=$(ls -f ./data/Amazon/test/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon/info/${category}*.txt)
    echo ${train_file} ${eval_file} ${info_file} ${test_file}
    
    torchrun --standalone --nproc_per_node="${#gpu_ids[@]}" \
            sft.py \
            --base_model "$BASE_MODEL" \
            --batch_size "${BATCH_SIZE:-1024}" \
            --micro_batch_size "${MICRO_BATCH_SIZE:-16}" \
            --train_file "$train_file" \
            --eval_file "$eval_file" \
            --output_dir "$OUTPUT_DIR" \
            --report_to "${REPORT_TO:-none}" \
            --sample -1 \
            --num_epochs "${NUM_EPOCHS:-10}" \
            --learning_rate "${LEARNING_RATE:-0.0003}" \
            --cutoff_len "${CUTOFF_LEN:-512}" \
            --history_adapter "$history_adapter" \
            --qbh_adapter "${QBH_ADAPTER:-False}" \
            --qbh_input_bridge "${QBH_INPUT_BRIDGE:-True}" \
            --qbh_output_bridge "${QBH_OUTPUT_BRIDGE:-True}" \
            --qbh_whitening "${QBH_WHITENING:-True}" \
            --qbh_center_logits "${QBH_CENTER_LOGITS:-True}" \
            --history_rank "${HISTORY_RANK:-128}" \
            --history_num_heads "${HISTORY_NUM_HEADS:-4}" \
            --trie_loss_weight "${TRIE_LOSS_WEIGHT:-0.0}" \
            --trie_label_smoothing "${TRIE_LABEL_SMOOTHING:-0.0}" \
            --category ${category} \
            --train_from_scratch False \
            --seed "${SEED:-42}" \
            --sid_index_path "./data/Amazon/index/${category}.index.json" \
            --item_meta_path "./data/Amazon/index/${category}.item.json" \
            --freeze_LLM False
done
