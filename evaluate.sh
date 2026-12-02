#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${CHECKPOINT:?Set CHECKPOINT to the model selected on validation data}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to your allocated GPU IDs}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "CUDA_VISIBLE_DEVICES must contain comma-separated GPU IDs" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES
IFS=',' read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
# Industrial_and_Scientific
# Office_Products
for category in "${CATEGORY:-Industrial_and_Scientific}"
do
    # your model path
    exp_name="$CHECKPOINT"

    exp_name_clean=$(basename "$exp_name")
    echo "Processing category: $category with model: $exp_name_clean (STANDARD MODE)"
    
    train_file=$(ls ./data/Amazon/train/${category}*.csv 2>/dev/null | head -1)
    test_file=$(ls ./data/Amazon/test/${category}*11.csv 2>/dev/null | head -1)
    info_file=$(ls ./data/Amazon/info/${category}*.txt 2>/dev/null | head -1)
    
    if [[ ! -f "$test_file" ]]; then
        echo "Error: Test file not found for category $category"
        exit 1
    fi
    if [[ ! -f "$info_file" ]]; then
        echo "Error: Info file not found for category $category"
        exit 1
    fi
    
    mkdir -p ./temp
    temp_dir="$(mktemp -d "./temp/${category}-${exp_name_clean}.XXXXXX")"
    echo "Creating temp directory: $temp_dir"
    mkdir -p "$temp_dir"
    
    echo "Splitting test data..."
    python ./split.py --input_path "$test_file" --output_path "$temp_dir" --cuda_list "$CUDA_VISIBLE_DEVICES"
    
    if [[ ! -f "$temp_dir/${gpu_ids[0]}.csv" ]]; then
        echo "Error: Data splitting failed for category $category"
        exit 1
    fi
    
    pids=()
    echo "Starting parallel evaluation (STANDARD MODE)..."
    for i in "${gpu_ids[@]}"
    do
        if [[ -f "$temp_dir/${i}.csv" ]]; then
            echo "Starting evaluation on GPU $i for category ${category}"
            # transfer_to_npu remaps the torch.cuda API but not the visible-device
            # env vars, so set the NPU equivalent too; CUDA ignores it.
            CUDA_VISIBLE_DEVICES=$i ASCEND_RT_VISIBLE_DEVICES=$i python -u ./evaluate.py \
                --base_model "$exp_name" \
                --info_file "$info_file" \
                --category ${category} \
                --test_data_path "$temp_dir/${i}.csv" \
                --result_json_data "$temp_dir/${i}.json" \
                --batch_size "${EVAL_BATCH_SIZE:-8}" \
                --num_beams "${NUM_BEAMS:-50}" \
                --max_new_tokens "${MAX_NEW_TOKENS:-256}" \
                --length_penalty 0.0 \
                --seed "${SEED:-42}" &
            pids+=("$!")
        else
            echo "Error: Split file $temp_dir/${i}.csv not found" >&2
            exit 1
        fi
    done
    echo "Waiting for all evaluation processes to complete..."
    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
    done
    if [[ "$failed" -ne 0 ]]; then
        echo "An evaluation worker failed; results will not be merged" >&2
        exit 1
    fi
    
    result_files=$(ls "$temp_dir"/*.json 2>/dev/null | wc -l)
    if [[ $result_files -ne ${#gpu_ids[@]} ]]; then
        echo "Error: Some evaluation results are missing" >&2
        exit 1
    fi
    
    output_dir="${RESULT_DIR:-./results/${exp_name_clean}}"
    echo "Creating output directory: $output_dir"
    mkdir -p "$output_dir"

    actual_cuda_list=$(ls "$temp_dir"/*.json 2>/dev/null | sed 's/.*\///g' | sed 's/\.json//g' | tr '\n' ',' | sed 's/,$//')
    echo "Merging results from GPUs: $actual_cuda_list"
    
    python ./merge.py \
        --input_path "$temp_dir" \
        --output_path "$output_dir/final_result_${category}.json" \
        --cuda_list "$actual_cuda_list"
    
    if [[ ! -f "$output_dir/final_result_${category}.json" ]]; then
        echo "Error: Result merging failed for category $category"
        exit 1
    fi
    
    echo "Calculating metrics..."
    python - "$test_file" "$output_dir/final_result_${category}.json" "$info_file" "${NUM_BEAMS:-50}" <<'PY'
import json
import sys
import pandas as pd
test_path, result_path, info_path, beams = sys.argv[1:]
with open(result_path) as stream:
    rows = json.load(stream)
with open(info_path) as stream:
    legal = {line.split("\t")[0].strip() for line in stream}
assert len(rows) == len(pd.read_csv(test_path)), "Missing test records"
assert all(len(row["predict"]) == int(beams) for row in rows), "Wrong recommendation count"
assert all(sid.strip() in legal for row in rows for sid in row["predict"]), "Invalid SID"
print("Verified complete test results:", len(rows))
PY
    python ./calc.py \
        --path "$output_dir/final_result_${category}.json" \
        --item_path "$info_file"
    
    echo "Completed processing for category: $category"
    echo "Results saved to: $output_dir/final_result_${category}.json"
    echo "----------------------------------------" 
done

echo "All categories processed!"
