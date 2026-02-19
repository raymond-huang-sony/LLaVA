#!/bin/bash

set -ex


MODEL=${MODEL:-"liuhaotian/llava-v1.5-7b"}
MODEL_NAME=$(basename ${MODEL})

RESULT_PATH="./playground/data/eval/scienceqa/answers/${MODEL_NAME}.jsonl"
if [ -f "$RESULT_PATH" ]; then
    rm "$RESULT_PATH"
fi

python -m llava.eval.model_vqa_science \
    --model-path $MODEL \
    --question-file ./playground/data/eval/scienceqa/llava_test_CQM-A.json \
    --image-folder ./playground/data/eval/scienceqa/images/test \
    --answers-file $RESULT_PATH \
    --single-pred-prompt \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    $@

python llava/eval/eval_science_qa.py \
    --base-dir ./playground/data/eval/scienceqa \
    --result-file $RESULT_PATH \
    --output-file ./playground/data/eval/scienceqa/answers/${MODEL_NAME}_output.jsonl \
    --output-result ./playground/data/eval/scienceqa/answers/${MODEL_NAME}_result.json
