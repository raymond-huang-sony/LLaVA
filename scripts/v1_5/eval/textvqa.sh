#!/bin/bash

set -ex


MODEL=${MODEL:-"liuhaotian/llava-v1.5-7b"}
MODEL_NAME=$(basename ${MODEL})

RESULT_PATH="./playground/data/eval/textvqa/answers/$MODEL_NAME.jsonl"
if [ -f "$RESULT_PATH" ]; then
    rm "$RESULT_PATH"
fi

python -m llava.eval.model_vqa_loader \
    --model-path $MODEL \
    --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ./playground/data/eval/textvqa/train_images \
    --answers-file $RESULT_PATH \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    $@

python -m llava.eval.eval_textvqa \
    --annotation-file ./playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
    --result-file $RESULT_PATH
