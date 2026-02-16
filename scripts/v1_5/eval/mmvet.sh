#!/bin/bash

MODEL=${MODEL:-"liuhaotian/llava-v1.5-7b"}
MODEL_NAME=$(basename ${MODEL})

python -m llava.eval.model_vqa \
    --model-path $MODEL \
    --question-file ./playground/data/eval/mm-vet/llava-mm-vet.jsonl \
    --image-folder ./playground/data/eval/mm-vet/images \
    --answers-file ./playground/data/eval/mm-vet/answers/$MODEL_NAME.jsonl \
    --temperature 0 \
    --conv-mode vicuna_v1

mkdir -p ./playground/data/eval/mm-vet/results

python scripts/convert_mmvet_for_eval.py \
    --src ./playground/data/eval/mm-vet/answers/$MODEL_NAME.jsonl \
    --dst ./playground/data/eval/mm-vet/results/$MODEL_NAME.json

