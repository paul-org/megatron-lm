#!/bin/bash

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/${TASK}
DATA_VERSION=0.1.6

source "tasks_kogpt/_args_gpt3_18B.sh"

VALID_DATA="../subtask-dataset/dialogue/fewshot/test.k0.jsonl"

PRETRAINED_CHECKPOINT="$PWD/checkpoints/dialogue_18B.1404"
EVAL_PRETRAINED_CHECKPOINT="$PRETRAINED_CHECKPOINT/pp_merged"

python -m torch.distributed.launch $EVAL_DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --fewshot \
    --fewshot-k 1 \
    --valid-data $VALID_DATA \
    --micro-batch-size $MICRO_BATCH_SIZE \
    $EVAL_MODEL_ARGS \
    --pretrained-checkpoint $EVAL_PRETRAINED_CHECKPOINT
