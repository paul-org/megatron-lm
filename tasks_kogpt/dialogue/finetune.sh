#!/bin/bash

TASK="dialogue"
CHECKPOINT_PATH=checkpoints/${TASK}
DATA_VERSION=0.1.6

source "tasks_kogpt/_args_gpt3_125M.sh"

TRAIN_DATA="../subtask-dataset/dialogue/finetune/train.jsonl"
VALID_DATA="../subtask-dataset/dialogue/finetune/test.jsonl"

python -m torch.distributed.launch $DISTRIBUTED_ARGS tasks_kogpt/main.py \
    --task $TASK \
    --micro-batch-size 16 \
    --finetune \
    --epochs 1 \
    --train-data $TRAIN_DATA \
    --valid-data $VALID_DATA \
    --save $CHECKPOINT_PATH \
    --tensorboard-dir $CHECKPOINT_PATH \
    $MODEL_ARGS $PARALLEL_ARGS $FINETUNE_LEARNING_RATE_ARGS $REGULARIZATION_ARGS $LOGGING_ARGS \
    --num-data-load-workers 64 \
    --seq-length 512
